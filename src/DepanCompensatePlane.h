#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <VSHelper4.h>

#include "Common.h"
#include "DepanShared.h"


#define MIRROR_TOP 1
#define MIRROR_BOTTOM 2
#define MIRROR_LEFT 4
#define MIRROR_RIGHT 8


// The kernels calculate positions in the picture as int, with room to spare for mirroring. The positions are linear in x
// and y, so all of them fit if those of the corners do. Only garbage in the data clip or absurd arguments give a transform
// where they don't (or that has NaN). At most a few pixels of the picture would be in sight then, so it's moved out of sight.
static inline transform LimitTransform(const transform &tr, int row_size, int height) noexcept {
    constexpr float limit = 1 << 28;
    for (int y : { 0, height - 1 }) {
        for (int x : { 0, row_size - 1 }) {
            if (!(fabsf(tr.dxc + tr.dxx * x + tr.dxy * y) < limit) || !(fabsf(tr.dyc + tr.dyx * x + tr.dyy * y) < limit)) {
                transform outside;
                outside.dxc = outside.dyc = limit;
                return outside;
            }
        }
    }
    return tr;
}


// The average of the count pixels of a line starting at column first (columns clamped to the line). It's rarely needed, so it's
// kept out of the loops of the kernels, which it would slow down.
template <typename PixelType>
static MVU_NOINLINE PixelType AverageColumns(const PixelType *src, int first, int count, int row_size) noexcept {
    std::conditional_t<std::is_integral_v<PixelType>, int64_t, float> sum = std::is_integral_v<PixelType> ? count / 2 : 0; // to round
    for (int i = first; i < first + count; i++)
        sum += src[std::clamp(i, 0, row_size - 1)];
    return static_cast<PixelType>(sum / count);
}


// The columns with a position from first to last. They are all next to each other, as the positions only ever go up or down.
struct ColumnSpan {
    int start = 0;
    int end;

    ColumnSpan(const int *positions, int row_size, int first, int last) noexcept : end(row_size) {
        while (start < end && (positions[start] < first || positions[start] > last))
            start++;
        while (end > start && (positions[end - 1] < first || positions[end - 1] > last))
            end--;
    }
};


// How the kernels fill the pixels they can't interpolate
struct PlaneEdges {
    int row_size;
    int height;
    int mirror;  // the sides that are mirrored
    int border;  // the value outside the picture, or negative to leave the pixels there alone
    int blurmax; // over how many pixels mirrored columns are blurred at most

    // The bilinear and bicubic kernels round positions down, so the last column and line also cover everything less than a
    // pixel outside the picture. This makes the first ones do the same, or a whole column or line is lost even if the picture
    // starts only a thousandth of a pixel inside the frame. The nearest kernel has rounded its positions to int already.
    template <typename T>
    static T Snap(T position) noexcept {
        if constexpr (std::is_floating_point_v<T>) {
            if (position < 0 && position > -1)
                return 0;
        }
        return position;
    }

    template <typename T>
    T SnapX(T x) const noexcept {
        return (mirror & MIRROR_LEFT) ? x : Snap(x);
    }

    // The position in the picture that is used for y, still outside of it if that side isn't mirrored. The kernels split it
    // into a line and a fraction only after this, as mirroring reverses the direction of the fraction too.
    template <typename T>
    T PositionY(T y) const noexcept {
        if (y < 0 && (mirror & MIRROR_TOP))
            y = -y;
        if (y > height - 1 && (mirror & MIRROR_BOTTOM))
            y = 2 * (height - 1) - y;
        return Snap(y);
    }

    // Stores the pixel at position x of the picture's line src
    template <typename PixelType, typename T>
    void Pixel(PixelType *dst, const PixelType *src, T x) const noexcept {
        x = SnapX(x);
        if (x >= 0 && ((mirror & MIRROR_RIGHT) ? x <= row_size - 1 : x < row_size)) {
            *dst = src[static_cast<int>(x)];
        } else if (mirror & (x < 0 ? MIRROR_LEFT : MIRROR_RIGHT)) { // not very precise - may be bicubic?
            const int distance = static_cast<int>((x < 0 ? -x : x - (row_size - 1)) + static_cast<T>(0.5)); // rounded, from the edge
            const int mirrored = x < 0 ? distance : row_size - 1 - distance;
            if (blurmax > 0) { // the pixels from the mirrored one towards the edge
                const int blurlen = std::max(1, std::min({ blurmax, distance, row_size }));
                *dst = AverageColumns(src, x < 0 ? mirrored - blurlen + 1 : mirrored, blurlen, row_size);
            } else { // no blur
                *dst = src[std::clamp(mirrored, 0, row_size - 1)];
            }
        } else if (border >= 0) {
            *dst = static_cast<PixelType>(border);
        }
    }

    // The same for a line position that can be outside the picture too
    template <typename PixelType, typename T>
    void Pixel(PixelType *dst, const PixelType *srcp, ptrdiff_t pitch, T x, T y) const noexcept {
        const T inside = PositionY(y);
        const int line = static_cast<int>(inside == y ? y : inside + static_cast<T>(0.5)); // rounded if it's mirrored
        if (line >= 0 && line < height)
            Pixel(dst, srcp + line * pitch, x);
        else if (border >= 0)
            *dst = static_cast<PixelType>(border);
    }

    // Stores a line outside the picture
    template <typename PixelType>
    void OutLine(PixelType *dst) const noexcept {
        if (border >= 0)
            std::fill_n(dst, row_size, static_cast<PixelType>(border));
    }
};

// The bicubic kernel's plain bilinear fallback next to the edges is computed in double: integer pixels are rounded
// and clamped, float pixels are stored as they are.
template <typename PixelType>
static inline PixelType RoundedPixel(double v, int pixel_max) noexcept {
    if constexpr (std::is_integral_v<PixelType>)
        return static_cast<PixelType>(std::clamp(static_cast<int>(v + 0.5), 0, pixel_max));
    else
        return static_cast<PixelType>(v);
}

// 4x4 bicubic interpolation around s[0] (columns -1..2, rows -1..2) with the 1D weights cx and cy, each scaled by 2048
// and summing to exactly 2048. Integer pixels are rounded.
template <typename PixelType>
static inline auto Bicubic4x4(const PixelType *s, ptrdiff_t pitch, const int *cx, const int *cy) noexcept {
    using Acc = std::conditional_t<std::is_integral_v<PixelType>, int64_t, float>;
    s -= pitch + 1;
    Acc sum = 0;
    for (int k = 0; k < 4; k++, s += pitch)
        sum += cy[k] * static_cast<Acc>(cx[0] * s[0] + cx[1] * s[1] + cx[2] * s[2] + cx[3] * s[3]);
    return ShiftDivide<22, 1 << 21>(sum);
}


//****************************************************************************
// move plane of nextp frame to dstp for motion compensation by trc, trm with NEAREST pixels
//
template <typename PixelType>
static void compensate_plane_nearest(uint8_t * MVU_RESTRICT dstp8, const uint8_t * MVU_RESTRICT srcp8, ptrdiff_t pitch, int row_size, int height, const transform *tr, int mirror, int border, int *work1row_size, int blurmax) {
    // if border >=0, then we fill empty edge (border) pixels by that value
    // work1row_size is work array, it must have size >= 1*row_size

    // if mirror > 0, than we fill empty edge (border) pixels by mirrored (reflected) pixels from border,
    // according to bit set of "mirror" parameter:                   (added in v.0.9)
    // mirror = 1 - only top
    // mirror = 2 - only bottom
    // mirror = 4 - only left
    // mirror = 8 - only right
    // any combination - sum of above

    const PixelType *srcp = (const PixelType *)srcp8;
    PixelType *dstp = (PixelType *)dstp8;

    pitch /= sizeof(PixelType);

    const transform trLimited = LimitTransform(*tr, row_size, height);
    tr = &trLimited;

    const PlaneEdges edges{ row_size, height, mirror, border, blurmax };

    //    select if rotation, zoom?

    if (tr->dxy == 0.0f && tr->dyx == 0.0f && tr->dxx == 1.0f && tr->dyy == 1.0f) { // only translation - fast

        const int inttr0 = (int)floorf(tr->dxc + 0.5f); // constant across the whole plane

        // central span where the source column is in-frame (0 <= inttr0+row < row_size):
        // a straight shifted copy with no per-pixel bounds test.
        const int goodstart = std::clamp(-inttr0, 0, row_size);
        const int goodend = std::clamp(row_size - inttr0, 0, row_size);

        for (int h = 0; h < height; h++) {

            float ysrc = tr->dyc + h;
            int hlow = edges.PositionY((int)floorf(ysrc + 0.5f));

            ptrdiff_t w0 = hlow * pitch;
            if ((hlow >= 0) && (hlow < height)) { // middle lines
                for (int row = 0; row < goodstart; row++)
                    edges.Pixel(&dstp[row], srcp + w0, inttr0 + row);
                for (int row = goodstart; row < goodend; row++)
                    dstp[row] = srcp[w0 + inttr0 + row];
                for (int row = goodend; row < row_size; row++)
                    edges.Pixel(&dstp[row], srcp + w0, inttr0 + row);
            } else {
                edges.OutLine(dstp);
            }

            dstp += pitch; // next line
        }
    }
    //-----------------------------------------------------------------------------
    else if (tr->dxy == 0.0f && tr->dyx == 0.0f) { // no rotation, only zoom and translation  - fast

        int *rowleftwork = work1row_size;

        // prepare positions   (they are not dependent from h) for fast processing
        for (int row = 0; row < row_size; row++) {
            float xsrc = tr->dxc + tr->dxx * row;
            rowleftwork[row] = (int)floorf(xsrc + 0.5f);
        }
        const ColumnSpan good(rowleftwork, row_size, 0, row_size - 1);

        for (int h = 0; h < height; h++) {

            float ysrc = tr->dyc + tr->dyy * h;

            int hlow = edges.PositionY((int)floorf(ysrc + 0.5f));

            ptrdiff_t w0 = hlow * pitch;
            if ((hlow >= 0) && (hlow < height)) { // incide
                for (int row = 0; row < good.start; row++)
                    edges.Pixel(&dstp[row], srcp + w0, rowleftwork[row]);
                for (int row = good.start; row < good.end; row++)
                    dstp[row] = srcp[w0 + rowleftwork[row]];
                for (int row = good.end; row < row_size; row++)
                    edges.Pixel(&dstp[row], srcp + w0, rowleftwork[row]);
            } else {
                edges.OutLine(dstp);
            }

            dstp += pitch; // next line
        }
    }
    //-----------------------------------------------------------------------------
    else { // rotation, zoom and translation - slow

        constexpr int positive = 1 << 29; // more than any position, so with it added the simple fast (int) rounds down like floor()

        for (int h = 0; h < height; h++) {

            double xsrc = positive + 0.5 + tr->dxc + static_cast<double>(tr->dxy) * h; // part not dependent from row
            double ysrc = positive + 0.5 + tr->dyc + static_cast<double>(tr->dyy) * h; // (double as the rounding errors of the steps add up)

            for (int row = 0; row < row_size; row++) {

                int rowleft = (int)xsrc - positive;

                int hlow = (int)ysrc - positive;

                if ((unsigned)rowleft < (unsigned)row_size && (unsigned)hlow < (unsigned)height) { // negative ones are too large then
                    dstp[row] = srcp[hlow * pitch + rowleft];
                } else { // try fill by mirror. Probability of these cases is small
                    edges.Pixel(&dstp[row], srcp, pitch, rowleft, hlow);
                }
                xsrc += tr->dxx; // next
                ysrc += tr->dyx;
            } // end for row

            dstp += pitch; // next line
        } //end for h
    } // end if rotation
}


//****************************************************************************
// move plane of nextp frame to dstp for motion compensation by transform tr[]
// with BILINEAR interpolation of discrete neighbour source pixels
//   t[0] = dxc, t[1] = dxx, t[2] = dxy, t[3] = dyc, t[4] = dyx, t[5] = dyy
//
template <typename PixelType>
static void compensate_plane_bilinear(uint8_t * MVU_RESTRICT dstp8, const uint8_t * MVU_RESTRICT srcp8, ptrdiff_t pitch, int row_size, int height, const transform *tr, int mirror, int border, int *work2row_size, int blurmax) {
    // work2row_size is work array, it must have size >= 2*row_size

    const PixelType *srcp = (const PixelType *)srcp8;
    PixelType *dstp = (PixelType *)dstp8;

    pitch /= sizeof(PixelType);

    const transform trLimited = LimitTransform(*tr, row_size, height);
    tr = &trLimited;

    const PlaneEdges edges{ row_size, height, mirror, border, blurmax };

    // 1D bilinear interpolation weights for a sub-pixel position in the integer
    // grid (sx = i/32):  cx0 = (1-sx), cx1 = sx (and likewise cy). Scaled by 32.
    // Pure constant, so evaluate it at compile time (no runtime init, no guard).
    static constexpr std::array<int, 66> intcoef = [] {
        std::array<int, 66> t{};
        for (int i = 0; i <= 32; i++) {
            t[i * 2] = 32 - i;
            t[i * 2 + 1] = i;
        }
        return t;
    }();

    //    select if rotation, zoom?

    if (tr->dxy == 0.0f && tr->dyx == 0.0f && tr->dxx == 1.0f && tr->dyy == 1.0f) { // only translation - fast

        // x-direction quantities and the good/bad row spans are constant across the
        // whole plane (translation only), so compute them once.
        const int inttr0 = (int)floorf(tr->dxc);
        const int ix2 = 2 * ((int)floorf((tr->dxc - inttr0) * 32));

        int rowgoodstart, rowgoodend, rowbadstart, rowbadend;
        if (inttr0 >= 0) {
            rowgoodstart = 0;
            rowgoodend = std::max(0, row_size - 1 - inttr0); // clamp: empty good span for full-width pans
            rowbadstart = rowgoodend;
            rowbadend = row_size;
        } else {
            rowbadstart = 0;
            rowbadend = std::min(row_size, -inttr0); // clamp: bad span cannot exceed the row
            rowgoodstart = rowbadend;
            rowgoodend = row_size;
        }
        //                int rowgoodendpaired = (rowgoodend/2)*2; //even - but it was a little not optimal
        const int rowgoodendpaired = rowgoodstart + ((rowgoodend - rowgoodstart) / 2) * 2; //even length - small fix in v.1.8

        int prev_iy2 = -1;
        int intcoef2d[4];

        for (int h = 0; h < height; h++) {

            float ysrc = edges.PositionY(tr->dyc + h);
            int hlow = (int)floorf(ysrc);
            int iy2 = 2 * ((int)floorf((ysrc - hlow) * 32));

            if (iy2 != prev_iy2) { // sub-pixel y weight is constant in translation mode; rebuild only on change
                for (int j = 0; j < 2; j++) {
                    for (int i = 0; i < 2; i++) {
                        intcoef2d[j * 2 + i] = (intcoef[j + iy2] * intcoef[i + ix2]); // 4 coeff. for bilinear 2D
                    }
                }
                prev_iy2 = iy2;
            }

            ptrdiff_t w0 = hlow * pitch;

            if ((hlow >= 0) && (hlow < height - 1)) { // middle lines

                ptrdiff_t w = w0 + inttr0 + rowgoodstart;
                for (int row = rowgoodstart; row < rowgoodendpaired; row += 2) { // paired unroll for speed
                    //  x,y point is in square: (rowleft,hlow) to (rowleft+1,hlow+1)
                    dstp[row] = static_cast<PixelType>(ShiftDivide<10, 1 << 9>(intcoef2d[0] * srcp[w] + intcoef2d[1] * srcp[w + 1] + intcoef2d[2] * srcp[w + pitch] + intcoef2d[3] * srcp[w + pitch + 1])); // i.e. divide by 32*32
                    dstp[row + 1] = static_cast<PixelType>(ShiftDivide<10, 1 << 9>(intcoef2d[0] * srcp[w + 1] + intcoef2d[1] * srcp[w + 2] + intcoef2d[2] * srcp[w + pitch + 1] + intcoef2d[3] * srcp[w + pitch + 2])); // i.e. divide by 32*32
                    w += 2;
                }
                for (int row = std::max(rowgoodendpaired, rowgoodstart); row < rowgoodend; row++) { // process leftover odd pixel (if any); guarded against empty span
                    w = w0 + inttr0 + row;
                    dstp[row] = static_cast<PixelType>(ShiftDivide<10, 1 << 9>(intcoef2d[0] * srcp[w] + intcoef2d[1] * srcp[w + 1] +
                                 intcoef2d[2] * srcp[w + pitch] + intcoef2d[3] * srcp[w + pitch + 1])); // i.e. divide by 32*32
                }
                for (int row = rowbadstart; row < rowbadend; row++)
                    edges.Pixel(&dstp[row], srcp + w0, tr->dxc + row);
            } else if (hlow == height - 1) { // edge (bottom) line
                for (int row = 0; row < row_size; row++)
                    edges.Pixel(&dstp[row], srcp + w0, tr->dxc + row); // nearest pixel, may be bilinear is better
            } else {
                edges.OutLine(dstp);
            }

            dstp += pitch; // next line
        }
    }
    //-----------------------------------------------------------------------------
    else if (tr->dxy == 0.0f && tr->dyx == 0.0f) { // no rotation, only zoom and translation  - fast

        int *rowleftwork = work2row_size;
        int *ix2work = rowleftwork + row_size;

        // prepare positions   (they are not dependent from h) for fast processing
        for (int row = 0; row < row_size; row++) {
            float xsrc = edges.SnapX(tr->dxc + tr->dxx * row);
            rowleftwork[row] = (int)floorf(xsrc);
            int rowleft = rowleftwork[row];
            ix2work[row] = 2 * ((int)floorf((xsrc - rowleft) * 32));
        }
        const ColumnSpan good(rowleftwork, row_size, 0, row_size - 2);

        // 2D bilinear weight table (outer product of the 1D weights); a pure
        // constant, so evaluate it at compile time (no runtime init, no guard).
        static constexpr std::array<int, 66 * 66> intcoef2dzoom = [] {
            std::array<int, 66 * 66> t{};
            for (int j = 0; j < 66; j++)
                for (int i = 0; i < 66; i++)
                    t[j * 66 + i] = intcoef[j] * intcoef[i];
            return t;
        }();

        for (int h = 0; h < height; h++) {

            float ysrc = edges.PositionY(tr->dyc + tr->dyy * h);

            int hlow = (int)floorf(ysrc);
            int iy2 = 2 * ((int)floorf((ysrc - hlow) * 32));

            ptrdiff_t w0 = hlow * pitch;

            if ((hlow >= 0) && (hlow < height - 1)) { // incide

                const int *rowcoef = intcoef2dzoom.data() + iy2 * 66; // table row for this sub-pixel y


                for (int row = 0; row < good.start; row++)
                    edges.Pixel(&dstp[row], srcp + w0, tr->dxc + tr->dxx * row);
                for (int row = good.start; row < good.end; row++) {
                    //  x,y point is in square: (rowleft,hlow) to (rowleft+1,hlow+1)
                    int ix2 = ix2work[row];
                    ptrdiff_t w = w0 + rowleftwork[row];

                    auto pixel = ShiftDivide<10, 1 << 9>(rowcoef[ix2] * srcp[w] + rowcoef[ix2 + 1] * srcp[w + 1] +
                             rowcoef[ix2 + 66] * srcp[w + pitch] + rowcoef[ix2 + 67] * srcp[w + pitch + 1]);

                    dstp[row] = static_cast<PixelType>(pixel); // maxmin disabled in v1.6
                } // end for
                for (int row = good.end; row < row_size; row++)
                    edges.Pixel(&dstp[row], srcp + w0, tr->dxc + tr->dxx * row);
            } else if (hlow == height - 1) { // edge ( bottom) lines
                for (int row = 0; row < row_size; row++)
                    edges.Pixel(&dstp[row], srcp + w0, tr->dxc + tr->dxx * row); // nearest pixel, may be bilinear is better
            } else {
                edges.OutLine(dstp);
            }

            dstp += pitch; // next line
        }
    }
    //-----------------------------------------------------------------------------
    else { // rotation, zoom and translation - slow

        for (int h = 0; h < height; h++) {

            double xsrc = tr->dxc + static_cast<double>(tr->dxy) * h; // part not dependent from row
            double ysrc = tr->dyc + static_cast<double>(tr->dyy) * h; // (double as the rounding errors of the steps add up)

            for (int row = 0; row < row_size; row++) {

                int rowleft = (int)(xsrc); // use simply fast (int), not floor(), since followed check >1
                float sx = static_cast<float>(xsrc - rowleft);
                if (sx < 0) {
                    sx += 1;
                    rowleft -= 1;
                }

                int hlow = (int)(ysrc); // use simply fast  (int), not floor(), since followed check >1
                float sy = static_cast<float>(ysrc - hlow);
                if (sy < 0) {
                    sy += 1;
                    hlow -= 1;
                }

                //  x,y point is in square: (rowleft,hlow) to (rowleft+1,hlow+1)


                if ((rowleft >= 0) && (rowleft < row_size - 1) && (hlow >= 0) && (hlow < height - 1)) {

                    int ix2 = ((int)(sx * 32)) << 1; // i.e. *2
                    int iy2 = ((int)(sy * 32)) << 1; // i.e. *2
                    ptrdiff_t w0 = rowleft + hlow * pitch;

                    auto pixel = ShiftDivide<10, 1 << 9>((intcoef[ix2] * srcp[w0] + intcoef[ix2 + 1] * srcp[w0 + 1]) * intcoef[iy2] +
                             (intcoef[ix2] * srcp[w0 + pitch] + intcoef[ix2 + 1] * srcp[w0 + pitch + 1]) * intcoef[iy2 + 1]);

                    dstp[row] = static_cast<PixelType>(pixel); //maxmin disabled in v1.6
                } else {
                    edges.Pixel(&dstp[row], srcp, pitch, xsrc, ysrc);
                }
                xsrc += tr->dxx; // next
                ysrc += tr->dyx;
            } // end for row

            dstp += pitch; // next line
        } //end for h
    } // end if rotation
}


//****************************************************************************
// move plane of nextp frame to dstp for motion compensation by transform tr[]
// with BICUBIC interpolation of discrete neighbour source pixels
//
//   t[0] = dxc, t[1] = dxx, t[2] = dxy, t[3] = dyc, t[4] = dyx, t[5] = dyy
//
template <typename PixelType>
static void compensate_plane_bicubic(uint8_t * MVU_RESTRICT dstp8, const uint8_t * MVU_RESTRICT srcp8, ptrdiff_t pitch, int row_size, int height, const transform *tr, int mirror, int border, int *work2width1030, int blurmax, int pixel_max) {
    // work2width1030 is integer work array, it must have size >= 2*row_size

    const PixelType *srcp = (const PixelType *)srcp8;
    PixelType *dstp = (PixelType *)dstp8;

    pitch /= sizeof(PixelType);

    const transform trLimited = LimitTransform(*tr, row_size, height);
    tr = &trLimited;

    const PlaneEdges edges{ row_size, height, mirror, border, blurmax };

    // prepare interpolation coefficients tables
    // for position of xsrc in integer grid
    //        sx = (xsrc-rowleft);
    //        sy = (ysrc-hlow);
    //
    //            cx0 = -sx*(1-sx)*(1-sx);
    //            cx1 = (1-2*sx*sx+sx*sx*sx);
    //            cx2 =  sx*(1+sx-sx*sx);
    //            cx3 =  -sx*sx*(1-sx);
    //
    //            cy0 = -sy*(1-sy)*(1-sy);
    //            cy1 = (1-2*sy*sy+sy*sy*sy);
    //            cy2 =  sy*(1+sy-sy*sy);
    //            cy3 =  -sy*sy*(1-sy);
    //
    // now sx = i/256, sy = j/256  (discrete approximation)

    // float coeff. are changed by integer coeff. scaled by 256*256*256/8192 = 2048
    // Pure constant, so evaluate it at compile time (no runtime init, no guard).
    static constexpr std::array<int, 1028> intcoef = [] {
        std::array<int, 1028> t{};
        for (int i = 0; i <= 256; i++) { // 257 steps, 1028 numbers
            t[i * 4] = -((i * (256 - i) * (256 - i))) / 8192;
            t[i * 4 + 1] = (256 * 256 * 256 - 2 * 256 * i * i + i * i * i) / 8192;
            t[i * 4 + 2] = (i * (256 * 256 + 256 * i - i * i)) / 8192;
            t[i * 4 + 3] = -(i * i * (256 - i)) / 8192;
        }
        return t;
    }();

    //    select if rotation, zoom

    if (tr->dxy == 0.0f && tr->dyx == 0.0f && tr->dxx == 1.0f && tr->dyy == 1.0f) { // only translation - fast

        // x-direction quantities are constant across the whole plane
        const int inttr0 = (int)floorf(tr->dxc);
        const int ix4 = 4 * ((int)((tr->dxc - inttr0) * 256));

        // central span where the 4x4 bicubic stencil is fully in-frame (1 <= inttr0+row < row_size-2)
        const int fast_start = std::clamp(1 - inttr0, 0, row_size);
        const int fast_end = std::clamp(row_size - 2 - inttr0, fast_start, row_size);

        // The filter is applied separably, like in the zoom and rotation paths, so the weights sum to exactly 1 (a table of
        // the 2D products truncated to 1/2048 doesn't, and makes flat areas up to 0.2% brighter or darker depending on the
        // shift). The horizontal weights are the same for the whole plane, so each source row is filtered horizontally
        // once and kept for the four output rows that use it: the rows hlow-1..hlow+2 one output row needs land in
        // different slots r & 3.
        const int *cx = intcoef.data() + ix4;
        using RowSum = std::conditional_t<std::is_integral_v<PixelType>, int, float>;
        using Acc = std::conditional_t<std::is_integral_v<PixelType>, std::conditional_t<sizeof(PixelType) == 1, int, int64_t>, float>; // 8 bit fits in an int
        std::vector<RowSum> rowsums(4 * static_cast<size_t>(row_size));
        int rowsumsRow[4] = { -1, -1, -1, -1 };
        auto rowsum = [&](int r) {
            RowSum *sums = rowsums.data() + (r & 3) * static_cast<size_t>(row_size);
            if (rowsumsRow[r & 3] != r) {
                const PixelType *s = srcp + r * pitch + inttr0 - 1;
                for (int row = fast_start; row < fast_end; row++)
                    sums[row] = cx[0] * s[row] + cx[1] * s[row + 1] + cx[2] * s[row + 2] + cx[3] * s[row + 3];
                rowsumsRow[r & 3] = r;
            }
            return static_cast<const RowSum *>(sums);
        };

        for (int h = 0; h < height; h++) {

            float ysrc = edges.PositionY(tr->dyc + h);
            int hlow = (int)floorf(ysrc);
            float sy = ysrc - hlow;
            int iy4 = 4 * ((int)(sy * 256));
            const int *cy = intcoef.data() + iy4;

            ptrdiff_t w0 = hlow * pitch;

            if ((hlow >= 1) && (hlow < height - 2)) { // middle lines

                for (int row = 0; row < fast_start; row++)
                    edges.Pixel(&dstp[row], srcp + w0, tr->dxc + row);
                const RowSum *s0 = rowsum(hlow - 1), *s1 = rowsum(hlow), *s2 = rowsum(hlow + 1), *s3 = rowsum(hlow + 2);
                for (int row = fast_start; row < fast_end; row++) {
                    auto pixel = ShiftDivide<22, 1 << 21>(cy[0] * static_cast<Acc>(s0[row]) + cy[1] * static_cast<Acc>(s1[row]) +
                                                         cy[2] * static_cast<Acc>(s2[row]) + cy[3] * static_cast<Acc>(s3[row])); // rounded
                    dstp[row] = static_cast<PixelType>(ClampIntToRange(pixel, pixel_max));
                }
                for (int row = fast_end; row < row_size; row++)
                    edges.Pixel(&dstp[row], srcp + w0, tr->dxc + row);

            } else if (hlow == 0 || hlow == height - 2) { // near edge (top-1, bottom-1) lines
                for (int row = 0; row < row_size; row++) {
                    int rowleft = inttr0 + row;
                    float sx = tr->dxc - inttr0;
                    if ((rowleft >= 0) && (rowleft < row_size - 1)) { // bug fixed for right edge in v.1.1.1
                        ptrdiff_t w = w0 + rowleft;
                        dstp[row] = RoundedPixel<PixelType>((1.0 - sy) * ((1.0 - sx) * srcp[w] + sx * srcp[w + 1]) +
                                          sy * ((1.0 - sx) * srcp[w + pitch] + sx * srcp[w + pitch + 1]), pixel_max); // bilinear
                    } else {
                        edges.Pixel(&dstp[row], srcp + w0, tr->dxc + row);
                    }
                }
            } else if (hlow == height - 1) { // bottom line
                for (int row = 0; row < row_size; row++)
                    edges.Pixel(&dstp[row], srcp + w0, tr->dxc + row);
            } else {
                edges.OutLine(dstp);
            }

            dstp += pitch; // next line
        }
    }
    //-----------------------------------------------------------------------------
    else if (tr->dxy == 0.0f && tr->dyx == 0.0f) { // no rotation, only zoom and translation  - fast

        int *rowleftwork = work2width1030;
        int *ix4work = work2width1030 + row_size;

        // prepare positions   (they are not dependent from h) for fast processing
        for (int row = 0; row < row_size; row++) {
            float xsrc = edges.SnapX(tr->dxc + tr->dxx * row);
            rowleftwork[row] = (int)floorf(xsrc);
            int rowleft = rowleftwork[row];
            ix4work[row] = 4 * ((int)((xsrc - rowleft) * 256));
        }
        const ColumnSpan good(rowleftwork, row_size, 1, row_size - 3);

        for (int h = 0; h < height; h++) {

            float ysrc = edges.PositionY(tr->dyc + tr->dyy * h);

            int hlow = (int)floorf(ysrc);
            int iy4 = 4 * ((int)((ysrc - hlow) * 256));

            float sy = ysrc - hlow;

            ptrdiff_t w0 = hlow * pitch;
            if ((hlow >= 1) && (hlow < height - 2)) { // incide

                for (int row = 0; row < good.start; row++)
                    edges.Pixel(&dstp[row], srcp + w0, tr->dxc + tr->dxx * row);
                for (int row = good.start; row < good.end; row++) {
                    //  x,y point is in square: (rowleft,hlow) to (rowleft+1,hlow+1)
                    auto pixel = Bicubic4x4(srcp + w0 + rowleftwork[row], pitch, intcoef.data() + ix4work[row], intcoef.data() + iy4);
                    dstp[row] = static_cast<PixelType>(ClampIntToRange(pixel, pixel_max));
                } // end for
                for (int row = good.end; row < row_size; row++)
                    edges.Pixel(&dstp[row], srcp + w0, tr->dxc + tr->dxx * row);
            } else if (hlow == 0 || hlow == height - 2) { // near edge (top-1, bottom-1) lines
                for (int row = 0; row < row_size; row++) {
                    int rowleft = rowleftwork[row];
                    if ((rowleft >= 0) && (rowleft < row_size - 1)) { // bug fixed for right bound in v.1.10.0
                        float xsrc = edges.SnapX(tr->dxc + tr->dxx * row);
                        float sx = xsrc - rowleft;
                        ptrdiff_t w = w0 + rowleft;
                        dstp[row] = RoundedPixel<PixelType>((1.0 - sy) * ((1.0 - sx) * srcp[w] + sx * srcp[w + 1]) +
                                      sy * ((1.0 - sx) * srcp[w + pitch] + sx * srcp[w + pitch + 1]), pixel_max); // bilinear
                    } else {
                        edges.Pixel(&dstp[row], srcp + w0, tr->dxc + tr->dxx * row);
                    }
                }
            } else if (hlow == height - 1) { // bottom line
                for (int row = 0; row < row_size; row++) {
                    int rowleft = rowleftwork[row];
                    if (rowleft >= 0 && rowleft < row_size) {
                        dstp[row] = AveragePixels(srcp[w0 + rowleft], srcp[w0 + rowleft - pitch]); // for some smoothing
                    } else {
                        edges.Pixel(&dstp[row], srcp + w0, tr->dxc + tr->dxx * row);
                    }
                }
            } else {
                edges.OutLine(dstp);
            }

            dstp += pitch; // next line
        }
    }
    //-----------------------------------------------------------------------------
    else { // rotation, zoom and translation - slow

        for (int h = 0; h < height; h++) {

            for (int row = 0; row < row_size; row++) {

                float xsrc = tr->dxc + tr->dxx * row + tr->dxy * h;
                float ysrc = tr->dyc + tr->dyx * row + tr->dyy * h;
                int rowleft = (int)(xsrc); // use simply fast (int), not floor(), since followed check >1
                if (xsrc < rowleft) {
                    rowleft -= 1;
                }

                int hlow = (int)(ysrc); // use simply fast  (int), not floor(), since followed check >1
                if (ysrc < hlow) {
                    hlow -= 1;
                }

                //  x,y point is in square: (rowleft,hlow) to (rowleft+1,hlow+1)

                if ((rowleft >= 1) && (rowleft < row_size - 2) && (hlow >= 1) && (hlow < height - 2)) {

                    int ix4 = 4 * ((int)((xsrc - rowleft) * 256));
                    int iy4 = ((int)((ysrc - hlow) * 256)) << 2; //changed to shift in v.1.1.1

                    auto pixel = Bicubic4x4(srcp + rowleft + hlow * pitch, pitch, intcoef.data() + ix4, intcoef.data() + iy4);
                    dstp[row] = static_cast<PixelType>(ClampIntToRange(pixel, pixel_max));
                } else {
                    edges.Pixel(&dstp[row], srcp, pitch, xsrc, ysrc);
                }
            } // end for row

            dstp += pitch; // next line
        } //end for h
    } // end if rotation
}


template <typename PixelType>
static void compensate_plane(int subpixel, uint8_t *dstp, const uint8_t *srcp, ptrdiff_t pitch, int row_size, int height, const transform *tr, int mirror, int border, int *work, int blurmax, int pixel_max) {
    if (subpixel == 0)
        compensate_plane_nearest<PixelType>(dstp, srcp, pitch, row_size, height, tr, mirror, border, work, blurmax);
    else if (subpixel == 1 || row_size < 2 || height < 2) // bicubic's edge handling reads past planes 1 pixel wide or tall; those are all edge anyway
        compensate_plane_bilinear<PixelType>(dstp, srcp, pitch, row_size, height, tr, mirror, border, work, blurmax);
    else
        compensate_plane_bicubic<PixelType>(dstp, srcp, pitch, row_size, height, tr, mirror, border, work, blurmax, pixel_max);
}


//****************************************************************************
// Moves every plane of src to dst by the luma transform trluma (scaled for subsampled chroma) with the subpixel
// kernel (0 = nearest, 1 = bilinear, 2 = bicubic). Exposed areas are mirrored as the mirror bits say; the rest is filled
// with black luma and neutral chroma if fillBorder is set, else left as dst already holds it.
// work must hold at least 2 * width ints.
// fieldShift is the part of trluma.dyc that is the half line between fields of opposite parity. Unlike motion it is the
// same number of lines in subsampled chroma.
static void compensate_frame(const VSFrame *src, VSFrame *dst, const VSVideoFormat &format, const transform &trluma, int subpixel, int mirror, int blur, bool fillBorder, int *work, const VSAPI *vsapi, float fieldShift = 0.0f) {
    transform trchroma = trluma;
    int blurchroma = blur;
    if (format.subSamplingW == 1 && format.subSamplingH == 1) { // 420
        trchroma.dxc /= 2;
        trchroma.dyc = (trluma.dyc - fieldShift) / 2 + fieldShift;

        blurchroma = blur / 2;
    } else if (format.subSamplingW == 1 && format.subSamplingH == 0) { // 422
        trchroma.dxc /= 2;
        trchroma.dxy /= 2;
        trchroma.dyx *= 2;

        blurchroma = blur / 2;
    }

    for (int plane = 0; plane < format.numPlanes; plane++) {
        const uint8_t *srcp = vsapi->getReadPtr(src, plane);
        int src_width = vsapi->getFrameWidth(src, plane);
        int src_height = vsapi->getFrameHeight(src, plane);
        ptrdiff_t src_pitch = vsapi->getStride(src, plane);

        uint8_t *dstp = vsapi->getWritePtr(dst, plane);

        const transform *tr = plane ? &trchroma : &trluma;
        int planeblur = plane ? blurchroma : blur;

        // a negative border leaves the exposed area alone; float chroma is centred on 0
        int border = -1;
        if (fillBorder)
            border = (plane == 0 || format.sampleType == stFloat) ? 0 : 1 << (format.bitsPerSample - 1);

        if (format.sampleType == stFloat)
            compensate_plane<float>(subpixel, dstp, srcp, src_pitch, src_width, src_height, tr, mirror, border, work, planeblur, 0);
        else if (format.bytesPerSample == 1)
            compensate_plane<uint8_t>(subpixel, dstp, srcp, src_pitch, src_width, src_height, tr, mirror, border, work, planeblur, (1 << format.bitsPerSample) - 1);
        else
            compensate_plane<uint16_t>(subpixel, dstp, srcp, src_pitch, src_width, src_height, tr, mirror, border, work, planeblur, (1 << format.bitsPerSample) - 1);
    }
}
