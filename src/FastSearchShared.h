#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "Common.h"
#include "FastSearch.h"

// The search behind Super(fast=1). It is turned inside out: instead of trying vectors for a block it tries a vector for
// a tile of 7x4 blocks at once, so that the SADs come from cells that neighbouring blocks share.
//
// It runs on the means of 2x2 pixels, a quarter of the samples: a block is 8x8 means, a cell 4x4. Vectors still move by
// whole pixels. An odd one would need means that begin one pixel later in the reference. Instead they are taken from the
// source tile: both sides of the comparison move along, so four versions of the tile are enough for all vectors, one for
// each way to lay the squares (bit 0: from the second pixel on, bit 1: from the second row on).
//
// The candidates are the coarser level's vectors below and around the tile with the 8 vectors around each, then the 4
// neighbours of every vector that is the best one of a block. The half pixels follow from the costs on both sides of the
// best vector, nothing is interpolated for them.
//
// Everything that works on all blocks of a tile is in Kernel, which exists for every instruction set. All of them give
// the same results. A tile has 32 lanes, blocks from left to right 0 2 4 6 1 3 5 7 and in each column from top to bottom.
// The last column only exists to fill the registers.

constexpr int kFastTileX = 7;
constexpr int kFastTileY = 4;
constexpr int kFastLanes = 32;
constexpr int kFastTileSize = 640; // bytes of one version of the source tile, 20 rows of 32 means
constexpr int kFastMaxVectors = 255; // that are tried for a tile
constexpr int kFastFieldBorder = 8; // blocks around a vector field, for reads past its edges

// What is known about the blocks of a tile so far
struct FastTileCosts {
    alignas(64) int16_t predictorX[kFastLanes];
    int16_t predictorY[kFastLanes];
    uint16_t lambda[kFastLanes];
    uint16_t cost[kFastLanes]; // SAD * 4 and the cost of the vector
    uint16_t best[kFastLanes]; // number of the vector it belongs to
};

// Vectors with which no block of a tile leaves the padded picture, and the same limits for the position of a single block,
// all in half pixels
struct FastTileLimits {
    int nDxMin, nDxMax, nDyMin, nDyMax;
    int nTileX, nTileY; // position of the first block
    int nMin, nMaxX, nMaxY;
};

// Accumulates the final vectors of a tile
struct FastTileResult {
    alignas(64) int16_t x[kFastLanes];
    int16_t y[kFastLanes];
    uint16_t sad[kFastLanes];
};

// Vectors in half pixels of their level and SADs * 4
struct FastVectorField {
    int nBlkX = 0;
    int nBlkY = 0;
    ptrdiff_t stride = 0;
    int16_t *x = nullptr;
    int16_t *y = nullptr;
    uint16_t *sad = nullptr;
};

// A half pixel is taken if the lower cost beside the best one is nearer to it than kFastHalfBias / 256 of the higher one, or
// by less than kFastHalfTie / 256 of the best cost
constexpr int kFastHalfBias = 75;
constexpr int kFastHalfTie = 32;

// What the SAD of a block would be with all rows and the half pixels of Super, in 256ths of the simpler one that the
// vectors get, if none, one or both of x and y have a half pixel. Plain means blur, which makes up for some of the
// difference. Measured on a number of clips with little and with more noise
constexpr int kFastSADScale[3] = { 519, 547, 570 };

template<typename Kernel>
class FastTileSearch {
    alignas(64) uint16_t costs[kFastMaxVectors + 1][kFastLanes]; // SAD * 4 of every vector tried
    alignas(64) uint8_t tile[4][kFastTileSize];
    FastTileCosts tc;
    FastTileLimits limits;
    int16_t vectorX[kFastMaxVectors + 1];
    int16_t vectorY[kFastMaxVectors + 1];
    // Finds a vector by its last bits: number of the tile << 8 | number of the vector. If two vectors share a place the
    // first one is forgotten and may be tried again, which does no harm
    uint32_t marks[64 * 64];
    uint32_t nTile;
    int nVectors;
    const uint8_t *pRef; // the tile's first mean in the reference
    ptrdiff_t nRefPitch;

    static MVU_FORCE_INLINE int MarkPosition(int vx, int vy) noexcept {
        return ((vx >> 1) & 63) | (((vy >> 1) & 63) << 6);
    }

    // The number of a vector that has been tried, or -1
    MVU_FORCE_INLINE int Find(int vx, int vy) const noexcept {
        const uint32_t mark = marks[MarkPosition(vx, vy)];
        const int i = mark & 255;
        return (mark >> 8 == nTile && vectorX[i] == vx && vectorY[i] == vy) ? i : -1;
    }

    // Tries a vector of whole pixels, given in half pixels, for all blocks
    MVU_FORCE_INLINE void CheckMV(int vx, int vy) noexcept {
        const int i = nVectors++;
        marks[MarkPosition(vx, vy)] = nTile << 8 | i;
        vectorX[i] = static_cast<int16_t>(vx);
        vectorY[i] = static_cast<int16_t>(vy);

        // For an odd vector the tile begins one pixel later, and so does the reference
        const int x = vx >> 1;
        const int y = vy >> 1;
        Kernel::TileSAD(costs[i], tile[(x & 1) | ((y & 1) << 1)], pRef + ((y + 1) >> 1) * nRefPitch + ((x + 1) >> 1), nRefPitch);

        if (vx < limits.nDxMin || vx > limits.nDxMax || vy < limits.nDyMin || vy > limits.nDyMax)
            Kernel::UpdateCostsAtBorder(tc, costs[i], vx, vy, i, limits);
        else
            Kernel::UpdateCosts(tc, costs[i], vx, vy, i);
    }

    MVU_FORCE_INLINE void CheckNewMV(int vx, int vy) noexcept {
        if (nVectors < kFastMaxVectors && Find(vx, vy) < 0)
            CheckMV(vx, vy);
    }

    // The numbers of all vectors that are the best one of a valid block
    MVU_FORCE_INLINE int GetBestVectors(uint32_t valid, int *numbers) const noexcept {
        int n = 0;
        while (valid) {
            const int i = tc.best[std::countr_zero(valid)];
            numbers[n++] = i;
            valid &= ~Kernel::LanesEqual(tc.best, i);
        }
        return n;
    }

    // Tries the coarser level's vectors with the 8 around them, first the 2x4 below the tile, then those around these. A
    // vector so close to an earlier one that it was tried with that one doesn't count
    void CheckCoarserMVs(int bx, int by, const FastVectorField &coarser, int nWidth, int nHeight) noexcept {
        constexpr int maxVectors = 6;

        // Rows 1 2 0 3 of 8 vectors each, the last two of a row aren't used
        alignas(64) int16_t x[kFastLanes];
        alignas(64) int16_t y[kFastLanes];
        const ptrdiff_t offset = (by / 2 - 1) * coarser.stride + bx / 2 - 1;
        Kernel::LoadCoarserVectors(x, coarser.x + offset, coarser.stride);
        Kernel::LoadCoarserVectors(y, coarser.y + offset, coarser.stride);

        uint32_t left = 0x3F3F3F3F;
        const uint32_t inner = 0x00001E1E;
        for (int n = 0; left && n < maxVectors; n++) {
            const int i = std::countr_zero((left & inner) ? (left & inner) : left);
            left &= Kernel::LanesFarFrom(x, y, x[i], y[i]);

            // Not so far out that a tile would be read from beyond the border
            const int vx = std::clamp<int>(x[i], -(bx * 8 + 72) * 2, (nWidth - bx * 8 + 8) * 2);
            const int vy = std::clamp<int>(y[i], -(by * 8 + 72) * 2, (nHeight - by * 8 + 32) * 2);
            for (int dy = -2; dy <= 2; dy += 2)
                for (int dx = -2; dx <= 2; dx += 2)
                    CheckNewMV(vx + dx, vy + dy);
        }
    }

    // Writes the best vectors of all blocks and adds the half pixels
    MVU_FORCE_INLINE void StoreTile(uint32_t valid, const FastVectorField &out, ptrdiff_t offset) const noexcept {
        FastTileResult result = {};
        int numbers[kFastLanes];
        const int n = GetBestVectors(valid, numbers);
        for (int j = 0; j < n; j++) {
            const int i = numbers[j];
            const int vx = vectorX[i];
            const int vy = vectorY[i];
            const int left = Find(vx - 2, vy);
            const int right = Find(vx + 2, vy);
            const int up = Find(vx, vy - 2);
            const int down = Find(vx, vy + 2);
            const bool halfX = left >= 0 && right >= 0 && vx > limits.nDxMin && vx < limits.nDxMax;
            const bool halfY = up >= 0 && down >= 0 && vy > limits.nDyMin && vy < limits.nDyMax;
            Kernel::AddResult(result, tc, i, vx, vy, costs[i],
                halfX ? costs[left] : nullptr, halfX ? costs[right] : nullptr, halfY ? costs[up] : nullptr, halfY ? costs[down] : nullptr);
        }
        Kernel::LanesToRows(out.x + offset, out.stride, result.x);
        Kernel::LanesToRows(out.y + offset, out.stride, result.y);
        Kernel::LanesToRows(reinterpret_cast<int16_t *>(out.sad + offset), out.stride, reinterpret_cast<const int16_t *>(result.sad));
    }

    void SearchLevel(const FastLevel &src, const FastLevel &ref, int nReach, const FastVectorField *coarser, const FastVectorField &predicted, const FastVectorField &out) noexcept {
        constexpr int exhaustiveRange = 7; // on the coarsest level, in whole pixels

        nRefPitch = ref.nMeansPitch;
        limits.nMin = -2 * nReach;
        limits.nMaxX = (src.nWidth - 16 + nReach) * 2 - 1;
        limits.nMaxY = (src.nHeight - 16 + nReach) * 2 - 1;

        for (int by = 0; by < out.nBlkY; by += kFastTileY) {
            const int rows = std::min(kFastTileY, out.nBlkY - by);
            for (int bx = 0; bx < out.nBlkX; bx += kFastTileX) {
                const int columns = std::min(kFastTileX, out.nBlkX - bx);
                const uint32_t valid = (0x11111111u * ((1u << rows) - 1)) & (((1u << (4 * ((columns + 1) / 2))) - 1) | (((1u << (4 * (columns / 2))) - 1) << 16));

                nVectors = 0;
                nTile++;
                limits.nTileX = 16 * bx;
                limits.nTileY = 16 * by;
                limits.nDxMin = limits.nMin - limits.nTileX;
                limits.nDxMax = limits.nMaxX - limits.nTileX - 16 * (kFastTileX - 1);
                limits.nDyMin = limits.nMin - limits.nTileY;
                limits.nDyMax = limits.nMaxY - limits.nTileY - 16 * (kFastTileY - 1);

                Kernel::MakeTile(tile[0], src.pPicture + 8 * by * src.nPicturePitch + 8 * bx, src.nPicturePitch);
                pRef = ref.pMeans + 4 * by * ref.nMeansPitch + 4 * bx;

                const ptrdiff_t offset = by * out.stride + bx;
                Kernel::RowsToLanes(tc.predictorX, predicted.x + offset, predicted.stride);
                Kernel::RowsToLanes(tc.predictorY, predicted.y + offset, predicted.stride);
                Kernel::RowsToLanes(reinterpret_cast<int16_t *>(tc.lambda), reinterpret_cast<const int16_t *>(predicted.sad + offset), predicted.stride);
                memset(tc.cost, 0xFF, sizeof(tc.cost));
                memset(tc.best, 0, sizeof(tc.best));

                if (!coarser) {
                    for (int y = -exhaustiveRange; y <= exhaustiveRange; y++)
                        for (int x = -exhaustiveRange; x <= exhaustiveRange; x++)
                            CheckMV(2 * x, 2 * y);
                } else {
                    CheckMV(0, 0);
                    CheckCoarserMVs(bx, by, *coarser, src.nWidth, src.nHeight);

                    int numbers[kFastLanes];
                    const int n = GetBestVectors(valid, numbers);
                    for (int j = 0; j < n; j++) {
                        const int vx = vectorX[numbers[j]];
                        const int vy = vectorY[numbers[j]];
                        CheckNewMV(vx, vy - 2);
                        CheckNewMV(vx - 2, vy);
                        CheckNewMV(vx + 2, vy);
                        CheckNewMV(vx, vy + 2);
                    }
                }

                StoreTile(valid, out, offset);
            }
        }
    }

    // The mean of the four nearest vectors of the coarser level, 9:3:3:1, and in place of the SADs what it costs to leave it:
    // the better the coarser block matches, the more
    static void Predict(const FastVectorField &predicted, const FastVectorField &coarser, int level, const FastSearchParams &params) noexcept {
        const float lambda = static_cast<float>(params.lambda) * static_cast<float>(1 << level) * 32.0f * (level == 0 ? 0.5f : 1.0f);
        const float lsad = static_cast<float>(params.lsad * 4);

        for (int by = 0; by < predicted.nBlkY; by++) {
            const ptrdiff_t nearRow = (by / 2) * coarser.stride;
            const ptrdiff_t farRow = (by % 2 == 1) ? nearRow + coarser.stride : nearRow - coarser.stride;
            const ptrdiff_t offset = by * predicted.stride;
            Kernel::PredictVectors(predicted.x + offset, coarser.x + nearRow, coarser.x + farRow, predicted.nBlkX);
            Kernel::PredictVectors(predicted.y + offset, coarser.y + nearRow, coarser.y + farRow, predicted.nBlkX);
            Kernel::PredictLambda(predicted.sad + offset, coarser.sad + nearRow, lambda, lsad, predicted.nBlkX);
        }
    }

    template<typename T>
    static void PadField(T *p, const FastVectorField &field) noexcept {
        constexpr int border = kFastFieldBorder;
        for (int by = 0; by < field.nBlkY; by++) {
            T *row = p + by * field.stride;
            for (int i = 1; i <= border; i++) {
                row[-i] = row[0];
                row[field.nBlkX - 1 + i] = row[field.nBlkX - 1];
            }
        }
        const size_t rowSize = (field.nBlkX + 2 * border) * sizeof(T);
        T *first = p - border;
        T *last = first + (field.nBlkY - 1) * field.stride;
        for (int i = 1; i <= border; i++) {
            memcpy(first - i * field.stride, first, rowSize);
            memcpy(last + i * field.stride, last, rowSize);
        }
    }

    // The SAD of a block on pixels instead of means, always in 8 bits. Half of the rows of luma and a quarter of those of
    // chroma are enough, as many even as odd ones since these are different moments in interlaced clips
    template<typename PixelType>
    static int BlockSAD(const FastSuperPlanes &src, const FastSuperPlanes &ref, bool chroma, int x, int y, int vx, int vy) noexcept {
        const FastLevel &srcLuma = src.levels[0]; // has 8 bits in any case
        const FastLevel &refLuma = ref.levels[0];
        int sad = Kernel::template PixelSAD<uint8_t>(srcLuma.pPicture + y * srcLuma.nPicturePitch + x, srcLuma.nPicturePitch,
            refLuma.pPicture + (y + (vy >> 1)) * refLuma.nPicturePitch + x + (vx >> 1), refLuma.nPicturePitch,
            vx & 1, (vy & 1) * refLuma.nPicturePitch, 3, 4, 0);
        if (chroma) {
            const ptrdiff_t nSrcPitch = src.nChromaPitch / static_cast<ptrdiff_t>(sizeof(PixelType));
            const ptrdiff_t nRefPitch = ref.nChromaPitch / static_cast<ptrdiff_t>(sizeof(PixelType));
            sad += 2 * Kernel::template PixelSAD<PixelType>(reinterpret_cast<const PixelType *>(src.pChroma) + (y / 2 + 1) * nSrcPitch + x, nSrcPitch,
                reinterpret_cast<const PixelType *>(ref.pChroma) + (y / 2 + 1 + (vy >> 2)) * nRefPitch + x + 2 * (vx >> 2), nRefPitch,
                vx & 2, ((vy >> 1) & 1) * nRefPitch, 5, 1, src.bitsPerSample - 8);
        }
        return std::min(sad * kFastSADScale[(vx & 1) + (vy & 1)] >> 8, 65535);
    }

    template<typename PixelType>
    static void ExportField(uint8_t *pDst, ptrdiff_t nDstPitch, const FastVectorField &field, const FastSuperPlanes &src, const FastSuperPlanes &ref, bool chroma) noexcept {
        for (int by = 0; by < field.nBlkY; by++) {
            const int16_t *x = field.x + by * field.stride;
            const int16_t *y = field.y + by * field.stride;
            memcpy(pDst + by * nDstPitch, x, field.nBlkX * sizeof(int16_t));
            memcpy(pDst + (field.nBlkY + by) * nDstPitch, y, field.nBlkX * sizeof(int16_t));
            uint16_t *sad = reinterpret_cast<uint16_t *>(pDst + (2 * field.nBlkY + by) * nDstPitch);
            for (int bx = 0; bx < field.nBlkX; bx++)
                sad[bx] = static_cast<uint16_t>(BlockSAD<PixelType>(src, ref, chroma, 8 * bx, 8 * by, x[bx], y[bx]));
        }
    }

    static int BlockCount(int size) noexcept {
        return (size - 8) / 8;
    }

    static ptrdiff_t FieldStride(int nBlkX) noexcept {
        return RoundUpToAlignment((nBlkX + 2 * kFastFieldBorder + 24) * static_cast<int>(sizeof(int16_t))) / sizeof(int16_t);
    }

    static size_t FieldPlaneSize(int nBlkX, int nBlkY) noexcept {
        return FieldStride(nBlkX) * (nBlkY + 2 * kFastFieldBorder + kFastTileY);
    }

public:
    // Two fields to go from level to level and one for the predictions, each of three planes
    static size_t WorkspaceSize(int nBlkX, int nBlkY) noexcept {
        return sizeof(FastTileSearch) + 9 * FieldPlaneSize(nBlkX, nBlkY) * sizeof(int16_t);
    }

    static void SearchMVs(uint8_t *pDst, ptrdiff_t nDstPitch, const FastSuperPlanes &src, const FastSuperPlanes &ref, const FastSearchParams &params, bool chroma, uint8_t *workspace) noexcept {
        FastTileSearch &search = *reinterpret_cast<FastTileSearch *>(workspace);
        memset(search.marks, 0, sizeof(search.marks));
        search.nTile = 0;

        const int nBlkX = BlockCount(src.levels[0].nWidth);
        const ptrdiff_t stride = FieldStride(nBlkX);
        const size_t planeSize = FieldPlaneSize(nBlkX, BlockCount(src.levels[0].nHeight));
        int16_t *planes = reinterpret_cast<int16_t *>(workspace + sizeof(FastTileSearch));

        FastVectorField fields[3]; // the last one is for the predictions
        for (int i = 0; i < 3; i++) {
            int16_t *p = planes + 3 * i * planeSize + kFastFieldBorder * stride + kFastFieldBorder;
            fields[i].stride = stride;
            fields[i].x = p;
            fields[i].y = p + planeSize;
            fields[i].sad = reinterpret_cast<uint16_t *>(p + 2 * planeSize);
        }

        for (int level = src.nLevels - 1; level >= 0; level--) {
            FastVectorField &out = fields[level % 2];
            FastVectorField &predicted = fields[2];
            const FastVectorField *coarser = level == src.nLevels - 1 ? nullptr : &fields[(level + 1) % 2];
            out.nBlkX = predicted.nBlkX = BlockCount(src.levels[level].nWidth);
            out.nBlkY = predicted.nBlkY = BlockCount(src.levels[level].nHeight);

            if (coarser) {
                Predict(predicted, *coarser, level, params);
            } else {
                const size_t size = (out.nBlkY + kFastTileY - 1) * stride * sizeof(int16_t);
                memset(predicted.x, 0, size);
                memset(predicted.y, 0, size);
                memset(predicted.sad, 0, size);
            }

            search.SearchLevel(src.levels[level], ref.levels[level], params.nReach >> std::min(level, 3), coarser, predicted, out);
            PadField(out.x, out);
            PadField(out.y, out);
            PadField(out.sad, out);
        }

        if (src.bytesPerSample == 1)
            ExportField<uint8_t>(pDst, nDstPitch, fields[0], src, ref, chroma);
        else
            ExportField<uint16_t>(pDst, nDstPitch, fields[0], src, ref, chroma);
    }
};
