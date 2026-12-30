// Overlap copy (really addition)
// Copyright(c)2006 A.G.Balakhnin aka Fizick

// This program is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation; either version 2 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program; if not, write to the Free Software
// Foundation, Inc., 675 Mass Ave, Cambridge, MA 02139, USA, or visit
// http://www.gnu.org/copyleft/gpl.html .

#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <algorithm>
#include <numbers>

#include "CPU.h"
#include "FunctionTable.h"
#include "Overlap.h"

void OverlapWindows::Init(int nx, int ny, int ox, int oy, int channels) {
    this->nx = nx;
    this->ny = ny;
    this->ox = ox;
    this->oy = oy;
    this->size = nx * channels * ny;

    // The weights along one axis: raised cosines over the overlap with each neighbour, 1 everywhere else.
    // neighbours: 1 = the previous block, 2 = the next one, 3 = both
    auto axis = [](int n, int o, int neighbours) {
        std::vector<float> w(n, 1.0f);
        for (int i = 0; i < o; i++) {
            const float rising = cosf(std::numbers::pi_v<float> * (i - o + 0.5f) / (o * 2));
            const float falling = cosf(std::numbers::pi_v<float> * (i + 0.5f) / (o * 2));
            if (neighbours & 1)
                w[i] = rising * rising;
            if (neighbours & 2)
                w[n - o + i] = falling * falling;
        }
        return w;
    };

    windows.resize(size * 16);
    int16_t *win = windows.data(); // in the order GetWindow expects
    for (int neighboursY = 0; neighboursY < 4; neighboursY++) {
        const std::vector<float> wy = axis(ny, oy, neighboursY);
        for (int neighboursX = 0; neighboursX < 4; neighboursX++) {
            const std::vector<float> wx = axis(nx, ox, neighboursX);
            for (int j = 0; j < ny; j++)
                for (int i = 0; i < nx * channels; i++)
                    *win++ = static_cast<int16_t>(wy[j] * wx[i / channels] * 2048 + 0.5f);
        }
    }
}

template <unsigned blockWidth, unsigned blockHeight, typename PixelType2, typename PixelType>
void overlaps_c(uint8_t * MVU_RESTRICT pDst8, ptrdiff_t nDstPitch, const uint8_t * MVU_RESTRICT pSrc8, ptrdiff_t nSrcPitch, const int16_t * MVU_RESTRICT pWin, ptrdiff_t nWinPitch) {
    /* pWin from 0 to 2048 */
    for (unsigned j = 0; j < blockHeight; j++) {
        for (unsigned i = 0; i < blockWidth; i++) {
            PixelType2 *pDst = (PixelType2 *)pDst8;
            const PixelType *pSrc = (const PixelType *)pSrc8;

            pDst[i] += ShiftDivide<6, 0>(pSrc[i] * pWin[i]);
        }
        pDst8 += nDstPitch;
        pSrc8 += nSrcPitch;
        pWin += nWinPitch;
    }
}


#if defined(MVTOOLS_X86)


#include <emmintrin.h>


template <unsigned blockWidth, unsigned blockHeight>
struct OverlapsWrapper {
    static_assert(blockWidth >= 8, "");

    static void overlaps_sse2(uint8_t * MVU_RESTRICT pDst8, ptrdiff_t nDstPitch, const uint8_t * MVU_RESTRICT pSrc, ptrdiff_t nSrcPitch, const int16_t * MVU_RESTRICT pWin, ptrdiff_t nWinPitch) {
        /* pWin from 0 to 2048 */
        for (unsigned y = 0; y < blockHeight; y++) {
            for (unsigned x = 0; x < blockWidth; x += 8) {
                uint16_t *pDst = (uint16_t *)pDst8;

                __m128i src = _mm_loadl_epi64((const __m128i *)&pSrc[x]);
                __m128i win = _mm_loadu_si128((const __m128i *)&pWin[x]);
                __m128i dst = _mm_loadu_si128((__m128i *)&pDst[x]);

                // (src * win) >> 6 as the high 16 bits of (src<<8)*(win<<2) =
                // src*win*2^10 (>>16 nets >>6). One mulhi replaces the
                // mullo/mulhi/srli/slli/or split-product sequence.
                src = _mm_unpacklo_epi8(_mm_setzero_si128(), src); // widen + (src << 8)
                win = _mm_slli_epi16(win, 2);                       // win << 2
                dst = _mm_adds_epu16(dst, _mm_mulhi_epu16(src, win));
                _mm_storeu_si128((__m128i *)&pDst[x], dst);
            }

            pDst8 += nDstPitch;
            pSrc += nSrcPitch;
            pWin += nWinPitch;
        }
    }

};


template <unsigned blockHeight>
struct OverlapsWrapper<4, blockHeight> {

    static void overlaps_sse2(uint8_t * MVU_RESTRICT pDst, ptrdiff_t nDstPitch, const uint8_t * MVU_RESTRICT pSrc, ptrdiff_t nSrcPitch, const int16_t * MVU_RESTRICT pWin, ptrdiff_t nWinPitch) {
        /* pWin from 0 to 2048 */
        for (unsigned y = 0; y < blockHeight; y++) {
            __m128i src = _mm_cvtsi32_si128(*(const int *)pSrc);
            __m128i win = _mm_loadl_epi64((const __m128i *)pWin);
            __m128i dst = _mm_loadl_epi64((const __m128i *)pDst);

            // (src * win) >> 6 == high 16 bits of (src<<8)*(win<<2).
            src = _mm_unpacklo_epi8(_mm_setzero_si128(), src); // widen + (src << 8)
            win = _mm_slli_epi16(win, 2);                       // win << 2
            dst = _mm_adds_epu16(dst, _mm_mulhi_epu16(src, win));
            _mm_storel_epi64((__m128i *)pDst, dst);

            pDst += nDstPitch;
            pSrc += nSrcPitch;
            pWin += nWinPitch;
        }
    }

};

template <unsigned blockWidth, unsigned blockHeight>
struct OverlapsWrapper16 {
    static_assert(blockWidth >= 8, "");

    static void overlaps_sse2(uint8_t * MVU_RESTRICT pDst8, ptrdiff_t nDstPitch, const uint8_t * MVU_RESTRICT pSrc8, ptrdiff_t nSrcPitch, const int16_t * MVU_RESTRICT pWin, ptrdiff_t nWinPitch) {
        for (unsigned y = 0; y < blockHeight; y++) {
            uint32_t *pDst = (uint32_t *)pDst8;
            const uint16_t *pSrc = (const uint16_t *)pSrc8;
            for (unsigned x = 0; x < blockWidth; x += 8) {
                __m128i src = _mm_loadu_si128((const __m128i *)&pSrc[x]);
                __m128i win = _mm_loadu_si128((const __m128i *)&pWin[x]);
                __m128i lo = _mm_mullo_epi16(src, win);
                __m128i hi = _mm_mulhi_epu16(src, win);
                __m128i p0 = _mm_srli_epi32(_mm_unpacklo_epi16(lo, hi), 6);
                __m128i p1 = _mm_srli_epi32(_mm_unpackhi_epi16(lo, hi), 6);
                _mm_storeu_si128((__m128i *)&pDst[x], _mm_add_epi32(_mm_loadu_si128((const __m128i *)&pDst[x]), p0));
                _mm_storeu_si128((__m128i *)&pDst[x + 4], _mm_add_epi32(_mm_loadu_si128((const __m128i *)&pDst[x + 4]), p1));
            }
            pDst8 += nDstPitch;
            pSrc8 += nSrcPitch;
            pWin += nWinPitch;
        }
    }
};


template <unsigned blockHeight>
struct OverlapsWrapper16<4, blockHeight> {

    static void overlaps_sse2(uint8_t * MVU_RESTRICT pDst8, ptrdiff_t nDstPitch, const uint8_t * MVU_RESTRICT pSrc8, ptrdiff_t nSrcPitch, const int16_t * MVU_RESTRICT pWin, ptrdiff_t nWinPitch) {
        for (unsigned y = 0; y < blockHeight; y++) {
            uint32_t *pDst = (uint32_t *)pDst8;
            const uint16_t *pSrc = (const uint16_t *)pSrc8;

            __m128i src = _mm_loadl_epi64((const __m128i *)pSrc);
            __m128i win = _mm_loadl_epi64((const __m128i *)pWin);
            __m128i lo = _mm_mullo_epi16(src, win);
            __m128i hi = _mm_mulhi_epu16(src, win);
            __m128i p0 = _mm_srli_epi32(_mm_unpacklo_epi16(lo, hi), 6);
            _mm_storeu_si128((__m128i *)pDst, _mm_add_epi32(_mm_loadu_si128((const __m128i *)pDst), p0));

            pDst8 += nDstPitch;
            pSrc8 += nSrcPitch;
            pWin += nWinPitch;
        }
    }
};


#endif


#define KEY(width, height, bits) (unsigned)(width) << 24 | (height) << 16 | (bits) << 8

// On x86 the SSE2 kernel takes the scalar version's place directly in the map (no instruction-set
// key). Width-2 has no SSE2 kernel, so it always uses the scalar version (OVERS_C).
#if defined(MVTOOLS_X86)
#define OVERS(width, height) \
    { KEY(width, height, 8), OverlapsWrapper<width, height>::overlaps_sse2 }, \
    { KEY(width, height, 16), OverlapsWrapper16<width, height>::overlaps_sse2 }, \
    { KEY(width, height, 32), overlaps_c<width, height, float, float> },
#else
#define OVERS(width, height) \
    { KEY(width, height, 8), overlaps_c<width, height, uint16_t, uint8_t> }, \
    { KEY(width, height, 16), overlaps_c<width, height, uint32_t, uint16_t> }, \
    { KEY(width, height, 32), overlaps_c<width, height, float, float> },
#endif

#define OVERS_C(width, height) \
    { KEY(width, height, 8), overlaps_c<width, height, uint16_t, uint8_t> }, \
    { KEY(width, height, 16), overlaps_c<width, height, uint32_t, uint16_t> }, \
    { KEY(width, height, 32), overlaps_c<width, height, float, float> },

static constexpr auto overlaps_functions = std::to_array<FunctionTableEntry<OverlapsFunction>>({
    OVERS_C(2, 2)
    OVERS_C(2, 4)
    OVERS(4, 2)
    OVERS(4, 4)
    OVERS(4, 8)
    OVERS(8, 1)
    OVERS(8, 2)
    OVERS(8, 4)
    OVERS(8, 8)
    OVERS(8, 16)
    OVERS(16, 1)
    OVERS(16, 2)
    OVERS(16, 4)
    OVERS(16, 8)
    OVERS(16, 16)
    OVERS(16, 32)
    OVERS(32, 1)
    OVERS(32, 2)
    OVERS(32, 4)
    OVERS(64, 8)
    OVERS(128, 16)
    OVERS(32, 8)
    OVERS(32, 16)
    OVERS(32, 32)
    OVERS(32, 64)
    OVERS(64, 16)
    OVERS(64, 32)
    OVERS(64, 64)
    OVERS(64, 128)
    OVERS(128, 32)
    OVERS(128, 64)
    OVERS(128, 128)
});

OverlapsFunction selectOverlapsFunction(unsigned width, unsigned height, unsigned bits) {
    OverlapsFunction overs = findFunctionOrThrow(overlaps_functions, KEY(width, height, bits));

#if defined(MVTOOLS_X86)
    if (g_cpuinfo & MVU_CPU_AVX2)
        selectOverlapsFunctionAVX2(width, height, bits, overs);
#endif

    return overs;
}

#undef OVERS
#undef OVERS_C
#undef KEY
