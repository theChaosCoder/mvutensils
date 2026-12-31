#include "FastSuper.h"

#if defined(MVTOOLS_X86)

#include <immintrin.h>

static void FastMeans_avx2(uint8_t *pDst, const uint8_t *pSrc, ptrdiff_t nSrcPitch, int nWidth) {
    const uint8_t *pSrcNext = pSrc + nSrcPitch;
    const __m256i ones = _mm256_set1_epi8(1);
    const __m256i rounding = _mm256_set1_epi16(2);

    auto sixteen = [&](int x) {
        __m256i a = _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(pSrc + 2 * x)), ones);
        __m256i b = _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(pSrcNext + 2 * x)), ones);
        return _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(a, b), rounding), 2);
    };

    int x = 0;
    for (; x + 32 <= nWidth; x += 32)
        _mm256_storeu_si256((__m256i *)(pDst + x), _mm256_permute4x64_epi64(_mm256_packus_epi16(sixteen(x), sixteen(x + 16)), 0xD8));
    for (; x < nWidth; x++)
        pDst[x] = static_cast<uint8_t>((pSrc[2 * x] + pSrc[2 * x + 1] + pSrcNext[2 * x] + pSrcNext[2 * x + 1] + 2) >> 2);
}

static void FastInterleave_avx2(uint8_t *pDst, const uint8_t *pSrcU, const uint8_t *pSrcV, int nWidth) {
    int x = 0;
    for (; x + 32 <= nWidth; x += 32) {
        __m256i u = _mm256_permute4x64_epi64(_mm256_loadu_si256((const __m256i *)(pSrcU + x)), 0xD8);
        __m256i v = _mm256_permute4x64_epi64(_mm256_loadu_si256((const __m256i *)(pSrcV + x)), 0xD8);
        _mm256_storeu_si256((__m256i *)(pDst + 2 * x), _mm256_unpacklo_epi8(u, v));
        _mm256_storeu_si256((__m256i *)(pDst + 2 * x + 32), _mm256_unpackhi_epi8(u, v));
    }
    for (; x < nWidth; x++) {
        pDst[2 * x] = pSrcU[x];
        pDst[2 * x + 1] = pSrcV[x];
    }
}

static void FastInterleave16_avx2(uint16_t *pDst, const uint16_t *pSrcU, const uint16_t *pSrcV, int nWidth) {
    int x = 0;
    for (; x + 16 <= nWidth; x += 16) {
        __m256i u = _mm256_permute4x64_epi64(_mm256_loadu_si256((const __m256i *)(pSrcU + x)), 0xD8);
        __m256i v = _mm256_permute4x64_epi64(_mm256_loadu_si256((const __m256i *)(pSrcV + x)), 0xD8);
        _mm256_storeu_si256((__m256i *)(pDst + 2 * x), _mm256_unpacklo_epi16(u, v));
        _mm256_storeu_si256((__m256i *)(pDst + 2 * x + 16), _mm256_unpackhi_epi16(u, v));
    }
    for (; x < nWidth; x++) {
        pDst[2 * x] = pSrcU[x];
        pDst[2 * x + 1] = pSrcV[x];
    }
}

static void FastRoundTo8_avx2(uint8_t *pDst, const uint16_t *pSrc, int nWidth, int bitsPerSample) {
    const int shift = bitsPerSample - 8;
    const int rounding = (1 << shift) >> 1;
    const __m128i count = _mm_cvtsi32_si128(shift);
    const __m256i roundings = _mm256_set1_epi16(static_cast<int16_t>(rounding));
    const __m256i top = _mm256_set1_epi16(255);

    auto sixteen = [&](int x) {
        __m256i v = _mm256_adds_epu16(_mm256_loadu_si256((const __m256i *)(pSrc + x)), roundings);
        return _mm256_min_epu16(_mm256_srl_epi16(v, count), top);
    };

    int x = 0;
    for (; x + 32 <= nWidth; x += 32)
        _mm256_storeu_si256((__m256i *)(pDst + x), _mm256_permute4x64_epi64(_mm256_packus_epi16(sixteen(x), sixteen(x + 16)), 0xD8));
    for (; x < nWidth; x++) {
        const int v = pSrc[x] + rounding;
        const int rounded = (v < 65535 ? v : 65535) >> shift;
        pDst[x] = static_cast<uint8_t>(rounded < 255 ? rounded : 255);
    }
}

void selectFastSuperFunctionsAVX2(FastSuperFunctions &functions) {
    functions = { FastMeans_avx2, FastInterleave_avx2, FastInterleave16_avx2, FastRoundTo8_avx2 };
}

#endif
