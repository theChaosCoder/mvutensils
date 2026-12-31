#include "FastSearch.h"

#if defined(MVTOOLS_X86)

#include <immintrin.h>

#include "FastSearchShared.h"

// Two registers hold a value for all lanes, the first one the even columns and the second one the odd ones. For the
// comments on what the functions do see FastSearchKernel_C.
struct FastSearchKernel_AVX2 {
    static MVU_FORCE_INLINE __m256i Load(const void *p) noexcept {
        return _mm256_load_si256(static_cast<const __m256i *>(p));
    }

    static MVU_FORCE_INLINE __m256i LoadUnaligned(const void *p) noexcept {
        return _mm256_loadu_si256(static_cast<const __m256i *>(p));
    }

    static MVU_FORCE_INLINE __m256i LoadHalves(const int16_t *low, const int16_t *high) noexcept {
        return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(low))), _mm_loadu_si128(reinterpret_cast<const __m128i *>(high)), 1);
    }

    static MVU_FORCE_INLINE void Store(void *p, __m256i v) noexcept {
        _mm256_store_si256(static_cast<__m256i *>(p), v);
    }

    static MVU_FORCE_INLINE void StoreUnaligned(void *p, __m256i v) noexcept {
        _mm256_storeu_si256(static_cast<__m256i *>(p), v);
    }

    // Two rows are stored together, first the even cells and then the odd ones, so that the 8 bytes _mm256_sad_epu8 adds up
    // belong to one cell. See WeaveRows for the reference
    static MVU_FORCE_INLINE void MakeTile(uint8_t *pTile, const uint8_t *pSrc, ptrdiff_t nSrcPitch) noexcept {
        const __m256i ones = _mm256_set1_epi8(1);
        const __m256i rounding = _mm256_set1_epi16(2);

        for (int i = 0; i < 2; i++) {
            // Sums of two neighbours in the left and in the right half of a row
            auto sums = [&](int y, int x) { return _mm256_maddubs_epi16(LoadUnaligned(pSrc + y * nSrcPitch + x + i), ones); };
            auto store = [&](uint8_t *pDst, __m256i left0, __m256i right0, __m256i left1, __m256i right1) {
                __m256 left = _mm256_castsi256_ps(_mm256_packus_epi16(_mm256_srli_epi16(left0, 2), _mm256_srli_epi16(left1, 2)));
                __m256 right = _mm256_castsi256_ps(_mm256_packus_epi16(_mm256_srli_epi16(right0, 2), _mm256_srli_epi16(right1, 2)));
                Store(pDst, _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(left, right, 0x88)), 0xD8));
                Store(pDst + 32, _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(left, right, 0xDD)), 0xD8));
            };

            __m256i left0 = sums(0, 0);
            __m256i right0 = sums(0, 32);
            for (int y = 0; y < 40; y += 4) {
                // Every second row brings the rounding of the squares above and below it
                const __m256i left1 = _mm256_add_epi16(sums(y + 1, 0), rounding);
                const __m256i right1 = _mm256_add_epi16(sums(y + 1, 32), rounding);
                const __m256i left2 = sums(y + 2, 0);
                const __m256i right2 = sums(y + 2, 32);
                const __m256i left3 = _mm256_add_epi16(sums(y + 3, 0), rounding);
                const __m256i right3 = _mm256_add_epi16(sums(y + 3, 32), rounding);
                const __m256i left4 = sums(y + 4, 0);
                const __m256i right4 = sums(y + 4, 32);
                uint8_t *pDst = pTile + i * kFastTileSize + 16 * y;
                store(pDst, _mm256_add_epi16(left0, left1), _mm256_add_epi16(right0, right1), _mm256_add_epi16(left2, left3), _mm256_add_epi16(right2, right3));
                store(pDst + 2 * kFastTileSize, _mm256_add_epi16(left1, left2), _mm256_add_epi16(right1, right2), _mm256_add_epi16(left3, left4), _mm256_add_epi16(right3, right4));
                left0 = left4;
                right0 = right4;
            }
        }
    }

    static MVU_FORCE_INLINE void WeaveRows(const uint8_t *pRow0, const uint8_t *pRow1, __m256i &even, __m256i &odd) noexcept {
        const __m256i a = LoadUnaligned(pRow0);
        const __m256i b = LoadUnaligned(pRow1);
        even = _mm256_blend_epi32(a, _mm256_slli_epi64(b, 32), 0xAA);
        odd = _mm256_blend_epi32(_mm256_srli_epi64(a, 32), b, 0xAA);
    }

    static MVU_FORCE_INLINE void TileSAD(uint16_t *pSAD, const uint8_t *pTile, const uint8_t *pRef, ptrdiff_t nRefPitch) noexcept {
        // The cells of a column, the last four rows of them as 16 bit numbers, and the same one row of cells earlier
        __m256i even = _mm256_setzero_si256();
        __m256i odd = even;
        __m256i evenBefore = even;
        __m256i oddBefore = even;
        for (int j = 0; j < 5; j++) {
            __m256i even0, odd0, even1, odd1;
            WeaveRows(pRef, pRef + nRefPitch, even0, odd0);
            WeaveRows(pRef + 2 * nRefPitch, pRef + 3 * nRefPitch, even1, odd1);
            const __m256i sadEven = _mm256_add_epi16(_mm256_sad_epu8(even0, Load(pTile)), _mm256_sad_epu8(even1, Load(pTile + 64)));
            const __m256i sadOdd = _mm256_add_epi16(_mm256_sad_epu8(odd0, Load(pTile + 32)), _mm256_sad_epu8(odd1, Load(pTile + 96)));
            evenBefore = even;
            oddBefore = odd;
            even = _mm256_or_si256(_mm256_srli_epi64(even, 16), _mm256_slli_epi64(sadEven, 48));
            odd = _mm256_or_si256(_mm256_srli_epi64(odd, 16), _mm256_slli_epi64(sadOdd, 48));
            pRef += 4 * nRefPitch;
            pTile += 128;
        }
        even = _mm256_add_epi16(even, evenBefore);
        odd = _mm256_add_epi16(odd, oddBefore);
        Store(pSAD, _mm256_slli_epi16(_mm256_add_epi16(even, odd), 2));
        Store(pSAD + 16, _mm256_slli_epi16(_mm256_add_epi16(odd, _mm256_permute4x64_epi64(even, 0xF9)), 2));
    }

    static MVU_FORCE_INLINE __m256i Cost(const FastTileCosts &tc, const uint16_t *pSAD, int vx, int vy, int offset) noexcept {
        const __m256i limit = _mm256_set1_epi16(63);
        const __m256i dx = _mm256_min_epi16(_mm256_abs_epi16(_mm256_sub_epi16(Load(tc.predictorX + offset), _mm256_set1_epi16(static_cast<short>(vx)))), limit);
        const __m256i dy = _mm256_min_epi16(_mm256_abs_epi16(_mm256_sub_epi16(Load(tc.predictorY + offset), _mm256_set1_epi16(static_cast<short>(vy)))), limit);
        const __m256i distance = _mm256_slli_epi16(_mm256_add_epi16(_mm256_mullo_epi16(dx, dx), _mm256_mullo_epi16(dy, dy)), 3);
        return _mm256_adds_epu16(Load(pSAD + offset), _mm256_mulhi_epu16(distance, Load(tc.lambda + offset)));
    }

    static MVU_FORCE_INLINE void UpdateBest(FastTileCosts &tc, __m256i cost, int i, int offset) noexcept {
        const __m256i before = Load(tc.cost + offset);
        const __m256i lowest = _mm256_min_epu16(before, cost);
        Store(tc.cost + offset, lowest);
        Store(tc.best + offset, _mm256_blendv_epi8(_mm256_set1_epi16(static_cast<short>(i)), Load(tc.best + offset), _mm256_cmpeq_epi16(lowest, before)));
    }

    static MVU_FORCE_INLINE void UpdateCosts(FastTileCosts &tc, const uint16_t *pSAD, int vx, int vy, int i) noexcept {
        for (int offset = 0; offset < kFastLanes; offset += 16)
            UpdateBest(tc, Cost(tc, pSAD, vx, vy, offset), i, offset);
    }

    static MVU_NOINLINE void UpdateCostsAtBorder(FastTileCosts &tc, const uint16_t *pSAD, int vx, int vy, int i, const FastTileLimits &limits) noexcept {
        const __m256i columns = _mm256_setr_epi16(0, 0, 0, 0, 32, 32, 32, 32, 64, 64, 64, 64, 96, 96, 96, 96);
        const __m256i rows = _mm256_setr_epi16(0, 16, 32, 48, 0, 16, 32, 48, 0, 16, 32, 48, 0, 16, 32, 48);
        auto set1 = [](int x) { return _mm256_set1_epi16(static_cast<short>(x)); };
        for (int offset = 0; offset < kFastLanes; offset += 16) {
            const __m256i x = _mm256_add_epi16(set1(limits.nTileX + vx + offset), columns);
            const __m256i y = _mm256_add_epi16(set1(limits.nTileY + vy), rows);
            const __m256i outside = _mm256_or_si256(
                _mm256_or_si256(_mm256_cmpgt_epi16(set1(limits.nMin), x), _mm256_cmpgt_epi16(x, set1(limits.nMaxX))),
                _mm256_or_si256(_mm256_cmpgt_epi16(set1(limits.nMin), y), _mm256_cmpgt_epi16(y, set1(limits.nMaxY))));
            UpdateBest(tc, _mm256_or_si256(Cost(tc, pSAD, vx, vy, offset), outside), i, offset);
        }
    }

    static MVU_FORCE_INLINE uint32_t LaneMask(__m256i even, __m256i odd) noexcept {
        return static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_permute4x64_epi64(_mm256_packs_epi16(even, odd), 0xD8)));
    }

    static MVU_FORCE_INLINE uint32_t LanesEqual(const uint16_t *pLanes, int i) noexcept {
        const __m256i number = _mm256_set1_epi16(static_cast<short>(i));
        return LaneMask(_mm256_cmpeq_epi16(Load(pLanes), number), _mm256_cmpeq_epi16(Load(pLanes + 16), number));
    }

    static MVU_FORCE_INLINE uint32_t LanesFarFrom(const int16_t *x, const int16_t *y, int vx, int vy) noexcept {
        auto farFrom = [](const int16_t *p, int v) {
            return _mm256_cmpgt_epi16(_mm256_abs_epi16(_mm256_sub_epi16(Load(p), _mm256_set1_epi16(static_cast<short>(v)))), _mm256_set1_epi16(2));
        };
        return LaneMask(_mm256_or_si256(farFrom(x, vx), farFrom(y, vy)), _mm256_or_si256(farFrom(x + 16, vx), farFrom(y + 16, vy)));
    }

    static MVU_FORCE_INLINE void LoadCoarserVectors(int16_t *pDst, const int16_t *pSrc, ptrdiff_t stride) noexcept {
        Store(pDst, _mm256_slli_epi16(LoadHalves(pSrc + stride, pSrc + 2 * stride), 1));
        Store(pDst + 16, _mm256_slli_epi16(LoadHalves(pSrc, pSrc + 3 * stride), 1));
    }

    static MVU_FORCE_INLINE __m256i HalfPel(__m256i before, __m256i middle, __m256i after) noexcept {
        const __m256i high = _mm256_max_epu16(before, after);
        const __m256i tie = _mm256_mulhi_epu16(middle, _mm256_set1_epi16(kFastHalfTie * 256));
        const __m256i low = _mm256_subs_epu16(_mm256_subs_epu16(_mm256_min_epu16(before, after), middle), tie);
        const __m256i limit = _mm256_mulhi_epu16(_mm256_subs_epu16(high, middle), _mm256_set1_epi16(kFastHalfBias * 256));
        const __m256i none = _mm256_cmpeq_epi16(_mm256_subs_epu16(limit, low), _mm256_setzero_si256());
        const __m256i minusSign = _mm256_or_si256(_mm256_cmpeq_epi16(high, before), _mm256_set1_epi16(1)); // -1 or 1
        return _mm256_andnot_si256(none, _mm256_sub_epi16(_mm256_setzero_si256(), minusSign));
    }

    static MVU_FORCE_INLINE void AddResult(FastTileResult &result, const FastTileCosts &tc, int i, int vx, int vy, const uint16_t *pSAD,
        const uint16_t *pLeft, const uint16_t *pRight, const uint16_t *pUp, const uint16_t *pDown) noexcept {
        for (int offset = 0; offset < kFastLanes; offset += 16) {
            const __m256i mask = _mm256_cmpeq_epi16(Load(tc.best + offset), _mm256_set1_epi16(static_cast<short>(i)));
            const __m256i sad = Load(pSAD + offset);
            __m256i x = _mm256_set1_epi16(static_cast<short>(vx));
            __m256i y = _mm256_set1_epi16(static_cast<short>(vy));
            if (pLeft)
                x = _mm256_add_epi16(x, HalfPel(Load(pLeft + offset), sad, Load(pRight + offset)));
            if (pUp)
                y = _mm256_add_epi16(y, HalfPel(Load(pUp + offset), sad, Load(pDown + offset)));
            Store(result.x + offset, _mm256_blendv_epi8(Load(result.x + offset), x, mask));
            Store(result.y + offset, _mm256_blendv_epi8(Load(result.y + offset), y, mask));
            Store(result.sad + offset, _mm256_blendv_epi8(Load(result.sad + offset), sad, mask));
        }
    }

    static MVU_FORCE_INLINE void RowsToLanes(int16_t *pLanes, const int16_t *pRows, ptrdiff_t stride) noexcept {
        const __m256i a = LoadHalves(pRows, pRows + 2 * stride);
        const __m256i b = LoadHalves(pRows + stride, pRows + 3 * stride);
        const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        Store(pLanes, _mm256_permutevar8x32_epi32(_mm256_blend_epi16(a, _mm256_slli_epi32(b, 16), 0xAA), order));
        Store(pLanes + 16, _mm256_permutevar8x32_epi32(_mm256_blend_epi16(_mm256_srli_epi32(a, 16), b, 0xAA), order));
    }

    static MVU_FORCE_INLINE void LanesToRows(int16_t *pRows, ptrdiff_t stride, const int16_t *pLanes) noexcept {
        const __m256i order = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
        const __m256i even = _mm256_permutevar8x32_epi32(Load(pLanes), order);
        const __m256i odd = _mm256_permutevar8x32_epi32(Load(pLanes + 16), order);
        const __m256i a = _mm256_blend_epi16(even, _mm256_slli_epi32(odd, 16), 0xAA);
        const __m256i b = _mm256_blend_epi16(_mm256_srli_epi32(even, 16), odd, 0xAA);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(pRows), _mm256_castsi256_si128(a));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(pRows + stride), _mm256_castsi256_si128(b));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(pRows + 2 * stride), _mm256_extracti128_si256(a, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(pRows + 3 * stride), _mm256_extracti128_si256(b, 1));
    }

    static void PredictVectors(int16_t *pDst, const int16_t *pNear, const int16_t *pFar, int nBlkX) noexcept {
        const __m256i three = _mm256_set1_epi16(3);
        auto oneToThree = [&](int i) { return _mm256_add_epi16(_mm256_mullo_epi16(LoadUnaligned(pNear + i), three), LoadUnaligned(pFar + i)); };
        for (int i = 0; 2 * i < nBlkX; i += 16) {
            const __m256i middle = _mm256_mullo_epi16(oneToThree(i), three);
            const __m256i left = _mm256_srai_epi16(_mm256_add_epi16(middle, oneToThree(i - 1)), 3);
            const __m256i right = _mm256_srai_epi16(_mm256_add_epi16(middle, oneToThree(i + 1)), 3);
            const __m256i a = _mm256_unpacklo_epi16(left, right);
            const __m256i b = _mm256_unpackhi_epi16(left, right);
            StoreUnaligned(pDst + 2 * i, _mm256_permute2x128_si256(a, b, 0x20));
            StoreUnaligned(pDst + 2 * i + 16, _mm256_permute2x128_si256(a, b, 0x31));
        }
    }

    static MVU_FORCE_INLINE __m256 LoadSADs(const uint16_t *p) noexcept {
        return _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p))));
    }

    static MVU_FORCE_INLINE __m128i ToWords(__m256i v) noexcept {
        return _mm_packus_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    }

    static void PredictLambda(uint16_t *pDst, const uint16_t *pSAD, float lambda, float lsad, int nBlkX) noexcept {
        const __m256 lsads = _mm256_set1_ps(lsad);
        for (int i = 0; 2 * i < nBlkX; i += 8) {
            const __m256 scale = _mm256_div_ps(lsads, _mm256_add_ps(lsads, _mm256_mul_ps(LoadSADs(pSAD + i), _mm256_set1_ps(0.5f))));
            const __m256 cost = _mm256_min_ps(_mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(lambda), scale), scale), _mm256_set1_ps(65535.0f));
            const __m128i words = ToWords(_mm256_cvttps_epi32(cost));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(pDst + 2 * i), _mm_unpacklo_epi16(words, words));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(pDst + 2 * i + 8), _mm_unpackhi_epi16(words, words));
        }
    }

    // Two rows of 16 samples
    static MVU_FORCE_INLINE __m256i LoadRows(const uint8_t *p, ptrdiff_t distance, int) noexcept {
        return LoadHalves(reinterpret_cast<const int16_t *>(p), reinterpret_cast<const int16_t *>(p + distance));
    }

    static MVU_FORCE_INLINE __m256i LoadRows(const uint16_t *p, ptrdiff_t distance, int shift) noexcept {
        const __m128i bits = _mm_cvtsi32_si128(shift);
        return _mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_srl_epi16(LoadUnaligned(p), bits), _mm256_srl_epi16(LoadUnaligned(p + distance), bits)), 0xD8);
    }

    template<typename PixelType>
    static MVU_FORCE_INLINE int PixelSAD(const PixelType *pSrc, ptrdiff_t nSrcPitch, const PixelType *pRef, ptrdiff_t nRefPitch, int right, ptrdiff_t down, int distance, int pairs, int shift) noexcept {
        __m256i sum = _mm256_setzero_si256();
        for (int i = 0; i < pairs; i++) {
            const PixelType *r = pRef + 4 * i * nRefPitch;
            auto reference = [&](ptrdiff_t offset) { return LoadRows(r + offset, distance * nRefPitch, shift); };
            const __m256i above = _mm256_avg_epu8(reference(0), reference(right));
            const __m256i below = _mm256_avg_epu8(reference(down), reference(down + right));
            sum = _mm256_add_epi64(sum, _mm256_sad_epu8(LoadRows(pSrc + 4 * i * nSrcPitch, distance * nSrcPitch, shift), _mm256_avg_epu8(above, below)));
        }
        const __m128i half = _mm_add_epi64(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
        return _mm_cvtsi128_si32(_mm_add_epi64(half, _mm_unpackhi_epi64(half, half)));
    }
};

void selectFastSearchFunctionAVX2(FastSearchFunction &search) {
    search = FastTileSearch<FastSearchKernel_AVX2>::SearchMVs;
}

#endif
