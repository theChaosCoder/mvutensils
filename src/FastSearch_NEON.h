#pragma once

#include <arm_neon.h>

// Included by FastSearch.cpp on AArch64, where NEON doesn't have to be detected. What isn't here is left to the compiler. For
// the comments on what the functions do see FastSearchKernel_C.
struct FastSearchKernel_NEON : FastSearchKernel_C {
    static MVU_FORCE_INLINE void MakeTile(uint8_t *pTile, const uint8_t *pSrc, ptrdiff_t nSrcPitch) noexcept {
        for (int i = 0; i < 4; i++) {
            const uint8_t *a = pSrc + (i >> 1) * nSrcPitch + (i & 1);
            for (int y = 0; y < 20; y++) {
                const uint8_t *b = a + nSrcPitch;
                for (int x = 0; x < 32; x += 16) {
                    const uint16x8_t left = vpadalq_u8(vpaddlq_u8(vld1q_u8(a + 2 * x)), vld1q_u8(b + 2 * x));
                    const uint16x8_t right = vpadalq_u8(vpaddlq_u8(vld1q_u8(a + 2 * x + 16)), vld1q_u8(b + 2 * x + 16));
                    vst1q_u8(pTile + x, vrshrn_high_n_u16(vrshrn_n_u16(left, 2), right, 2));
                }
                pTile += 32;
                a += 2 * nSrcPitch;
            }
        }
    }

    // The SADs of eight cells of 4x4
    static MVU_FORCE_INLINE uint16x8_t CellSADs(const uint8_t *pTile, const uint8_t *pRef, ptrdiff_t nRefPitch) noexcept {
#if defined(__ARM_FEATURE_DOTPROD)
        const uint8x16_t ones = vdupq_n_u8(1);
        uint32x4_t left = vdupq_n_u32(0);
        uint32x4_t right = left;
        for (int y = 0; y < 4; y++) {
            left = vdotq_u32(left, vabdq_u8(vld1q_u8(pRef + y * nRefPitch), vld1q_u8(pTile + 32 * y)), ones);
            right = vdotq_u32(right, vabdq_u8(vld1q_u8(pRef + y * nRefPitch + 16), vld1q_u8(pTile + 32 * y + 16)), ones);
        }
        return vuzp1q_u16(vreinterpretq_u16_u32(left), vreinterpretq_u16_u32(right));
#else
        uint16x8_t left = vdupq_n_u16(0);
        uint16x8_t right = left;
        for (int y = 0; y < 4; y++) {
            left = vpadalq_u8(left, vabdq_u8(vld1q_u8(pRef + y * nRefPitch), vld1q_u8(pTile + 32 * y)));
            right = vpadalq_u8(right, vabdq_u8(vld1q_u8(pRef + y * nRefPitch + 16), vld1q_u8(pTile + 32 * y + 16)));
        }
        return vpaddq_u16(left, right);
#endif
    }

    static MVU_FORCE_INLINE void StoreLanes(uint16_t *pLanes, uint16x8_t row0, uint16x8_t row1, uint16x8_t row2, uint16x8_t row3) noexcept {
        const uint32x4_t even01 = vreinterpretq_u32_u16(vtrn1q_u16(row0, row1));
        const uint32x4_t even23 = vreinterpretq_u32_u16(vtrn1q_u16(row2, row3));
        const uint32x4_t odd01 = vreinterpretq_u32_u16(vtrn2q_u16(row0, row1));
        const uint32x4_t odd23 = vreinterpretq_u32_u16(vtrn2q_u16(row2, row3));
        vst1q_u16(pLanes, vreinterpretq_u16_u32(vzip1q_u32(even01, even23)));
        vst1q_u16(pLanes + 8, vreinterpretq_u16_u32(vzip2q_u32(even01, even23)));
        vst1q_u16(pLanes + 16, vreinterpretq_u16_u32(vzip1q_u32(odd01, odd23)));
        vst1q_u16(pLanes + 24, vreinterpretq_u16_u32(vzip2q_u32(odd01, odd23)));
    }

    static MVU_FORCE_INLINE void TileSAD(uint16_t *pSAD, const uint8_t *pTile, const uint8_t *pRef, ptrdiff_t nRefPitch) noexcept {
        uint16x8_t rows[4];
        uint16x8_t above = CellSADs(pTile, pRef, nRefPitch);
        for (int j = 0; j < 4; j++) {
            pTile += 4 * 32;
            pRef += 4 * nRefPitch;
            const uint16x8_t below = CellSADs(pTile, pRef, nRefPitch);
            const uint16x8_t both = vaddq_u16(above, below);
            rows[j] = vshlq_n_u16(vaddq_u16(both, vextq_u16(both, vdupq_n_u16(0), 1)), 2);
            above = below;
        }
        StoreLanes(pSAD, rows[0], rows[1], rows[2], rows[3]);
    }

    static MVU_FORCE_INLINE uint16x8_t Distance(const int16_t *pPredictor, int v) noexcept {
        return vminq_u16(vreinterpretq_u16_s16(vabdq_s16(vld1q_s16(pPredictor), vdupq_n_s16(static_cast<int16_t>(v)))), vdupq_n_u16(63));
    }

    static MVU_FORCE_INLINE uint16x8_t HighProduct(uint16x8_t a, uint16x8_t b) noexcept {
        return vuzp2q_u16(vreinterpretq_u16_u32(vmull_u16(vget_low_u16(a), vget_low_u16(b))), vreinterpretq_u16_u32(vmull_high_u16(a, b)));
    }

    static MVU_FORCE_INLINE uint16x8_t Cost(const FastTileCosts &tc, const uint16_t *pSAD, int vx, int vy, int offset) noexcept {
        const uint16x8_t dx = Distance(tc.predictorX + offset, vx);
        const uint16x8_t dy = Distance(tc.predictorY + offset, vy);
        const uint16x8_t distance = vshlq_n_u16(vmlaq_u16(vmulq_u16(dx, dx), dy, dy), 3);
        return vqaddq_u16(vld1q_u16(pSAD + offset), HighProduct(distance, vld1q_u16(tc.lambda + offset)));
    }

    static MVU_FORCE_INLINE void UpdateBest(FastTileCosts &tc, uint16x8_t cost, int i, int offset) noexcept {
        const uint16x8_t before = vld1q_u16(tc.cost + offset);
        vst1q_u16(tc.best + offset, vbslq_u16(vcltq_u16(cost, before), vdupq_n_u16(static_cast<uint16_t>(i)), vld1q_u16(tc.best + offset)));
        vst1q_u16(tc.cost + offset, vminq_u16(cost, before));
    }

    static MVU_FORCE_INLINE void UpdateCosts(FastTileCosts &tc, const uint16_t *pSAD, int vx, int vy, int i) noexcept {
        for (int offset = 0; offset < kFastLanes; offset += 8)
            UpdateBest(tc, Cost(tc, pSAD, vx, vy, offset), i, offset);
    }

    static MVU_FORCE_INLINE uint32_t LaneMask(uint16x8_t a, uint16x8_t b, uint16x8_t c, uint16x8_t d) noexcept {
        const uint8x16_t bits = vreinterpretq_u8_u64(vdupq_n_u64(0x8040201008040201));
        const uint8x16_t even = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b)), bits);
        const uint8x16_t odd = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(c), vreinterpretq_u8_u16(d)), bits);
        uint8x16_t sums = vpaddq_u8(even, odd);
        sums = vpaddq_u8(sums, sums);
        sums = vpaddq_u8(sums, sums);
        return vgetq_lane_u32(vreinterpretq_u32_u8(sums), 0);
    }

    static MVU_FORCE_INLINE uint32_t LanesEqual(const uint16_t *pLanes, int i) noexcept {
        const uint16x8_t number = vdupq_n_u16(static_cast<uint16_t>(i));
        auto equal = [&](int offset) { return vceqq_u16(vld1q_u16(pLanes + offset), number); };
        return LaneMask(equal(0), equal(8), equal(16), equal(24));
    }

    static MVU_FORCE_INLINE uint32_t LanesFarFrom(const int16_t *x, const int16_t *y, int vx, int vy) noexcept {
        auto farFrom = [&](int offset) {
            return vcgtq_u16(vmaxq_u16(Distance(x + offset, vx), Distance(y + offset, vy)), vdupq_n_u16(2));
        };
        return LaneMask(farFrom(0), farFrom(8), farFrom(16), farFrom(24));
    }

    static MVU_FORCE_INLINE int16x8_t HalfPel(uint16x8_t before, uint16x8_t middle, uint16x8_t after) noexcept {
        const uint16x8_t high = vmaxq_u16(before, after);
        const uint16x8_t tie = HighProduct(middle, vdupq_n_u16(kFastHalfTie * 256));
        const uint16x8_t low = vqsubq_u16(vqsubq_u16(vminq_u16(before, after), middle), tie);
        const uint16x8_t limit = HighProduct(vqsubq_u16(high, middle), vdupq_n_u16(kFastHalfBias * 256));
        const uint16x8_t sign = vbslq_u16(vceqq_u16(high, before), vdupq_n_u16(1), vdupq_n_u16(0xFFFF));
        return vreinterpretq_s16_u16(vandq_u16(vcgtq_u16(limit, low), sign));
    }

    static MVU_FORCE_INLINE void AddResult(FastTileResult &result, const FastTileCosts &tc, int i, int vx, int vy, const uint16_t *pSAD,
        const uint16_t *pLeft, const uint16_t *pRight, const uint16_t *pUp, const uint16_t *pDown) noexcept {
        for (int offset = 0; offset < kFastLanes; offset += 8) {
            const uint16x8_t mask = vceqq_u16(vld1q_u16(tc.best + offset), vdupq_n_u16(static_cast<uint16_t>(i)));
            const uint16x8_t sad = vld1q_u16(pSAD + offset);
            int16x8_t x = vdupq_n_s16(static_cast<int16_t>(vx));
            int16x8_t y = vdupq_n_s16(static_cast<int16_t>(vy));
            if (pLeft)
                x = vaddq_s16(x, HalfPel(vld1q_u16(pLeft + offset), sad, vld1q_u16(pRight + offset)));
            if (pUp)
                y = vaddq_s16(y, HalfPel(vld1q_u16(pUp + offset), sad, vld1q_u16(pDown + offset)));
            vst1q_s16(result.x + offset, vbslq_s16(mask, x, vld1q_s16(result.x + offset)));
            vst1q_s16(result.y + offset, vbslq_s16(mask, y, vld1q_s16(result.y + offset)));
            vst1q_u16(result.sad + offset, vbslq_u16(mask, sad, vld1q_u16(result.sad + offset)));
        }
    }

    static MVU_FORCE_INLINE void RowsToLanes(int16_t *pLanes, const int16_t *pRows, ptrdiff_t stride) noexcept {
        auto row = [&](int i) { return vreinterpretq_u16_s16(vld1q_s16(pRows + i * stride)); };
        StoreLanes(reinterpret_cast<uint16_t *>(pLanes), row(0), row(1), row(2), row(3));
    }

    static MVU_FORCE_INLINE void LanesToRows(int16_t *pRows, ptrdiff_t stride, const int16_t *pLanes) noexcept {
        auto lanes = [&](int offset) { return vreinterpretq_s32_s16(vld1q_s16(pLanes + offset)); };
        const int16x8_t even01 = vreinterpretq_s16_s32(vuzp1q_s32(lanes(0), lanes(8)));
        const int16x8_t even23 = vreinterpretq_s16_s32(vuzp2q_s32(lanes(0), lanes(8)));
        const int16x8_t odd01 = vreinterpretq_s16_s32(vuzp1q_s32(lanes(16), lanes(24)));
        const int16x8_t odd23 = vreinterpretq_s16_s32(vuzp2q_s32(lanes(16), lanes(24)));
        vst1q_s16(pRows, vtrn1q_s16(even01, odd01));
        vst1q_s16(pRows + stride, vtrn2q_s16(even01, odd01));
        vst1q_s16(pRows + 2 * stride, vtrn1q_s16(even23, odd23));
        vst1q_s16(pRows + 3 * stride, vtrn2q_s16(even23, odd23));
    }

    static MVU_FORCE_INLINE uint8x16_t LoadRow(const uint8_t *p, int) noexcept {
        return vld1q_u8(p);
    }

    static MVU_FORCE_INLINE uint8x16_t LoadRow(const uint16_t *p, int shift) noexcept {
        const int16x8_t bits = vdupq_n_s16(static_cast<int16_t>(-shift));
        return vuzp1q_u8(vreinterpretq_u8_u16(vshlq_u16(vld1q_u16(p), bits)), vreinterpretq_u8_u16(vshlq_u16(vld1q_u16(p + 8), bits)));
    }

    template<typename PixelType>
    static MVU_FORCE_INLINE int PixelSAD(const PixelType *pSrc, ptrdiff_t nSrcPitch, const PixelType *pRef, ptrdiff_t nRefPitch, int right, ptrdiff_t down, int distance, int pairs, int shift) noexcept {
        uint32x4_t sum = vdupq_n_u32(0);
        for (int i = 0; i < 2 * pairs; i++) {
            const int row = i / 2 * 4 + i % 2 * distance;
            const PixelType *r = pRef + row * nRefPitch;
            const uint8x16_t above = vrhaddq_u8(LoadRow(r, shift), LoadRow(r + right, shift));
            const uint8x16_t below = vrhaddq_u8(LoadRow(r + down, shift), LoadRow(r + down + right, shift));
            const uint8x16_t difference = vabdq_u8(LoadRow(pSrc + row * nSrcPitch, shift), vrhaddq_u8(above, below));
#if defined(__ARM_FEATURE_DOTPROD)
            sum = vdotq_u32(sum, difference, vdupq_n_u8(1));
#else
            sum = vpadalq_u16(sum, vpaddlq_u8(difference));
#endif
        }
        return static_cast<int>(vaddvq_u32(sum));
    }
};
