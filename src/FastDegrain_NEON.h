#pragma once

#include <arm_neon.h>

// Included by FastDegrain.cpp on AArch64, where NEON doesn't have to be detected. Compilers do well with the lists of
// FastDegrainKernel_C, here is what is done with the pixels.
struct FastDegrainKernel_NEON : FastDegrainKernel_C {
    // For the left and for the right cell
    struct Weights {
        int left, right;
    };

    static MVU_FORCE_INLINE uint8x16_t Load(const uint8_t *p) noexcept {
        return vld1q_u8(p);
    }

    static MVU_FORCE_INLINE uint16x8x2_t Load(const uint16_t *p) noexcept {
        return { { vld1q_u16(p), vld1q_u16(p + 8) } };
    }

    static MVU_FORCE_INLINE uint8x16_t Mean(uint8x16_t a, uint8x16_t b) noexcept {
        return vrhaddq_u8(a, b);
    }

    static MVU_FORCE_INLINE uint16x8x2_t Mean(uint16x8x2_t a, uint16x8x2_t b) noexcept {
        return { { vrhaddq_u16(a.val[0], b.val[0]), vrhaddq_u16(a.val[1], b.val[1]) } };
    }

    // A row of 16 sums for samples of 8 bits
    struct Sums8 {
        static constexpr int rows = 8; // that fit into the registers
        static constexpr int bias = 16384; // keeps the sums above 0, they never reach 65536
        uint16x8_t left, right;

        MVU_FORCE_INLINE void Start(uint32_t rounding) noexcept {
            left = vdupq_n_u16(static_cast<uint16_t>(bias + 64 - LeftWeight(rounding)));
            right = vdupq_n_u16(static_cast<uint16_t>(bias + 64 - RightWeight(rounding)));
        }

        MVU_FORCE_INLINE void Add(uint8x16_t pixels, Weights w) noexcept {
            left = vmlal_u8(left, vget_low_u8(pixels), vdup_n_u8(static_cast<uint8_t>(w.left)));
            right = vmlal_high_u8(right, pixels, vdupq_n_u8(static_cast<uint8_t>(w.right)));
        }

        MVU_FORCE_INLINE void Subtract(uint8x16_t pixels, Weights w) noexcept {
            left = vmlsl_u8(left, vget_low_u8(pixels), vdup_n_u8(static_cast<uint8_t>(w.left)));
            right = vmlsl_high_u8(right, pixels, vdupq_n_u8(static_cast<uint8_t>(w.right)));
        }

        MVU_FORCE_INLINE uint8x16_t Pixels(int) const noexcept {
            const uint16x8_t offset = vdupq_n_u16(bias);
            return vqshrn_high_n_u16(vqshrn_n_u16(vqsubq_u16(left, offset), 7), vqsubq_u16(right, offset), 7);
        }
    };

    // And for 9 to 16 bits. The sums have a sign in the end, before that it makes no difference
    struct Sums16 {
        static constexpr int rows = 4;
        uint32x4_t left[2], right[2];

        MVU_FORCE_INLINE void Start(uint32_t rounding) noexcept {
            left[0] = left[1] = vdupq_n_u32(64 - LeftWeight(rounding));
            right[0] = right[1] = vdupq_n_u32(64 - RightWeight(rounding));
        }

        MVU_FORCE_INLINE void Add(uint16x8x2_t pixels, Weights w) noexcept {
            const uint16_t l = static_cast<uint16_t>(w.left);
            const uint16_t r = static_cast<uint16_t>(w.right);
            left[0] = vmlal_n_u16(left[0], vget_low_u16(pixels.val[0]), l);
            left[1] = vmlal_high_n_u16(left[1], pixels.val[0], l);
            right[0] = vmlal_n_u16(right[0], vget_low_u16(pixels.val[1]), r);
            right[1] = vmlal_high_n_u16(right[1], pixels.val[1], r);
        }

        MVU_FORCE_INLINE void Subtract(uint16x8x2_t pixels, Weights w) noexcept {
            const uint16_t l = static_cast<uint16_t>(w.left);
            const uint16_t r = static_cast<uint16_t>(w.right);
            left[0] = vmlsl_n_u16(left[0], vget_low_u16(pixels.val[0]), l);
            left[1] = vmlsl_high_n_u16(left[1], pixels.val[0], l);
            right[0] = vmlsl_n_u16(right[0], vget_low_u16(pixels.val[1]), r);
            right[1] = vmlsl_high_n_u16(right[1], pixels.val[1], r);
        }

        MVU_FORCE_INLINE uint16x8x2_t Pixels(int pixelMax) const noexcept {
            const uint16x8_t top = vdupq_n_u16(static_cast<uint16_t>(pixelMax));
            auto eight = [&](const uint32x4_t *sums) {
                return vminq_u16(vqshrun_high_n_s32(vqshrun_n_s32(vreinterpretq_s32_u32(sums[0]), 7), vreinterpretq_s32_u32(sums[1]), 7), top);
            };
            return { { eight(left), eight(right) } };
        }
    };

    template<typename PixelType>
    using Sums = std::conditional_t<sizeof(PixelType) == 1, Sums8, Sums16>;

    static MVU_FORCE_INLINE Weights EntryWeights(const FastDegrainEntries &e, int slot, int unit) noexcept {
        return { LeftWeight(e.weights[slot][unit]), RightWeight(e.weights[slot][unit]) };
    }

    template<typename PixelType>
    static MVU_FORCE_INLINE void Luma(uint8_t *pDst, ptrdiff_t nDstPitch, const FastDegrainEntries &e, const FastDegrainPlanes &p, int unit, ptrdiff_t x) noexcept {
        constexpr int rows = Sums<PixelType>::rows;
        const ptrdiff_t pitch = p.nLumaPitch / static_cast<ptrdiff_t>(sizeof(PixelType));
        const uint64_t used = SlotBits(e.used, unit);
        const uint64_t halfX = SlotBits(e.halfX, unit);
        const uint64_t halfY = SlotBits(e.halfY, unit);

        for (int first = 0; first < 8; first += rows) {
            Sums<PixelType> sums[rows];
            for (int y = 0; y < rows; y++)
                sums[y].Start(e.lumaRounding[unit]);

            for (uint64_t slots = halfX & ~halfY; slots; slots &= slots - 1) {
                const int slot = std::countr_zero(slots);
                const PixelType *pRef = LumaPixels<PixelType>(e, p, slot, unit, x) + first * pitch;
                const Weights w = EntryWeights(e, slot, unit);
                const Weights outer = { (w.left + 2) >> 2, (w.right + 2) >> 2 };
                const Weights inner = { w.left + outer.left, w.right + outer.right };
                for (int y = 0; y < rows; y++) {
                    const PixelType *row = pRef + y * pitch;
                    sums[y].Add(Mean(Load(row), Load(row + 1)), inner);
                    sums[y].Subtract(Mean(Load(row - 1), Load(row + 2)), outer);
                }
            }

            for (uint64_t slots = halfY & ~halfX; slots; slots &= slots - 1) {
                const int slot = std::countr_zero(slots);
                const PixelType *pRef = LumaPixels<PixelType>(e, p, slot, unit, x) + (first - 1) * pitch;
                const Weights w = EntryWeights(e, slot, unit);
                const Weights outer = { (w.left + 2) >> 2, (w.right + 2) >> 2 };
                const Weights inner = { w.left + outer.left, w.right + outer.right };
                auto r0 = Load(pRef);
                auto r1 = Load(pRef + pitch);
                auto r2 = Load(pRef + 2 * pitch);
                for (int y = 0; y < rows; y++) {
                    const auto r3 = Load(pRef + (y + 3) * pitch);
                    sums[y].Add(Mean(r1, r2), inner);
                    sums[y].Subtract(Mean(r0, r3), outer);
                    r0 = r1;
                    r1 = r2;
                    r2 = r3;
                }
            }

            for (uint64_t slots = halfX & halfY; slots; slots &= slots - 1) {
                const int slot = std::countr_zero(slots);
                const PixelType *pRef = LumaPixels<PixelType>(e, p, slot, unit, x) + first * pitch;
                const Weights w = EntryWeights(e, slot, unit);
                const Weights upper = { w.left / 2, w.right / 2 };
                const Weights lower = { w.left - upper.left, w.right - upper.right };
                auto above = Mean(Load(pRef), Load(pRef + 1));
                for (int y = 0; y < rows; y++) {
                    const PixelType *row = pRef + (y + 1) * pitch;
                    const auto below = Mean(Load(row), Load(row + 1));
                    sums[y].Add(above, upper);
                    sums[y].Add(below, lower);
                    above = below;
                }
            }

            for (uint64_t slots = (used & ~(halfX | halfY)) | 4ull << kFastCenterSlot; slots; slots &= slots - 1) {
                const int slot = std::countr_zero(slots);
                const PixelType *pRef = LumaPixels<PixelType>(e, p, slot, unit, x) + first * pitch;
                const Weights w = EntryWeights(e, slot, unit);
                for (int y = 0; y < rows; y++)
                    sums[y].Add(Load(pRef + y * pitch), w);
            }

            for (int y = 0; y < rows; y++)
                Store(reinterpret_cast<PixelType *>(pDst + (first + y) * nDstPitch), sums[y].Pixels(p.pixelMax));
        }
    }

    static MVU_FORCE_INLINE void Store(uint8_t *p, uint8x16_t pixels) noexcept {
        vst1q_u8(p, pixels);
    }

    static MVU_FORCE_INLINE void Store(uint16_t *p, uint16x8x2_t pixels) noexcept {
        vst1q_u16(p, pixels.val[0]);
        vst1q_u16(p + 8, pixels.val[1]);
    }

    static MVU_FORCE_INLINE void StoreChroma(uint8_t *pU, uint8_t *pV, uint8x16_t pixels) noexcept {
        vst1_u8(pU, vget_low_u8(vuzp1q_u8(pixels, pixels)));
        vst1_u8(pV, vget_low_u8(vuzp2q_u8(pixels, pixels)));
    }

    static MVU_FORCE_INLINE void StoreChroma(uint16_t *pU, uint16_t *pV, uint16x8x2_t pixels) noexcept {
        vst1q_u16(pU, vuzp1q_u16(pixels.val[0], pixels.val[1]));
        vst1q_u16(pV, vuzp2q_u16(pixels.val[0], pixels.val[1]));
    }

    template<typename PixelType>
    static MVU_FORCE_INLINE void Chroma(uint8_t *pDstU, uint8_t *pDstV, ptrdiff_t nDstPitch, const FastDegrainEntries &e, const FastDegrainPlanes &p, int unit, ptrdiff_t x) noexcept {
        const ptrdiff_t pitch = p.nChromaPitch / static_cast<ptrdiff_t>(sizeof(PixelType));
        Sums<PixelType> sums[4];
        for (int y = 0; y < 4; y++)
            sums[y].Start(e.chromaRounding[unit]);

        for (uint64_t slots = SlotBits(e.used, unit) | 4ull << kFastCenterSlot; slots; slots &= slots - 1) {
            const int slot = std::countr_zero(slots);
            const PixelType *pixels[2];
            ChromaPixels(pixels, e, p, slot, unit, x);
            const Weights w = EntryWeights(e, slot, unit);
            for (int y = 0; y < 4; y++)
                sums[y].Add(Mean(Load(pixels[0] + y * pitch), Load(pixels[1] + y * pitch)), w);
        }

        for (int y = 0; y < 4; y++)
            StoreChroma(reinterpret_cast<PixelType *>(pDstU + y * nDstPitch), reinterpret_cast<PixelType *>(pDstV + y * nDstPitch), sums[y].Pixels(p.pixelMax));
    }
};
