#include <algorithm>
#include <cstring>

#include "Common.h"
#include "CPU.h"
#include "FastDegrain.h"
#include "FastDegrainShared.h"


// Sums for rows of 16 samples, 8 for each cell. With 8 bits they are kept above 0 and never reach 65536
template<typename PixelType, int rows>
struct FastDegrainSums_C {
    using SumType = std::conditional_t<sizeof(PixelType) == 1, uint16_t, int>;
    static constexpr int bias = sizeof(PixelType) == 1 ? 16384 : 0;

    SumType sums[rows][16];

    MVU_FORCE_INLINE FastDegrainSums_C(uint32_t rounding) noexcept {
        for (int y = 0; y < rows; y++) {
            for (int x = 0; x < 16; x++)
                sums[y][x] = static_cast<SumType>(bias + 64 - (x < 8 ? LeftWeight(rounding) : RightWeight(rounding)));
        }
    }

    template<typename PixelFunction>
    MVU_FORCE_INLINE void Add(int left, int right, const PixelFunction &pixel) noexcept {
        for (int y = 0; y < rows; y++) {
            for (int x = 0; x < 8; x++)
                sums[y][x] = static_cast<SumType>(sums[y][x] + pixel(y, x) * left);
            for (int x = 8; x < 16; x++)
                sums[y][x] = static_cast<SumType>(sums[y][x] + pixel(y, x) * right);
        }
    }

    MVU_FORCE_INLINE PixelType Pixel(int y, int x, int pixelMax) const noexcept {
        return static_cast<PixelType>(std::clamp((sums[y][x] - bias) >> 7, 0, pixelMax));
    }
};

struct FastDegrainKernel_C {
    // Copies the vectors of a row of blocks and turns the SADs into weights, 256ths times 32 so that the sum of four blocks
    // has 128 in its upper half. Returns false if a vector is beyond these limits or those for x
    static bool PrepareRow(const FastDegrainJob &job, const FastDegrainRow &row, int by, int minY, int maxY) noexcept {
        constexpr int blocks = 16;
        bool sound = true;

        for (int first = 0; first < job.nBlkX; first += blocks) {
            const int n = std::min(job.nBlkX - first, blocks);
            float weights[kFastMaxRefs][blocks];
            float sums[blocks];
            std::fill_n(sums, blocks, job.centerUserWeight * 1.00001f); // more than all rounding below

            for (int r = 0; r < job.nRefs; r++) {
                const FastVectorPlanes &vectors = *job.refs[r].vectors;
                const ptrdiff_t offset = by * vectors.stride + first;
                const float thSAD2 = job.refs[r].thSAD * job.refs[r].thSAD;
                for (int i = 0; i < n; i++) {
                    const int bx = first + i;
                    const int minX = -2 * (8 * bx + job.nReach);
                    const int maxX = 2 * (8 * (job.nBlkX - 1 - bx) + job.nReach) - 1;
                    const int x = vectors.x[offset + i];
                    const int y = vectors.y[offset + i];
                    sound = sound && x >= minX && x <= maxX && y >= minY && y <= maxY;
                    row.X(r)[bx] = static_cast<int16_t>(x);
                    row.Y(r)[bx] = static_cast<int16_t>(y);

                    const float sad = static_cast<float>(vectors.sad[offset + i]);
                    const float sad2 = sad * sad;
                    weights[r][i] = (sad2 < thSAD2 ? (thSAD2 - sad2) / (thSAD2 + sad2) : 0.0f) * job.refs[r].userWeight;
                    sums[i] += weights[r][i];
                }
            }
            for (int i = 0; i < n; i++)
                sums[i] = sums[i] > 0.0f ? 256.0f / sums[i] : 0.0f;
            for (int r = 0; r < job.nRefs; r++)
                for (int i = 0; i < n; i++)
                    row.Weights(r)[first + i] = static_cast<uint16_t>(static_cast<int>(weights[r][i] * sums[i]) * 32);
        }
        return sound;
    }

    using Units = uint32_t[kFastUnits];

    // Gives the weights of an entry to another one where both have the same vector
    static MVU_FORCE_INLINE void Merge(Units &toWeights, const Units &toVectors, Units &weights, const Units &vectors) noexcept {
        for (int unit = 0; unit < kFastUnits; unit++) {
            const uint32_t moved = toVectors[unit] == vectors[unit] ? weights[unit] : 0;
            toWeights[unit] += moved;
            weights[unit] -= moved;
        }
    }

    // Lists the entries of the units whose first cells lie below the blocks from column bx on, between two rows of blocks.
    // Rounding may bring the weights of a cell to more than 128 if the frame itself has a small one. Then this returns false
    // and has cleared rounding for such cells, so that they all go down the next time
    static bool ListEntries(FastDegrainEntries &e, const FastDegrainJob &job, const FastDegrainRow &above, const FastDegrainRow &below, int bx, int pixelSize, Units &rounding) noexcept {
        Units sums = {};
        Units lumaRounding = {};
        Units chromaRounding = {};
        memset(e.used, 0, sizeof(e.used));
        memset(e.halfX, 0, sizeof(e.halfX));
        memset(e.halfY, 0, sizeof(e.halfY));
        const int lumaPitch = static_cast<int>(job.center->nLumaPitch);
        const int chromaPitch = static_cast<int>(job.center->nChromaPitch);

        for (int r = 0; r < job.nRefs; r++) {
            Units vectors[kFastSlots];
            Units weights[kFastSlots];
            for (int i = 0; i < kFastSlots; i++) {
                const FastDegrainRow &row = i % 2 == 0 ? above : below;
                const int column = bx + (i < 2 ? 0 : i < 4 ? -1 : 1);
                const int16_t *x = row.X(r) + column;
                const int16_t *y = row.Y(r) + column;
                const uint16_t *w = row.Weights(r) + column;
                const uint32_t cells = i < 2 ? 0x00010001 : i < 4 ? 1 : 0x00010000;
                for (int unit = 0; unit < kFastUnits; unit++) {
                    vectors[i][unit] = static_cast<uint16_t>(x[2 * unit]) | static_cast<uint32_t>(static_cast<uint16_t>(y[2 * unit])) << 16;
                    weights[i][unit] = w[2 * unit] * cells;
                }
            }

            for (int i = 2; i < kFastSlots; i++) {
                Merge(weights[0], vectors[0], weights[i], vectors[i]);
                Merge(weights[1], vectors[1], weights[i], vectors[i]);
            }
            for (int i = 0; i < kFastSlots; i += 2)
                Merge(weights[i], vectors[i], weights[i + 1], vectors[i + 1]);

            for (int i = 0; i < kFastSlots; i++) {
                const int slot = r * kFastSlots + i;
                const int word = slot / 24;
                const uint32_t bit = 1u << (slot % 24);
                for (int unit = 0; unit < kFastUnits; unit++) {
                    const uint32_t v = vectors[i][unit];
                    const uint32_t w = ((weights[i][unit] + rounding[unit]) >> 8) & 0x00FF00FF;
                    const uint32_t isUsed = w ? bit : 0;
                    sums[unit] += w;
                    lumaRounding[unit] += (v & 0x00010001) ? w : 0;
                    chromaRounding[unit] += (v & 0x00020002) ? w : 0;
                    e.used[word][unit] |= isUsed;
                    e.halfX[word][unit] |= (v & 1) ? isUsed : 0;
                    e.halfY[word][unit] |= (v & 0x00010000) ? isUsed : 0;
                    e.weights[slot][unit] = w;
                    e.vectors[slot][unit] = v;
                    const int x = static_cast<int16_t>(v & 0xFFFF) >> 1;
                    const int y = static_cast<int32_t>(v) >> 17;
                    e.lumaOffset[slot][unit] = x * pixelSize + y * lumaPitch;
                    e.chromaOffset[slot][unit] = (x & ~1) * pixelSize + (y >> 1) * chromaPitch;
                }
            }
        }

        uint32_t anyAbove = 0;
        for (int unit = 0; unit < kFastUnits; unit++) {
            const uint32_t above128 = ((sums[unit] + 0x007F007F) >> 8) & 0x00010001; // a 1 for each of these cells
            rounding[unit] -= above128 * (kFastWeightRounding & 0xFFFF);
            anyAbove |= above128;
            e.weights[kFastCenterSlot + 2][unit] = 0x00800080 - sums[unit];
            e.lumaRounding[unit] = (lumaRounding[unit] >> 2) & 0x00FF00FF;
            e.chromaRounding[unit] = (chromaRounding[unit] >> 2) & 0x00FF00FF;
        }
        return !anyAbove;
    }

    static MVU_FORCE_INLINE int RoundedMean(int a, int b) noexcept {
        return (a + b + 1) >> 1;
    }

    // The 16x8 pixels of a unit that begins x bytes from the left
    template<typename PixelType>
    static MVU_FORCE_INLINE void Luma(uint8_t *pDst8, ptrdiff_t nDstPitch, const FastDegrainEntries &e, const FastDegrainPlanes &p, int unit, ptrdiff_t x) noexcept {
        FastDegrainSums_C<PixelType, 8> sums(e.lumaRounding[unit]);
        const ptrdiff_t pitch = p.nLumaPitch / static_cast<ptrdiff_t>(sizeof(PixelType));

        auto addMean = [&](const PixelType *a, const PixelType *b, int left, int right) {
            sums.Add(left, right, [&](int y, int i) { return RoundedMean(a[y * pitch + i], b[y * pitch + i]); });
        };

        const uint64_t halfX = SlotBits(e.halfX, unit);
        const uint64_t halfY = SlotBits(e.halfY, unit);
        for (uint64_t slots = SlotBits(e.used, unit) | 4ull << kFastCenterSlot; slots; slots &= slots - 1) {
            const int slot = std::countr_zero(slots);
            const int left = LeftWeight(e.weights[slot][unit]);
            const int right = RightWeight(e.weights[slot][unit]);
            const PixelType *pRef = LumaPixels<PixelType>(e, p, slot, unit, x);
            const bool acrossX = (halfX >> slot) & 1;
            const bool acrossY = (halfY >> slot) & 1;
            if (acrossX && acrossY) {
                addMean(pRef, pRef + 1, left / 2, right / 2);
                addMean(pRef + pitch, pRef + pitch + 1, left - left / 2, right - right / 2);
            } else if (acrossX || acrossY) {
                const ptrdiff_t step = acrossX ? 1 : pitch;
                const int outerLeft = (left + 2) >> 2;
                const int outerRight = (right + 2) >> 2;
                addMean(pRef, pRef + step, left + outerLeft, right + outerRight);
                addMean(pRef - step, pRef + 2 * step, -outerLeft, -outerRight);
            } else {
                sums.Add(left, right, [&](int y, int i) { return pRef[y * pitch + i]; });
            }
        }

        for (int y = 0; y < 8; y++) {
            PixelType *pDst = reinterpret_cast<PixelType *>(pDst8 + y * nDstPitch);
            for (int i = 0; i < 16; i++)
                pDst[i] = sums.Pixel(y, i, p.pixelMax);
        }
    }

    // The same for 8x4 pixels of U and of V
    template<typename PixelType>
    static MVU_FORCE_INLINE void Chroma(uint8_t *pDstU8, uint8_t *pDstV8, ptrdiff_t nDstPitch, const FastDegrainEntries &e, const FastDegrainPlanes &p, int unit, ptrdiff_t x) noexcept {
        FastDegrainSums_C<PixelType, 4> sums(e.chromaRounding[unit]);
        const ptrdiff_t pitch = p.nChromaPitch / static_cast<ptrdiff_t>(sizeof(PixelType));

        for (uint64_t slots = SlotBits(e.used, unit) | 4ull << kFastCenterSlot; slots; slots &= slots - 1) {
            const int slot = std::countr_zero(slots);
            const PixelType *pixels[2];
            ChromaPixels(pixels, e, p, slot, unit, x);
            sums.Add(LeftWeight(e.weights[slot][unit]), RightWeight(e.weights[slot][unit]),
                [&](int y, int i) { return RoundedMean(pixels[0][y * pitch + i], pixels[1][y * pitch + i]); });
        }

        for (int y = 0; y < 4; y++) {
            PixelType *pDstU = reinterpret_cast<PixelType *>(pDstU8 + y * nDstPitch);
            PixelType *pDstV = reinterpret_cast<PixelType *>(pDstV8 + y * nDstPitch);
            for (int i = 0; i < 8; i++) {
                pDstU[i] = sums.Pixel(y, 2 * i, p.pixelMax);
                pDstV[i] = sums.Pixel(y, 2 * i + 1, p.pixelMax);
            }
        }
    }
};

#if defined(MVTOOLS_ARM)
#include "FastDegrain_NEON.h"
using FastDegrainKernel = FastDegrainKernel_NEON;
#else
using FastDegrainKernel = FastDegrainKernel_C;
#endif

static size_t FastDegrainWorkspaceSize(int nBlkX) noexcept {
    return std::max(FastDegrainer<FastDegrainKernel, uint8_t>::WorkspaceSize(nBlkX), FastDegrainer<FastDegrainKernel, uint16_t>::WorkspaceSize(nBlkX));
}

bool FastDegrain(const FastDegrainJob &job) {
    const int bytesPerSample = job.center->bytesPerSample;
    FastDegrainFunction degrain = bytesPerSample == 1 ? FastDegrainer<FastDegrainKernel, uint8_t>::Degrain : FastDegrainer<FastDegrainKernel, uint16_t>::Degrain;

#if defined(MVTOOLS_X86)
    if (g_cpuinfo & MVU_CPU_AVX2)
        selectFastDegrainFunctionAVX2(degrain, bytesPerSample);
#endif

    auto workspace = mvu_make_aligned<uint8_t>(FastDegrainWorkspaceSize(job.nBlkX));
    return degrain(job, workspace.get());
}
