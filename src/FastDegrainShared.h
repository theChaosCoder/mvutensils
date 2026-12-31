#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "Common.h"
#include "FastDegrain.h"

// Degrain for super clips made with fast=1. With an overlap of half a block the four blocks above a cell of 8x8 pixels all
// predict it. Instead of one weighted mean for every block and overlap windows, a cell becomes the plain mean of what its
// blocks say. Where neighbouring blocks have the same vector they say the same, so their weights are added and the pixels
// are only read once, which is the usual case.
//
// Two cells side by side are a unit. It has a list of entries, each of them 16 pixels wide somewhere in a reference, with
// one weight for the left and one for the right cell. The weights of a cell add up to 128 with that of the frame itself.
//
// There are no sub-pixel planes. Half pixels are made on the way, out of rounded means of two pixels: in one direction the
// filter -1 5 5 -1, which is 5/4 of the mean of the inner two minus 1/4 of that of the outer two, in both directions the mean
// of all four, and in chroma means of two.
//
// Kernel exists for every instruction set, all of them give the same results.

constexpr int kFastUnits = 8; // that are listed at once
constexpr int kFastSlots = 6; // entries of a reference: 0 and 1 for the blocks over both cells, the one above and the one below, 2 and 3 for those over the left cell only, 4 and 5 for the right one
constexpr int kFastCenterSlot = kFastSlots * kFastMaxRefs; // the frame itself: two halves of its weight, all of it, and nothing
constexpr int kFastTotalSlots = kFastCenterSlot + 4;
// What is added to the weights of a pair, 256ths of a unit, before they are cut. A half goes down
constexpr uint32_t kFastWeightRounding = 0x00700070;
constexpr int kFastRowBorder = 32; // blocks around a prepared row, for reads past its ends
// Rows of cells that are made for eight units before the next eight
constexpr int kFastTallStrip = 8;

// The entries of eight units. Pairs of 16 bit numbers have that of the left cell in the lower half
struct FastDegrainEntries {
    alignas(64) uint32_t weights[kFastTotalSlots][kFastUnits]; // pairs
    uint32_t halfWeights[kFastCenterSlot][kFastUnits]; // for the two means of an entry between pixels, 8 bits each
    uint32_t vectors[kFastTotalSlots][kFastUnits]; // x and y in half pixels
    int32_t lumaOffset[kFastTotalSlots][kFastUnits]; // from the cell to the entry's pixels, in bytes
    int32_t chromaOffset[kFastTotalSlots][kFastUnits];
    uint32_t used[2][kFastUnits]; // one bit for every slot with a weight, 24 in each word
    uint32_t halfX[2][kFastUnits]; // those between two columns of luma
    uint32_t halfY[2][kFastUnits]; // and between two rows
    uint32_t lumaRounding[kFastUnits]; // pairs, what the rounded means are too high by, in 128ths
    uint32_t chromaRounding[kFastUnits];
    uint32_t onlyCenter[kFastUnits]; // not 0 if a cell has no other entry
};

// What the kernels for the pixels of a unit need besides its entries
struct FastDegrainPlanes {
    // Where the row of cells begins in the frame that a slot belongs to
    const uint8_t *pLuma[kFastTotalSlots];
    const uint8_t *pChroma[kFastTotalSlots];
    ptrdiff_t nLumaPitch;
    ptrdiff_t nChromaPitch;
    // The two pixels that make a half pixel of chroma, in bytes, by the parity of the reference and the half pixel bits. In
    // the middle of four two will do, and references take turns
    ptrdiff_t chromaSteps[2][4][2];
    int pixelMax;
};

static MVU_FORCE_INLINE int LeftWeight(uint32_t pair) noexcept {
    return static_cast<int16_t>(pair & 0xFFFF);
}

static MVU_FORCE_INLINE int RightWeight(uint32_t pair) noexcept {
    return static_cast<int16_t>(pair >> 16);
}

static MVU_FORCE_INLINE uint64_t SlotBits(const uint32_t bits[2][kFastUnits], int unit) noexcept {
    return bits[0][unit] | static_cast<uint64_t>(bits[1][unit]) << 24;
}

template<typename PixelType>
static MVU_FORCE_INLINE const PixelType *LumaPixels(const FastDegrainEntries &e, const FastDegrainPlanes &p, int slot, int unit, ptrdiff_t x) noexcept {
    return reinterpret_cast<const PixelType *>(p.pLuma[slot] + x + e.lumaOffset[slot][unit]);
}

// The pixels whose means are the entry's
template<typename PixelType>
static MVU_FORCE_INLINE void ChromaPixels(const PixelType *pixels[2], const FastDegrainEntries &e, const FastDegrainPlanes &p, int slot, int unit, ptrdiff_t x) noexcept {
    const uint32_t v = e.vectors[slot][unit];
    const ptrdiff_t *steps = p.chromaSteps[slot / kFastSlots & 1][((v >> 1) & 1) | ((v >> 16) & 2)];
    const uint8_t *pPixels = p.pChroma[slot] + x + e.chromaOffset[slot][unit];
    pixels[0] = reinterpret_cast<const PixelType *>(pPixels + steps[0]);
    pixels[1] = reinterpret_cast<const PixelType *>(pPixels + steps[1]);
}

// Rows of vectors and weights of all references, taken from the vector planes for the entries
struct FastDegrainRow {
    int16_t *p; // the first block of the first reference's x, followed by its y and weights and then the next reference
    ptrdiff_t stride;

    MVU_FORCE_INLINE int16_t *X(int ref) const noexcept { return p + 3 * ref * stride; }
    MVU_FORCE_INLINE int16_t *Y(int ref) const noexcept { return p + (3 * ref + 1) * stride; }
    MVU_FORCE_INLINE uint16_t *Weights(int ref) const noexcept { return reinterpret_cast<uint16_t *>(p + (3 * ref + 2) * stride); }
};

template<typename Kernel, typename PixelType>
class FastDegrainer {
    FastDegrainEntries entries;
    FastDegrainPlanes planes;
    // For units that reach past the edges of the picture
    alignas(64) uint8_t spareLuma[8 * 16 * sizeof(PixelType)];
    uint8_t spareChroma[2][4 * 8 * sizeof(PixelType)];

    static ptrdiff_t RowStride(int nBlkX) noexcept {
        return RoundUpToAlignment((nBlkX + 2 * kFastRowBorder) * static_cast<int>(sizeof(int16_t))) / sizeof(int16_t);
    }

    static size_t RowSize(int nBlkX) noexcept {
        return 3 * kFastMaxRefs * RowStride(nBlkX);
    }

    // Returns false if a vector leads further out of the picture than the planes go on. No search finds one
    static bool PrepareRow(const FastDegrainJob &job, const FastDegrainRow &row, int by) noexcept {
        const int minY = -2 * (8 * by + job.nReach);
        const int maxY = 2 * (8 * (job.nBlkY - 1 - by) + job.nReach) - 1;
        if (!Kernel::PrepareRow(job, row, by, minY, maxY))
            return false;

        // The first and the last cells only have blocks on one side, which count twice
        for (int i = 0; i < 3 * job.nRefs; i++) {
            int16_t *p = row.p + i * row.stride;
            p[-1] = p[0];
            std::fill_n(p + job.nBlkX, 2 * kFastUnits, p[job.nBlkX - 1]);
        }
        return true;
    }

    // The n units from unit k on in a row of cells
    void DegrainUnits(const FastDegrainJob &job, int cellRow, int k, int n) noexcept {
        constexpr int pixelSize = sizeof(PixelType);

        for (int slot = 0; slot < kFastTotalSlots; slot++) {
            const int r = slot / kFastSlots;
            if (r >= job.nRefs && slot < kFastCenterSlot)
                continue;
            const FastSuperPlanes &src = slot < kFastCenterSlot ? *job.refs[r].planes : *job.center;
            planes.pLuma[slot] = src.pLuma + 8 * cellRow * src.nLumaPitch;
            planes.pChroma[slot] = src.pChroma ? src.pChroma + 4 * cellRow * src.nChromaPitch : nullptr;
        }

        const int height = std::min(job.nHeight - 8 * cellRow, 8);
        for (int unit = 0; unit < n; unit++) {
            const int x = 16 * (k + unit);
            if (x >= job.nWidth)
                break;
            const int width = std::min(job.nWidth - x, 16);
            const bool whole = width == 16 && height == 8;

            if (job.pDst[0]) {
                uint8_t *pDst = job.pDst[0] + 8 * cellRow * job.nDstPitch[0] + x * pixelSize;
                if (whole) {
                    Kernel::template Luma<PixelType>(pDst, job.nDstPitch[0], entries, planes, unit, x * pixelSize);
                } else {
                    Kernel::template Luma<PixelType>(spareLuma, 16 * pixelSize, entries, planes, unit, x * pixelSize);
                    for (int y = 0; y < height; y++)
                        memcpy(pDst + y * job.nDstPitch[0], spareLuma + y * 16 * pixelSize, width * pixelSize);
                }
            }

            if (!job.pDst[1] && !job.pDst[2])
                continue;

            uint8_t *pDst[2];
            for (int i = 0; i < 2; i++)
                pDst[i] = job.pDst[1 + i] ? job.pDst[1 + i] + 4 * cellRow * job.nDstPitch[1 + i] + x / 2 * pixelSize : nullptr;
            if (whole && pDst[0] && pDst[1] && job.nDstPitch[1] == job.nDstPitch[2]) {
                Kernel::template Chroma<PixelType>(pDst[0], pDst[1], job.nDstPitch[1], entries, planes, unit, x * pixelSize);
            } else {
                Kernel::template Chroma<PixelType>(spareChroma[0], spareChroma[1], 8 * pixelSize, entries, planes, unit, x * pixelSize);
                for (int i = 0; i < 2; i++) {
                    for (int y = 0; pDst[i] && y < (height + 1) / 2; y++)
                        memcpy(pDst[i] + y * job.nDstPitch[1 + i], spareChroma[i] + y * 8 * pixelSize, (width + 1) / 2 * pixelSize);
                }
            }
        }
    }

public:
    static size_t WorkspaceSize(int nBlkX) noexcept {
        return sizeof(FastDegrainer) + (kFastTallStrip + 1) * RowSize(nBlkX) * sizeof(int16_t);
    }

    static bool Degrain(const FastDegrainJob &job, uint8_t *workspace) noexcept {
        FastDegrainer &d = *reinterpret_cast<FastDegrainer *>(workspace);
        FastDegrainEntries &e = d.entries;
        const FastSuperPlanes &center = *job.center;

        d.planes.nLumaPitch = center.nLumaPitch;
        d.planes.nChromaPitch = center.nChromaPitch;
        d.planes.pixelMax = (1 << center.bitsPerSample) - 1;
        const ptrdiff_t nextX = 2 * sizeof(PixelType);
        const ptrdiff_t nextY = center.nChromaPitch;
        const ptrdiff_t steps[2][4][2] = {
            { { 0, 0 }, { 0, nextX }, { 0, nextY }, { 0, nextX + nextY } },
            { { 0, 0 }, { 0, nextX }, { 0, nextY }, { nextX, nextY } },
        };
        memcpy(d.planes.chromaSteps, steps, sizeof(steps));

        for (int slot = kFastCenterSlot; slot < kFastTotalSlots; slot++) {
            memset(e.vectors[slot], 0, sizeof(e.vectors[slot]));
            memset(e.lumaOffset[slot], 0, sizeof(e.lumaOffset[slot]));
            memset(e.chromaOffset[slot], 0, sizeof(e.chromaOffset[slot]));
        }

        const ptrdiff_t rowStride = RowStride(job.nBlkX);
        int16_t *rows = reinterpret_cast<int16_t *>(workspace + sizeof(FastDegrainer));
        auto row = [&](int by) {
            return FastDegrainRow{ rows + by % (kFastTallStrip + 1) * RowSize(job.nBlkX) + kFastRowBorder, rowStride };
        };

        // There is one more row and column of cells than of blocks
        const int nUnits = job.nBlkX / 2 + 1;
        for (int first = 0; first <= job.nBlkY && 8 * first < job.nHeight; first += kFastTallStrip) {
            const int end = std::min(first + kFastTallStrip, job.nBlkY + 1);
            for (int by = first; by < std::min(end, job.nBlkY); by++) {
                if (!PrepareRow(job, row(by), by))
                    return false;
            }

            for (int k = 0; k < nUnits; k += kFastUnits) {
                for (int cellRow = first; cellRow < end && 8 * cellRow < job.nHeight; cellRow++) {
                    const FastDegrainRow above = row(std::max(cellRow - 1, 0));
                    const FastDegrainRow below = row(std::min(cellRow, job.nBlkY - 1));
                    alignas(32) uint32_t rounding[kFastUnits];
                    std::fill_n(rounding, kFastUnits, kFastWeightRounding);
                    if (!Kernel::ListEntries(e, job, above, below, 2 * k, sizeof(PixelType), rounding))
                        Kernel::ListEntries(e, job, above, below, 2 * k, sizeof(PixelType), rounding);
                    d.DegrainUnits(job, cellRow, k, std::min(nUnits - k, kFastUnits));
                }
            }
        }
        return true;
    }
};
