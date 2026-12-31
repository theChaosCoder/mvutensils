#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "Common.h"
#include "CPU.h"
#include "FastSearch.h"
#include "FastSearchShared.h"
#include "MotionBlockPyramid.h"


// The column and row of the block in each lane
static constexpr int LaneColumn(int lane) noexcept {
    return lane / 16 + lane % 16 / 4 * 2;
}

static constexpr int LaneRow(int lane) noexcept {
    return lane % 4;
}

struct FastSearchKernel_C {
    // Four versions of the 20 rows of 32 means of the source tile that begins at pSrc
    static void MakeTile(uint8_t *MVU_RESTRICT pTile, const uint8_t *MVU_RESTRICT pSrc, ptrdiff_t nSrcPitch) noexcept {
        for (int i = 0; i < 4; i++) {
            for (int y = 0; y < 20; y++) {
                const uint8_t *a = pSrc + (2 * y + (i >> 1)) * nSrcPitch + (i & 1);
                const uint8_t *b = a + nSrcPitch;
                uint8_t *MVU_RESTRICT pDst = pTile + i * kFastTileSize + y * 32;
                for (int x = 0; x < 32; x++)
                    pDst[x] = static_cast<uint8_t>((a[2 * x] + a[2 * x + 1] + b[2 * x] + b[2 * x + 1] + 2) >> 2);
            }
        }
    }

    // The SADs of all blocks, times 4
    static void TileSAD(uint16_t *MVU_RESTRICT pSAD, const uint8_t *MVU_RESTRICT pTile, const uint8_t *MVU_RESTRICT pRef, ptrdiff_t nRefPitch) noexcept {
        uint16_t cells[5][9];
        for (int j = 0; j < 5; j++) {
            uint16_t sums[32] = {};
            for (int y = 0; y < 4; y++) {
                for (int x = 0; x < 32; x++)
                    sums[x] = static_cast<uint16_t>(sums[x] + std::abs(pRef[x] - pTile[x]));
                pRef += nRefPitch;
                pTile += 32;
            }
            for (int i = 0; i < 8; i++)
                cells[j][i] = static_cast<uint16_t>(sums[4 * i] + sums[4 * i + 1] + sums[4 * i + 2] + sums[4 * i + 3]);
            cells[j][8] = 0;
        }
        for (int lane = 0; lane < kFastLanes; lane++) {
            const int i = LaneColumn(lane);
            const int j = LaneRow(lane);
            pSAD[lane] = static_cast<uint16_t>((cells[j][i] + cells[j][i + 1] + cells[j + 1][i] + cells[j + 1][i + 1]) * 4);
        }
    }

    // Replaces the best vector of all blocks for which vector number i costs less
    static MVU_FORCE_INLINE void Update(FastTileCosts &tc, const uint16_t *pSAD, const uint16_t *pOutside, int vx, int vy, int i) noexcept {
        for (int lane = 0; lane < kFastLanes; lane++) {
            const int dx = std::min(std::abs(tc.predictorX[lane] - vx), 63);
            const int dy = std::min(std::abs(tc.predictorY[lane] - vy), 63);
            const uint32_t distance = static_cast<uint32_t>((dx * dx + dy * dy) * 8);
            uint32_t cost = std::min<uint32_t>(pSAD[lane] + ((distance * tc.lambda[lane]) >> 16), 0xFFFF);
            if (pOutside)
                cost |= pOutside[lane];
            const bool better = cost < tc.cost[lane];
            tc.best[lane] = static_cast<uint16_t>(better ? i : tc.best[lane]);
            tc.cost[lane] = static_cast<uint16_t>(better ? cost : tc.cost[lane]);
        }
    }

    static void UpdateCosts(FastTileCosts &tc, const uint16_t *pSAD, int vx, int vy, int i) noexcept {
        Update(tc, pSAD, nullptr, vx, vy, i);
    }

    // The same for a vector that leads some blocks too far out of the picture, for which it doesn't count
    static void UpdateCostsAtBorder(FastTileCosts &tc, const uint16_t *pSAD, int vx, int vy, int i, const FastTileLimits &limits) noexcept {
        uint16_t outside[kFastLanes];
        for (int lane = 0; lane < kFastLanes; lane++) {
            const int x = limits.nTileX + vx + 16 * LaneColumn(lane);
            const int y = limits.nTileY + vy + 16 * LaneRow(lane);
            outside[lane] = (x < limits.nMin || x > limits.nMaxX || y < limits.nMin || y > limits.nMaxY) ? 0xFFFF : 0;
        }
        Update(tc, pSAD, outside, vx, vy, i);
    }

    // One bit for every lane that is i
    static uint32_t LanesEqual(const uint16_t *pLanes, int i) noexcept {
        uint32_t mask = 0;
        for (int lane = 0; lane < kFastLanes; lane++)
            mask |= static_cast<uint32_t>(pLanes[lane] == i) << lane;
        return mask;
    }

    // One bit for every lane with a vector more than one pixel away from vx, vy
    static uint32_t LanesFarFrom(const int16_t *x, const int16_t *y, int vx, int vy) noexcept {
        uint32_t mask = 0;
        for (int lane = 0; lane < kFastLanes; lane++)
            mask |= static_cast<uint32_t>(std::abs(x[lane] - vx) > 2 || std::abs(y[lane] - vy) > 2) << lane;
        return mask;
    }

    // Rows 1 2 0 3 of eight coarser vectors in the units of this level
    static void LoadCoarserVectors(int16_t *pDst, const int16_t *pSrc, ptrdiff_t stride) noexcept {
        for (int row : { 1, 2, 0, 3 }) {
            for (int i = 0; i < 8; i++)
                pDst[i] = static_cast<int16_t>(pSrc[row * stride + i] * 2);
            pDst += 8;
        }
    }

    // Adds half a pixel towards the side where the cost is lower, if it's much lower there than on the other side
    static MVU_FORCE_INLINE int HalfPel(int before, int middle, int after) noexcept {
        const int high = std::max(before, after);
        const int low = std::max(std::min(before, after) - middle - ((middle * (kFastHalfTie * 256)) >> 16), 0);
        const int limit = (std::max(high - middle, 0) * (kFastHalfBias * 256)) >> 16;
        return limit <= low ? 0 : high == before ? 1 : -1;
    }

    // Fills the lanes whose best vector is number i. The costs of the neighbours are nullptr where there is no half pixel
    static void AddResult(FastTileResult &result, const FastTileCosts &tc, int i, int vx, int vy, const uint16_t *pSAD,
        const uint16_t *pLeft, const uint16_t *pRight, const uint16_t *pUp, const uint16_t *pDown) noexcept {
        for (int lane = 0; lane < kFastLanes; lane++) {
            if (tc.best[lane] != i)
                continue;
            result.x[lane] = static_cast<int16_t>(vx + (pLeft ? HalfPel(pLeft[lane], pSAD[lane], pRight[lane]) : 0));
            result.y[lane] = static_cast<int16_t>(vy + (pUp ? HalfPel(pUp[lane], pSAD[lane], pDown[lane]) : 0));
            result.sad[lane] = pSAD[lane];
        }
    }

    // Four rows of eight blocks to the order of the lanes and back
    static void RowsToLanes(int16_t *pLanes, const int16_t *pRows, ptrdiff_t stride) noexcept {
        for (int lane = 0; lane < kFastLanes; lane++)
            pLanes[lane] = pRows[LaneRow(lane) * stride + LaneColumn(lane)];
    }

    static void LanesToRows(int16_t *pRows, ptrdiff_t stride, const int16_t *pLanes) noexcept {
        for (int lane = 0; lane < kFastLanes; lane++)
            pRows[LaneRow(lane) * stride + LaneColumn(lane)] = pLanes[lane];
    }

    // Two vectors for each one in the nearer and the farther row of the coarser level. May write 31 more than nBlkX
    static void PredictVectors(int16_t *MVU_RESTRICT pDst, const int16_t *MVU_RESTRICT pNear, const int16_t *MVU_RESTRICT pFar, int nBlkX) noexcept {
        for (int i = 0; 2 * i < nBlkX; i++) {
            const int middle = 3 * (3 * pNear[i] + pFar[i]);
            pDst[2 * i] = static_cast<int16_t>((middle + 3 * pNear[i - 1] + pFar[i - 1]) >> 3);
            pDst[2 * i + 1] = static_cast<int16_t>((middle + 3 * pNear[i + 1] + pFar[i + 1]) >> 3);
        }
    }

    // May write 15 more than nBlkX
    static void PredictLambda(uint16_t *MVU_RESTRICT pDst, const uint16_t *MVU_RESTRICT pSAD, float lambda, float lsad, int nBlkX) noexcept {
        for (int i = 0; 2 * i < nBlkX; i++) {
            const float scale = lsad / (lsad + static_cast<float>(pSAD[i]) * 0.5f);
            const uint16_t cost = static_cast<uint16_t>(static_cast<int>(std::min(lambda * scale * scale, 65535.0f)));
            pDst[2 * i] = cost;
            pDst[2 * i + 1] = cost;
        }
    }

    // The SAD of 16 samples in pairs of rows, the second one distance rows below the first and the next pair 4 rows below.
    // Half pixels are the means of the samples at 0, right, down and both. Without what the samples have beyond 8 bits,
    // which are shift bits. Pitches and steps in samples
    template<typename PixelType>
    static int PixelSAD(const PixelType *pSrc, ptrdiff_t nSrcPitch, const PixelType *pRef, ptrdiff_t nRefPitch, int right, ptrdiff_t down, int distance, int pairs, int shift) noexcept {
        int sum = 0;
        for (int i = 0; i < 2 * pairs; i++) {
            const int row = i / 2 * 4 + i % 2 * distance;
            const PixelType *s = pSrc + row * nSrcPitch;
            const PixelType *r = pRef + row * nRefPitch;
            for (int x = 0; x < 16; x++) {
                const int above = ((r[x] >> shift) + (r[x + right] >> shift) + 1) >> 1;
                const int below = ((r[x + down] >> shift) + (r[x + down + right] >> shift) + 1) >> 1;
                sum += std::abs((s[x] >> shift) - ((above + below + 1) >> 1));
            }
        }
        return sum;
    }
};

#if defined(MVTOOLS_ARM)
#include "FastSearch_NEON.h"
using FastSearchKernel = FastSearchKernel_NEON;
#else
using FastSearchKernel = FastSearchKernel_C;
#endif

static FastSearchFunction selectFastSearchFunction() {
    FastSearchFunction search = FastTileSearch<FastSearchKernel>::SearchMVs;

#if defined(MVTOOLS_X86)
    if (g_cpuinfo & MVU_CPU_AVX2)
        selectFastSearchFunctionAVX2(search);
#endif

    return search;
}

size_t FastSearchWorkspaceSize(int nBlkX, int nBlkY) noexcept {
    return FastTileSearch<FastSearchKernel>::WorkspaceSize(nBlkX, nBlkY);
}


void FastVectorPlanes::SetPointers() noexcept {
    stride = vsapi->getStride(planes.get(), 0) / sizeof(int16_t);
    x = reinterpret_cast<const int16_t *>(vsapi->getReadPtr(planes.get(), 0));
    y = x + nBlkY * stride;
    sad = reinterpret_cast<const uint16_t *>(y + nBlkY * stride);
}

FastVectorPlanes::FastVectorPlanes(const FastSuperPlanes &src, const FastSuperPlanes &ref, int nBlkX, int nBlkY, const FastSearchParams &params, bool chroma, VSCore *core, const VSAPI *vsapi) :
    vsapi(vsapi), nBlkX(nBlkX), nBlkY(nBlkY), planes(nullptr, { vsapi }) {

    VSVideoFormat format = {};
    vsapi->queryVideoFormat(&format, cfGray, stInteger, 16, 0, 0, core);
    VSFrame *frame = vsapi->newVideoFrame(&format, nBlkX, 3 * nBlkY, nullptr, core);
    planes.reset(frame);

    auto workspace = mvu_make_aligned<uint8_t>(FastSearchWorkspaceSize(nBlkX, nBlkY));
    selectFastSearchFunction()(vsapi->getWritePtr(frame, 0), vsapi->getStride(frame, 0), src, ref, params, chroma, workspace.get());
    SetPointers();
}

FastVectorPlanes::FastVectorPlanes(const VSFrame *frame, int nBlkX, int nBlkY, const std::string &prefix, const VSAPI *vsapi) :
    vsapi(vsapi), nBlkX(nBlkX), nBlkY(nBlkY), planes(nullptr, { vsapi }) {
    int err;
    planes.reset(vsapi->mapGetFrame(vsapi->getFramePropertiesRO(frame), (prefix + "AnalysisField").c_str(), 0, &err));
    if (!planes)
        return;
    if (vsapi->getVideoFrameFormat(planes.get())->bytesPerSample != 2 || vsapi->getFrameWidth(planes.get(), 0) != nBlkX || vsapi->getFrameHeight(planes.get(), 0) != 3 * static_cast<int64_t>(nBlkY))
        throw MotionBlockPyramidError("the planes of the motion vectors have another size");
    SetPointers();
}

void FastVectorPlanes::ExportFrameData(VSFrame *dst, const std::string &prefix) const noexcept {
    vsapi->mapSetFrame(vsapi->getFramePropertiesRW(dst), (prefix + "AnalysisField").c_str(), planes.get(), maReplace);
}

int FastVectorPlanes::CountAbove(int64_t maxSAD) const noexcept {
    const int limit = static_cast<int>(std::min<int64_t>(maxSAD, 65535));
    int sum = 0;
    for (int by = 0; by < nBlkY; by++)
        for (int bx = 0; bx < nBlkX; bx++)
            sum += (sad[by * stride + bx] > limit) ? 1 : 0;
    return sum;
}
