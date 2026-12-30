#pragma once

#include <cstdint>
#include <algorithm>
#include <type_traits>
#include <vector>
#include "Common.h"

// top, middle, botom and left, middle, right windows
#define OW_TL 0
#define OW_TM 1
#define OW_TR 2
#define OW_ML 3
#define OW_MM 4
#define OW_MR 5
#define OW_BL 6
#define OW_BM 7
#define OW_BR 8

class OverlapWindows {
    int nx = -1; // window sizes
    int ny = -1;
    int ox = -1; // overap sizes
    int oy = -1;
    int size = -1; // full window size= nx*channels*ny

    std::vector<int16_t> windows; // one for every combination of neighbours a block can have
public:
    OverlapWindows() = default;
    // channels: the interleaved samples of a pixel, which all get the weight of the pixel. The sizes count pixels
    void Init(int nx, int ny, int ox, int oy, int channels = 1);
    // The window of block (bx, by), which fades out only towards the neighbours it has
    const int16_t *GetWindow(int bx, int by, int nBlkX, int nBlkY) const {
        auto neighbours = [](int b, int nBlk) { return (b > 0 ? 1 : 0) + (b < nBlk - 1 ? 2 : 0); };
        return windows.data() + size * (neighbours(by, nBlkY) * 4 + neighbours(bx, nBlkX));
    }
};



using OverlapsFunction = void (*)(uint8_t *pDst, ptrdiff_t nDstPitch,
                                  const uint8_t *pSrc, ptrdiff_t nSrcPitch,
                                  const int16_t *pWin, ptrdiff_t nWinPitch);


template <typename PixelType>
static void ToPixels(uint8_t * MVU_RESTRICT pDst8, ptrdiff_t nDstPitch, const uint8_t * MVU_RESTRICT pSrc8, ptrdiff_t nSrcPitch, int nWidth, int nHeight, int bitsPerSample) {
    // float pixels accumulate in float (1x width); 8/16-bit accumulate in a 2x-width integer.
    using Acc = std::conditional_t<std::is_floating_point_v<PixelType>, float, std::conditional_t<sizeof(PixelType) == 1, uint16_t, uint32_t>>;
    const int clampMax = PixelMaxValue<PixelType>(bitsPerSample);

    for (int h = 0; h < nHeight; h++) {
        const Acc *pSrc = (const Acc *)pSrc8;
        PixelType *pDst = (PixelType *)pDst8;
        for (int i = 0; i < nWidth; i++) {
            Acc a = (Acc)ShiftDivide<5, 16>(pSrc[i]);
            pDst[i] = (PixelType)ClampIntToRange(a, clampMax);
        }
        pDst8 += nDstPitch;
        pSrc8 += nSrcPitch;
    }
}

OverlapsFunction selectOverlapsFunction(unsigned width, unsigned height, unsigned bits);

#if defined(MVTOOLS_X86)
void selectOverlapsFunctionAVX2(unsigned width, unsigned height, unsigned bits, OverlapsFunction &overs);
#endif
