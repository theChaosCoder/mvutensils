#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <VapourSynth4.h>
#include "SuperPyramid.h"

// The planes of a super clip made with fast=1. They take the place of the pyramid levels, while FramePyramid still
// carries the geometry. There are no sub-pixel planes: the search derives half pixels from the costs of the whole
// pixels around them, and Degrain interpolates the few blocks it needs. What is left is
//  - luma at full size with a border, and chroma in one plane, U and V interleaved, with the same border in samples
//  - for every level the means of the 2x2 pixel squares of its picture, which are the picture of the next level. They always
//    have 8 bits, and so has a second luma plane that clips with more bits get for them

// How far a block may leave the picture, even if pad is larger
constexpr int kFastReach = 16;
// Pixels across and down. From one end of such a picture to the other it's as many half pixels as 16 bits can count
constexpr int kFastMaxSize = 16384;
constexpr int kFastMaxLevels = 8;
// Border of the means, in samples
constexpr int kFastMeansPad = 40;

struct FastFrameDeleter {
    const VSAPI *vsapi;
    void operator()(const VSFrame *frame) const noexcept { vsapi->freeFrame(frame); }
};
using FastFramePtr = std::unique_ptr<const VSFrame, FastFrameDeleter>;

// One level of the hierarchical search
struct FastLevel {
    int nWidth = 0; // size of the picture, always even
    int nHeight = 0;
    const uint8_t *pPicture = nullptr; // readable for at least 50 pixels to the right and 26 rows below the picture
    ptrdiff_t nPicturePitch = 0;
    const uint8_t *pMeans = nullptr; // nWidth / 2 x nHeight / 2 samples inside a border of kFastMeansPad
    ptrdiff_t nMeansPitch = 0;
};

class FastSuperPlanes {
public:
    int bitsPerSample = 0;
    int bytesPerSample = 0;

    // The first pixel inside the border, pitches in bytes
    const uint8_t *pLuma = nullptr;
    ptrdiff_t nLumaPitch = 0;
    const uint8_t *pChroma = nullptr; // UVUV, nullptr for GRAY
    ptrdiff_t nChromaPitch = 0;

    int nLevels = 0;
    FastLevel levels[kFastMaxLevels];

    // Throws unless these settings are among the few that fast supports
    static void CheckFormat(const VSVideoInfo &vi, int nBlkSizeX, int nBlkSizeY, int nOverlapX, int nOverlapY, int nPel);

    // Constructor to build from a source frame, super only supplies the geometry
    FastSuperPlanes(const VSFrame *srcFrame, const FramePyramid &super, VSCore *core, const VSAPI *vsapi);
    // Constructor to load the planes from the properties of a super clip frame, whose metadata super was loaded from. Doesn't
    // take ownership of superFrame
    FastSuperPlanes(const VSFrame *superFrame, const FramePyramid &super, const std::string &prefix, const VSAPI *vsapi);

    void ExportFrameData(VSFrame *dst, const std::string &prefix) const noexcept;

private:
    const VSAPI *vsapi;
    FastFramePtr luma, chroma;
    FastFramePtr luma8; // nullptr if luma has 8 bits itself
    std::vector<FastFramePtr> means; // one for every level

    uint8_t *NewPlane(FastFramePtr &plane, int width, int height, int bytesPerSample, ptrdiff_t &pitch, VSCore *core) const;
    const uint8_t *LoadPlane(FastFramePtr &plane, const VSFrame *superFrame, const std::string &key, int index, int width, int height, int bytesPerSample, ptrdiff_t &pitch) const;
    void SetLevel(int level, const FramePyramid &super, const uint8_t *pMeansPlane, ptrdiff_t pitch) noexcept;
    template<typename PixelType>
    void BuildPlanes(const VSFrame *srcFrame, const FramePyramid &super, VSCore *core);
};

struct FastSuperFunctions {
    // The means of nWidth squares of 2x2 pixels
    void (*makeMeans)(uint8_t *pDst, const uint8_t *pSrc, ptrdiff_t nSrcPitch, int nWidth);
    // nWidth samples of U and of V side by side
    void (*interleave)(uint8_t *pDst, const uint8_t *pSrcU, const uint8_t *pSrcV, int nWidth);
    void (*interleave16)(uint16_t *pDst, const uint16_t *pSrcU, const uint16_t *pSrcV, int nWidth);
    // Rounds samples with more bits to 8 bits
    void (*roundTo8)(uint8_t *pDst, const uint16_t *pSrc, int nWidth, int bitsPerSample);
};

#if defined(MVTOOLS_X86)
void selectFastSuperFunctionsAVX2(FastSuperFunctions &functions);
#endif
