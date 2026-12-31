#include <algorithm>
#include <cstring>

#include "Common.h"
#include "CPU.h"
#include "FastSuper.h"


// The border of the full size planes: samples to the sides, rows of luma above and below, half as many rows of chroma.
// Blocks leave the picture by up to kFastReach pixels, half pixels need up to 2 more, and the kernels always read whole
// registers and tiles. A tile of the search begins at the last block at the latest, 16 pixels before the end of the picture,
// and is 65 pixels wide and 41 rows high.
static constexpr int kSideBorder = 64;
static constexpr int kEndBorder = 28;

static void FastMeans_C(uint8_t *MVU_RESTRICT pDst, const uint8_t *MVU_RESTRICT pSrc, ptrdiff_t nSrcPitch, int nWidth) {
    const uint8_t *pSrcNext = pSrc + nSrcPitch;
    for (int x = 0; x < nWidth; x++)
        pDst[x] = static_cast<uint8_t>((pSrc[2 * x] + pSrc[2 * x + 1] + pSrcNext[2 * x] + pSrcNext[2 * x + 1] + 2) >> 2);
}

template<typename PixelType>
static void FastInterleave_C(PixelType *MVU_RESTRICT pDst, const PixelType *MVU_RESTRICT pSrcU, const PixelType *MVU_RESTRICT pSrcV, int nWidth) {
    for (int x = 0; x < nWidth; x++) {
        pDst[2 * x] = pSrcU[x];
        pDst[2 * x + 1] = pSrcV[x];
    }
}

static void FastRoundTo8_C(uint8_t *MVU_RESTRICT pDst, const uint16_t *MVU_RESTRICT pSrc, int nWidth, int bitsPerSample) {
    const int shift = bitsPerSample - 8;
    const int rounding = (1 << shift) >> 1;
    for (int x = 0; x < nWidth; x++)
        pDst[x] = static_cast<uint8_t>(std::min(std::min(pSrc[x] + rounding, 65535) >> shift, 255));
}

// Rows of planes that are a multiple of 1024 bytes apart would compete for the same few places in the cache
static int AvoidAliasing(int width) noexcept {
    return RoundUpToAlignment(width) % 1024 == 0 ? width + MVU_MEMORY_ALIGN : width;
}

static int PlaneWidth(const FramePyramid &super) noexcept {
    return AvoidAliasing(super.nWidth[0] + 2 * kSideBorder);
}

static int LumaHeight(const FramePyramid &super) noexcept {
    return super.nHeight[0] + 2 * kEndBorder;
}

static int ChromaHeight(const FramePyramid &super) noexcept {
    return super.nHeight[0] / 2 + kEndBorder;
}

// Size of the picture of a level
static int LevelDimension(int size, int level) noexcept {
    return (size >> level) & ~1;
}

static int MeansWidth(int levelWidth) noexcept {
    return AvoidAliasing(RoundUpToAlignment(levelWidth / 2 + 2 * kFastMeansPad + 24));
}

static int MeansHeight(int levelHeight) noexcept {
    return levelHeight / 2 + 2 * kFastMeansPad;
}

// The coarsest level still has a few blocks in both directions
static int LevelCount(const FramePyramid &super) noexcept {
    int levels = 1;
    while (levels < kFastMaxLevels && (std::min(super.nWidth[0], super.nHeight[0]) >> levels) >= 40)
        levels++;
    return levels;
}

void FastSuperPlanes::CheckFormat(const VSVideoInfo &vi, int nBlkSizeX, int nBlkSizeY, int nOverlapX, int nOverlapY, int nPel) {
    const VSVideoFormat &format = vi.format;
    if (format.sampleType != stInteger || format.bitsPerSample > 16 || (format.colorFamily != cfGray && (format.subSamplingW != 1 || format.subSamplingH != 1))
        || vi.width > kFastMaxSize || vi.height > kFastMaxSize || nPel != 2 || nBlkSizeX != 16 || nBlkSizeY != 16 || nOverlapX != 8 || nOverlapY != 8)
        throw SuperPyramidError("fast needs a clip of 8 to 16 bits, GRAY or YUV420, up to " + std::to_string(kFastMaxSize) + " pixels wide and high, pel=2, blksize=16 and overlap=8");
}

uint8_t *FastSuperPlanes::NewPlane(FastFramePtr &plane, int width, int height, int bytesPerSample, ptrdiff_t &pitch, VSCore *core) const {
    VSVideoFormat format = {};
    vsapi->queryVideoFormat(&format, cfGray, stInteger, bytesPerSample * 8, 0, 0, core);
    VSFrame *frame = vsapi->newVideoFrame(&format, width, height, nullptr, core);
    plane = FastFramePtr(frame, { vsapi });
    pitch = vsapi->getStride(frame, 0);
    return vsapi->getWritePtr(frame, 0);
}

const uint8_t *FastSuperPlanes::LoadPlane(FastFramePtr &plane, const VSFrame *superFrame, const std::string &key, int index, int width, int height, int bytesPerSample, ptrdiff_t &pitch) const {
    int err;
    plane = FastFramePtr(vsapi->mapGetFrame(vsapi->getFramePropertiesRO(superFrame), key.c_str(), index, &err), { vsapi });
    if (!plane || vsapi->getVideoFrameFormat(plane.get())->bytesPerSample != bytesPerSample || vsapi->getFrameWidth(plane.get(), 0) != width || vsapi->getFrameHeight(plane.get(), 0) != height)
        throw SuperPyramidError("the planes of the fast super clip are missing or have another size");
    pitch = vsapi->getStride(plane.get(), 0);
    return vsapi->getReadPtr(plane.get(), 0);
}

void FastSuperPlanes::SetLevel(int level, const FramePyramid &super, const uint8_t *pMeansPlane, ptrdiff_t pitch) noexcept {
    FastLevel &l = levels[level];
    l.nWidth = LevelDimension(super.nWidth[0], level);
    l.nHeight = LevelDimension(super.nHeight[0], level);
    if (level > 0) {
        l.pPicture = levels[level - 1].pMeans;
        l.nPicturePitch = levels[level - 1].nMeansPitch;
    }
    l.pMeans = pMeansPlane + kFastMeansPad * pitch + kFastMeansPad;
    l.nMeansPitch = pitch;
}

// Neighbours in the chroma plane
template<typename PixelType>
struct FastUVPair {
    PixelType u, v;
};

// Extends a row of realWidth samples or UV pairs to the right until width is reached and then by the border to both sides
template<typename SampleType>
static void PadRow(SampleType *pRow, int realWidth, int width, int border) noexcept {
    const SampleType first = pRow[0];
    const SampleType last = pRow[realWidth - 1];
    std::fill_n(pRow - border, border, first);
    std::fill_n(pRow + realWidth, width - realWidth + border, last);
}

// Repeats the first and the last row, which already have their borders, above and below the plane. Everything but the
// number of rows is in bytes
static void PadRows(uint8_t *pPlane, ptrdiff_t pitch, int width, int height, int sideBorder, int endBorder) noexcept {
    const size_t rowSize = width + 2 * sideBorder;
    uint8_t *pFirst = pPlane - sideBorder;
    uint8_t *pLast = pFirst + (height - 1) * pitch;
    for (int y = 1; y <= endBorder; y++) {
        memcpy(pFirst - y * pitch, pFirst, rowSize);
        memcpy(pLast + y * pitch, pLast, rowSize);
    }
}

static FastSuperFunctions selectFastSuperFunctions() {
    FastSuperFunctions functions = { FastMeans_C, FastInterleave_C<uint8_t>, FastInterleave_C<uint16_t>, FastRoundTo8_C };

#if defined(MVTOOLS_X86)
    if (g_cpuinfo & MVU_CPU_AVX2)
        selectFastSuperFunctionsAVX2(functions);
#endif

    return functions;
}

template<typename PixelType>
void FastSuperPlanes::BuildPlanes(const VSFrame *srcFrame, const FramePyramid &super, VSCore *core) {
    constexpr int pixelSize = sizeof(PixelType);
    const FastSuperFunctions functions = selectFastSuperFunctions();

    const int width = super.nWidth[0];
    const int height = super.nHeight[0];

    uint8_t *pLumaW = NewPlane(luma, PlaneWidth(super), LumaHeight(super), pixelSize, nLumaPitch, core) + kEndBorder * nLumaPitch + kSideBorder * pixelSize;
    pLuma = pLumaW;

    // The search works with 8 bits, no matter how many the clip has
    uint8_t *pLuma8W = pLumaW;
    ptrdiff_t nLuma8Pitch = nLumaPitch;
    if constexpr (pixelSize > 1)
        pLuma8W = NewPlane(luma8, PlaneWidth(super), LumaHeight(super), 1, nLuma8Pitch, core) + kEndBorder * nLuma8Pitch + kSideBorder;
    levels[0].pPicture = pLuma8W;
    levels[0].nPicturePitch = nLuma8Pitch;

    nLevels = LevelCount(super);
    uint8_t *pMeansW[kFastMaxLevels];
    for (int i = 0; i < nLevels; i++) {
        ptrdiff_t pitch;
        means.emplace_back(nullptr, FastFrameDeleter{ vsapi });
        uint8_t *pPlane = NewPlane(means[i], MeansWidth(LevelDimension(width, i)), MeansHeight(LevelDimension(height, i)), 1, pitch, core);
        SetLevel(i, super, pPlane, pitch);
        pMeansW[i] = pPlane + kFastMeansPad * pitch + kFastMeansPad;
    }

    auto meansRow = [&](int level, int y) {
        const FastLevel &l = levels[level];
        uint8_t *pDst = pMeansW[level] + y * l.nMeansPitch;
        functions.makeMeans(pDst, l.pPicture + 2 * y * l.nPicturePitch, l.nPicturePitch, l.nWidth / 2);
        PadRow(pDst, l.nWidth / 2, l.nWidth / 2, kFastMeansPad);
    };

    const uint8_t *pSrc = vsapi->getReadPtr(srcFrame, 0);
    const ptrdiff_t nSrcPitch = vsapi->getStride(srcFrame, 0);
    for (int y = 0; y < height; y++) {
        PixelType *pDst = reinterpret_cast<PixelType *>(pLumaW + y * nLumaPitch);
        memcpy(pDst, pSrc + std::min(y, super.nRealHeight[0] - 1) * nSrcPitch, super.nRealWidth[0] * sizeof(PixelType));
        PadRow(pDst, super.nRealWidth[0], width, kSideBorder);
        if constexpr (pixelSize > 1) {
            uint8_t *pDst8 = pLuma8W + y * nLuma8Pitch;
            functions.roundTo8(pDst8, pDst, width, bitsPerSample);
            PadRow(pDst8, width, width, kSideBorder);
        }
        if (y % 2 == 1) // while both rows are in the cache
            meansRow(0, y / 2);
    }
    PadRows(pLumaW, nLumaPitch, width * pixelSize, height, kSideBorder * pixelSize, kEndBorder);
    if constexpr (pixelSize > 1)
        PadRows(pLuma8W, nLuma8Pitch, width, height, kSideBorder, kEndBorder);

    for (int i = 0; i < nLevels; i++) {
        if (i > 0)
            for (int y = 0; y < levels[i].nHeight / 2; y++)
                meansRow(i, y);
        PadRows(pMeansW[i], levels[i].nMeansPitch, levels[i].nWidth / 2, levels[i].nHeight / 2, kFastMeansPad, kFastMeansPad);
    }

    if (super.chroma) {
        uint8_t *pChromaW = NewPlane(chroma, PlaneWidth(super), ChromaHeight(super), pixelSize, nChromaPitch, core) + kEndBorder / 2 * nChromaPitch + kSideBorder * pixelSize;
        pChroma = pChromaW;

        const uint8_t *pSrcU = vsapi->getReadPtr(srcFrame, 1);
        const uint8_t *pSrcV = vsapi->getReadPtr(srcFrame, 2);
        const ptrdiff_t nSrcPitchU = vsapi->getStride(srcFrame, 1);
        const ptrdiff_t nSrcPitchV = vsapi->getStride(srcFrame, 2);
        for (int y = 0; y < height / 2; y++) {
            uint8_t *pDst = pChromaW + y * nChromaPitch;
            const int srcY = std::min(y, super.nRealHeight[1] - 1);
            if constexpr (pixelSize > 1)
                functions.interleave16(reinterpret_cast<uint16_t *>(pDst), reinterpret_cast<const uint16_t *>(pSrcU + srcY * nSrcPitchU), reinterpret_cast<const uint16_t *>(pSrcV + srcY * nSrcPitchV), super.nRealWidth[1]);
            else
                functions.interleave(pDst, pSrcU + srcY * nSrcPitchU, pSrcV + srcY * nSrcPitchV, super.nRealWidth[1]);
            PadRow(reinterpret_cast<FastUVPair<PixelType> *>(pDst), super.nRealWidth[1], width / 2, kSideBorder / 2);
        }
        PadRows(pChromaW, nChromaPitch, width * pixelSize, height / 2, kSideBorder * pixelSize, kEndBorder / 2);
    }
}

FastSuperPlanes::FastSuperPlanes(const VSFrame *srcFrame, const FramePyramid &super, VSCore *core, const VSAPI *vsapi) :
    bitsPerSample(super.bitsPerSample), bytesPerSample(super.bitsPerSample > 8 ? 2 : 1),
    vsapi(vsapi), luma(nullptr, { vsapi }), chroma(nullptr, { vsapi }), luma8(nullptr, { vsapi }) {

    if (bytesPerSample == 1)
        BuildPlanes<uint8_t>(srcFrame, super, core);
    else
        BuildPlanes<uint16_t>(srcFrame, super, core);
}

FastSuperPlanes::FastSuperPlanes(const VSFrame *superFrame, const FramePyramid &super, const std::string &prefix, const VSAPI *vsapi) :
    bitsPerSample(super.bitsPerSample), bytesPerSample(super.bitsPerSample > 8 ? 2 : 1),
    vsapi(vsapi), luma(nullptr, { vsapi }), chroma(nullptr, { vsapi }), luma8(nullptr, { vsapi }) {

    // The search takes the number of blocks from the size of the planes
    if (super.nWidth[0] != BlockAlignedDimension(super.nRealWidth[0], 16, 8) || super.nHeight[0] != BlockAlignedDimension(super.nRealHeight[0], 16, 8))
        throw SuperPyramidError("Invalid super frame metadata");

    pLuma = LoadPlane(luma, superFrame, prefix + "SuperWhole", 0, PlaneWidth(super), LumaHeight(super), bytesPerSample, nLumaPitch) + kEndBorder * nLumaPitch + kSideBorder * bytesPerSample;
    if (super.chroma)
        pChroma = LoadPlane(chroma, superFrame, prefix + "SuperWhole", 1, PlaneWidth(super), ChromaHeight(super), bytesPerSample, nChromaPitch) + kEndBorder / 2 * nChromaPitch + kSideBorder * bytesPerSample;

    levels[0].pPicture = pLuma;
    levels[0].nPicturePitch = nLumaPitch;
    if (bytesPerSample > 1) {
        ptrdiff_t pitch;
        levels[0].pPicture = LoadPlane(luma8, superFrame, prefix + "SuperEight", 0, PlaneWidth(super), LumaHeight(super), 1, pitch) + kEndBorder * pitch + kSideBorder;
        levels[0].nPicturePitch = pitch;
    }

    nLevels = LevelCount(super);
    for (int i = 0; i < nLevels; i++) {
        ptrdiff_t pitch;
        means.emplace_back(nullptr, FastFrameDeleter{ vsapi });
        const uint8_t *pPlane = LoadPlane(means[i], superFrame, prefix + "SuperMeans", i,
            MeansWidth(LevelDimension(super.nWidth[0], i)), MeansHeight(LevelDimension(super.nHeight[0], i)), 1, pitch);
        SetLevel(i, super, pPlane, pitch);
    }
}

void FastSuperPlanes::ExportFrameData(VSFrame *dst, const std::string &prefix) const noexcept {
    VSMap *props = vsapi->getFramePropertiesRW(dst);

    vsapi->mapSetInt(props, (prefix + "SuperFast").c_str(), 1, maReplace);
    vsapi->mapSetFrame(props, (prefix + "SuperWhole").c_str(), luma.get(), maReplace);
    if (chroma)
        vsapi->mapSetFrame(props, (prefix + "SuperWhole").c_str(), chroma.get(), maAppend);
    if (luma8)
        vsapi->mapSetFrame(props, (prefix + "SuperEight").c_str(), luma8.get(), maReplace);
    for (size_t i = 0; i < means.size(); i++)
        vsapi->mapSetFrame(props, (prefix + "SuperMeans").c_str(), means[i].get(), i == 0 ? maReplace : maAppend);
}
