#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <VapourSynth4.h>
#include "FastSuper.h"

struct FastSearchParams {
    int lambda = 150; // cost of a vector that leaves its prediction
    int lsad = 200; // SAD, for an 8x8 block, at which that has dropped to a quarter
    int nReach = kFastReach; // how far a block may leave the picture
};

// Motion vectors as they travel between Analyse and Degrain if the super clip was made with fast=1: planes of
// nBlkX x nBlkY 16 bit numbers for x and y in half pixels and for the SAD of 8 bit samples, one below the other in a
// GRAY16 frame
class FastVectorPlanes {
public:
    const int16_t *x = nullptr; // nullptr if the frame has no vectors
    const int16_t *y = nullptr;
    const uint16_t *sad = nullptr;
    ptrdiff_t stride = 0; // in numbers, not bytes

    // Searches the motion from src to ref
    FastVectorPlanes(const FastSuperPlanes &src, const FastSuperPlanes &ref, int nBlkX, int nBlkY, const FastSearchParams &params, bool chroma, VSCore *core, const VSAPI *vsapi);
    // Loads the vectors from frame properties, doesn't take ownership of frame
    FastVectorPlanes(const VSFrame *frame, int nBlkX, int nBlkY, const std::string &prefix, const VSAPI *vsapi);

    void ExportFrameData(VSFrame *dst, const std::string &prefix) const noexcept;

    // The number of blocks with a SAD above maxSAD
    [[nodiscard]] int CountAbove(int64_t maxSAD) const noexcept;

private:
    const VSAPI *vsapi;
    int nBlkX, nBlkY;
    FastFramePtr planes;

    void SetPointers() noexcept;
};

// pDst holds the three planes of a FastVectorPlanes, workspace is FastSearchWorkspaceSize bytes at a multiple of 64
using FastSearchFunction = void (*)(uint8_t *pDst, ptrdiff_t nDstPitch, const FastSuperPlanes &src, const FastSuperPlanes &ref, const FastSearchParams &params, bool chroma, uint8_t *workspace);

size_t FastSearchWorkspaceSize(int nBlkX, int nBlkY) noexcept;

#if defined(MVTOOLS_X86)
void selectFastSearchFunctionAVX2(FastSearchFunction &search);
#endif
