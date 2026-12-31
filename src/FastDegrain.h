#pragma once

#include <cstddef>
#include <cstdint>
#include "FastSearch.h"
#include "FastSuper.h"

constexpr int kFastMaxRadius = 4;
constexpr int kFastMaxRefs = 2 * kFastMaxRadius;

struct FastDegrainRef {
    const FastSuperPlanes *planes;
    const FastVectorPlanes *vectors;
    float thSAD; // of 8 bit samples, like the SADs of the vectors
    float userWeight;
};

// One pass of Degrain with a super clip made with fast=1
struct FastDegrainJob {
    int nBlkX, nBlkY;
    int nWidth, nHeight; // of the clip
    int nReach; // how far a block may leave the picture

    const FastSuperPlanes *center;
    float centerUserWeight;
    // Only those that can be used, all with the pitches of center
    FastDegrainRef refs[kFastMaxRefs];
    int nRefs;

    uint8_t *pDst[3]; // nullptr for the planes that this pass leaves out
    ptrdiff_t nDstPitch[3];
};

// Writes all rows of the planes in pDst. Returns false if a vector leads out of the planes, which only damaged ones do
bool FastDegrain(const FastDegrainJob &job);

// workspace is FastDegrainWorkspaceSize bytes at a multiple of 64
using FastDegrainFunction = bool (*)(const FastDegrainJob &job, uint8_t *workspace);

#if defined(MVTOOLS_X86)
void selectFastDegrainFunctionAVX2(FastDegrainFunction &degrain, int bytesPerSample);
#endif
