#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include <VapourSynth4.h>
#include <VSHelper4.h>

#include "Common.h"
#include "SuperPyramid.h"
#include "MotionBlockPyramid.h"
#include "SADFunctions.h"
#include "DepanShared.h"

constexpr char prop_DepanAnalyse_info[] = "DepanAnalyse_info";


struct DepanAnalyseData {
    VSNode *clip = nullptr;
    VSNode *vectors = nullptr;
    VSNode *mask = nullptr;
    VSVideoFormat maskFormat = {};
    bool zoom = false;
    bool rot = false;
    float pixaspect = 0.0f;
    float error = 0.0f;
    bool info = false;
    float wrong = 0.0f;
    float zerow = 0.0f;
    int64_t thscd1 = 0;
    float thscd2 = 0;
    AnalysisGeometry geometry;
    SADFunction SAD = nullptr;
    bool fields = false;
    bool tff = false;
    bool tff_exists = false;

    int deltaFrame = 0;

    std::string prefix;

    const VSVideoInfo *vi = nullptr;

    const VSAPI *vsapi = nullptr;

    DepanAnalyseData(const VSAPI *vsapi) : vsapi(vsapi) {};

    ~DepanAnalyseData() {
        vsapi->freeNode(clip);
        vsapi->freeNode(vectors);
        vsapi->freeNode(mask);
    }
};


// Block weight from the mask pixel at (x, y), on the 8-bit scale (0..255) whatever the mask's format.
static float MaskWeight(const uint8_t *maskp, ptrdiff_t pitch, int x, int y, const VSVideoFormat &format) noexcept {
    const uint8_t *row = maskp + y * pitch;
    if (format.sampleType == stFloat) {
        float v = reinterpret_cast<const float *>(row)[x];
        return v > 0.0f ? std::min(v, 1.0f) * 255.0f : 0.0f; // also maps NaN to 0
    }
    if (format.bytesPerSample == 1)
        return row[x];
    return reinterpret_cast<const uint16_t *>(row)[x] * 255.0f / ((1 << format.bitsPerSample) - 1);
}


// Fits tr to the block vectors by weighted least squares and returns how far the vectors were off from the tr passed in (root
// mean square, in pixels). Without fitZoom or fitRot, or if the variance of the block positions is less than minSpread, it
// doesn't zoom or rotate.
static float FitTransform(transform *tr, const float *blockDx, const float *blockDy, const int *blockX, const int *blockY, const float *blockWeight, int nBlkX, int nBlkY, bool fitZoom, bool fitRot, double minSpread, float pixaspect) {
    double norm = 0, error2 = 0;
    double x = 0, y = 0, dx = 0, dy = 0; // weighted means of the positions and vectors
    double xx = 0, yy = 0, xy = 0, xdx = 0, xdy = 0, ydx = 0, ydy = 0; // and of their products
    for (int i = 0; i < nBlkX * nBlkY; i++) {
        const double bw = blockWeight[i], bx = blockX[i], by = blockY[i], bdx = blockDx[i], bdy = blockDy[i];
        const double xdif = tr->dxc + tr->dxx * bx + tr->dxy * by - bx - bdx;
        const double ydif = tr->dyc + tr->dyx * bx + tr->dyy * by - by - bdy;
        norm += bw;
        error2 += bw * (xdif * xdif + ydif * ydif);
        x += bw * bx;
        y += bw * by;
        dx += bw * bdx;
        dy += bw * bdy;
        xx += bw * bx * bx;
        yy += bw * by * by;
        xy += bw * bx * by;
        xdx += bw * bx * bdx;
        xdy += bw * bx * bdy;
        ydx += bw * by * bdx;
        ydy += bw * by * bdy;
    }
    if (norm <= 0)
        return 0.0f; // nothing to fit to

    x /= norm;
    y /= norm;
    dx /= norm;
    dy /= norm;
    // from here on relative to the means, which leaves the shift out
    xx = xx / norm - x * x;
    yy = yy / norm - y * y;
    xy = xy / norm - x * y;
    xdx = xdx / norm - x * dx;
    xdy = xdy / norm - x * dy;
    ydx = ydx / norm - y * dx;
    ydy = ydy / norm - y * dy;

    // With dxx = dyy = 1 + zoom, dxy = rot and dyx = -pixaspect^2 * rot the vectors should be
    //   dx = dxc + zoom * x + rot * y
    //   dy = dyc + zoom * y - pixaspect^2 * rot * x
    // The error is smallest where its derivatives with respect to zoom and rot are 0:
    //   a * zoom + b * rot = d
    //   b * zoom + c * rot = e
    const double pixaspect2 = static_cast<double>(pixaspect) * pixaspect;
    const double a = xx + yy;
    const double b = (1 - pixaspect2) * xy;
    const double c = yy + pixaspect2 * pixaspect2 * xx;
    const double d = xdx + ydy;
    const double e = ydx - pixaspect2 * xdy;

    const double det = a * c - b * b;

    double zoom = 0, rot = 0;
    if (a > minSpread && det > 0) {
        if (fitZoom && fitRot) {
            zoom = (d * c - e * b) / det;
            rot = (e * a - d * b) / det;
        } else if (fitZoom) {
            zoom = d / a;
        } else if (fitRot) {
            rot = e / c;
        }
    }

    tr->dxc = static_cast<float>(dx - zoom * x - rot * y);
    tr->dxx = static_cast<float>(1 + zoom);
    tr->dxy = static_cast<float>(rot);
    tr->dyc = static_cast<float>(dy - zoom * y + pixaspect2 * rot * x);
    tr->dyx = static_cast<float>(-pixaspect2 * rot);
    tr->dyy = tr->dxx;

    return static_cast<float>(std::sqrt(error2 / norm));
}


// Sets the weights of the blocks for the next fit and returns how many of them can be trusted.
static int RejectBadBlocks(const transform *tr, const float *blockDx, const float *blockDy, const int64_t *blockSAD, const int *blockX, const int *blockY, float *blockWeight, int nBlkX, int nBlkY, float wrongDif, float globalDif, int64_t thSCD1, float zeroWeight, const float *blockWeightMask, int ignoredBorderX, int ignoredBorderY) {
    int accepted = 0;
    for (int j = 0; j < nBlkY; j++) {
        for (int i = 0; i < nBlkX; i++) {
            int n = j * nBlkX + i;
            if (i < ignoredBorderX || i >= nBlkX - ignoredBorderX || j < ignoredBorderY || j >= nBlkY - ignoredBorderY) {
                blockWeight[n] = 0; // disable  blocks near frame borders
            } else if (blockSAD[n] > thSCD1) {
                blockWeight[n] = 0; // disable bad block with big SAD
            } else if (i > 0 && i < (nBlkX - 1) && j > 0 && j < (nBlkY - 1) && (fabsf((blockDx[n - 1 - nBlkX] + blockDx[n - nBlkX] + blockDx[n + 1 - nBlkX] +
                                                          blockDx[n - 1] + blockDx[n + 1] +
                                                          blockDx[n - 1 + nBlkX] + blockDx[n + nBlkX] + blockDx[n + 1 + nBlkX]) /
                                                             8 -
                                                         blockDx[n]) > wrongDif)) {
                blockWeight[n] = 0; // disable blocks very different from neighbours
            } else if (i > 0 && i < (nBlkX - 1) && j > 0 && j < (nBlkY - 1) && (fabsf((blockDy[n - 1 - nBlkX] + blockDy[n - nBlkX] + blockDy[n + 1 - nBlkX] +
                                                          blockDy[n - 1] + blockDy[n + 1] +
                                                          blockDy[n - 1 + nBlkX] + blockDy[n + nBlkX] + blockDy[n + 1 + nBlkX]) /
                                                             8 -
                                                         blockDy[n]) > wrongDif)) {
                blockWeight[n] = 0; // disable blocks very different from neighbours
            } else if (fabsf(tr->dxc + tr->dxx * blockX[n] + tr->dxy * blockY[n] - blockX[n] - blockDx[n]) > globalDif) {
                blockWeight[n] = 0; // disable blocks very different from global
            } else if (fabsf(tr->dyc + tr->dyx * blockX[n] + tr->dyy * blockY[n] - blockY[n] - blockDy[n]) > globalDif) {
                blockWeight[n] = 0; // disable blocks very different from global
            } else {
                const bool zeroVector = blockDx[n] == 0.0f && blockDy[n] == 0.0f;
                blockWeight[n] = zeroVector ? zeroWeight * blockWeightMask[n] : blockWeightMask[n]; // good block
                accepted += blockWeightMask[n] > 0.0f;
            }
        }
    }
    return accepted;
}


// How much of the picture stands still, from 0 to 1: the share of the blocks that have a zero vector even though they would show it
// if the camera moved. Uniform areas and edges along the movement don't show it, so they are left out. frame is the one the vectors
// come from, which has the picture they were searched for.
static float StillShare(const MotionBlockPyramid &vectors, const VSFrame *frame, SADFunction SAD, const std::vector<float> &blockWeight, const VSAPI *vsapi) noexcept {
    const VSVideoFormat &format = *vsapi->getVideoFrameFormat(frame);
    if (!SAD || vsapi->getFrameWidth(frame, 0) != vectors.nRealWidth || vsapi->getFrameHeight(frame, 0) != vectors.nRealHeight || format.bitsPerSample != vectors.bitsPerSample)
        return 0.0f; // can't tell, somebody replaced the picture

    const uint8_t *srcp = vsapi->getReadPtr(frame, 0);
    const ptrdiff_t pitch = vsapi->getStride(frame, 0);
    // an eighth of a level per pixel on the 8-bit scale (float SAD uses the 16-bit scale)
    const int64_t minSAD = static_cast<int64_t>(vectors.nBlkSizeX) * vectors.nBlkSizeY * ((1 << std::min(16, vectors.bitsPerSample)) - 1) / 255 / 8;

    float moving = 0, still = 0;
    for (int j = 0; j < vectors.nBlkY; j++) {
        for (int i = 0; i < vectors.nBlkX; i++) {
            const BlockData block = vectors.GetBlock(i, j);
            const float weight = blockWeight[j * vectors.nBlkX + i];
            if (block.vector.x != 0 || block.vector.y != 0) {
                moving += weight;
            } else if (weight > 0 && block.x + vectors.nBlkSizeX < vectors.nRealWidth && block.y + vectors.nBlkSizeY < vectors.nRealHeight) {
                // it has to look different when it's moved by a pixel, both horizontally and vertically
                const uint8_t *blockp = srcp + block.y * pitch + block.x * format.bytesPerSample;
                if (SAD(blockp, pitch, blockp + format.bytesPerSample, pitch) > minSAD && SAD(blockp, pitch, blockp + pitch, pitch) > minSAD)
                    still += weight;
            }
        }
    }
    return still > 0 ? still / (still + moving) : 0.0f;
}


static const VSFrame *VS_CC depanAnalyseGetFrame(int n, int activationReason, void *instanceData, [[maybe_unused]] void **frameData, VSFrameContext *frameCtx, VSCore *core, const VSAPI *vsapi) noexcept {
    DepanAnalyseData *d = reinterpret_cast<DepanAnalyseData *>(instanceData);

    const bool backward = d->deltaFrame > 0;
    const int nframemv = backward ? std::max(0, n - 1) : n; // the frame whose blocks are used, the previous one if backward

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(nframemv, d->vectors, frameCtx);
        vsapi->requestFrameFilter(n, d->clip, frameCtx);
        if (d->fields && n > 0)
            vsapi->requestFrameFilter(n - 1, d->clip, frameCtx); // for its field parity

        if (d->mask)
            vsapi->requestFrameFilter(nframemv, d->mask, frameCtx);
    } else if (activationReason == arAllFramesReady) {
        const VSFrame *src = vsapi->getFrameFilter(n, d->clip, frameCtx);
        VSFrame *dst = vsapi->copyFrame(src, core);
        vsapi->freeFrame(src);

        const VSFrame *mask = nullptr;

        try {
            VSMap *dst_props = vsapi->getFramePropertiesRW(dst);

            const int nFields = d->fields ? 2 : 1;

            const uint8_t *maskp = nullptr;
            ptrdiff_t mask_pitch = 0;
            if (d->mask) {
                mask = vsapi->getFrameFilter(nframemv, d->mask, frameCtx);
                maskp = vsapi->getReadPtr(mask, 0);
                mask_pitch = vsapi->getStride(mask, 0);
            }

            const VSFrame *mvn = vsapi->getFrameFilter(nframemv, d->vectors, frameCtx);
            MotionBlockPyramid vectors(mvn, 1, d->prefix, vsapi, d->geometry);

            const size_t num_blocks = (size_t)vectors.nBlkX * (size_t)vectors.nBlkY;

            std::vector<float> blockDx(num_blocks); // dx vector
            std::vector<float> blockDy(num_blocks); // dy
            std::vector<int64_t> blockSAD(num_blocks);
            std::vector<int> blockX(num_blocks); // block x position
            std::vector<int> blockY(num_blocks);
            std::vector<float> blockWeight(num_blocks);
            std::vector<float> blockWeightMask(num_blocks);

            // how many lines further down a still picture is in this field than in the previous one
            float fieldShift = 0.0f;
            if (d->fields && n > 0) {
                std::unique_ptr<const VSFrame, decltype(vsapi->freeFrame)> prev(vsapi->getFrameFilter(n - 1, d->clip, frameCtx), vsapi->freeFrame);
                fieldShift = FieldShift(dst, n, prev.get(), n - 1, d->tff_exists, d->tff, vsapi); // dst is a copy of the source frame, so it carries the same _Field
            }

            transform tr;

            float errorcur = d->error * 2;
            int accepted = 0; // blocks the result is based on
            int iter = 0; // start iteration


            // frame 0 has no motion from a previous frame, but backward vectors would give it frame 1's
            if (n > 0 && vectors.IsUsable(d->thscd1, d->thscd2)) {
                const float dPel = 1.0f / vectors.nPel; // subpixel precision value

                for (int j = 0; j < vectors.nBlkY; j++) {
                    for (int i = 0; i < vectors.nBlkX; i++) {
                        int nb = j * vectors.nBlkX + i;
                        const auto fbd = vectors.GetBlock(i, j);
                        blockDx[nb] = fbd.vector.x * dPel;
                        blockDy[nb] = fbd.vector.y * dPel;
                        blockSAD[nb] = fbd.vector.sad;
                        blockX[nb] = fbd.x + vectors.nBlkSizeX / 2;
                        blockY[nb] = fbd.y + vectors.nBlkSizeY / 2;
                        if (!d->mask)
                            blockWeightMask[nb] = 1.0f;
                        else if (blockX[nb] < d->vi->width && blockY[nb] < d->vi->height)
                            blockWeightMask[nb] = MaskWeight(maskp, mask_pitch, blockX[nb], blockY[nb], d->maskFormat);
                        else
                            blockWeightMask[nb] = 0.0f; // mostly outside the frame, where there's no mask
                        blockWeight[nb] = blockWeightMask[nb];
                    }
                }

                // without a mask the 4 outermost blocks on each side are ignored, less on small grids so at least half remain
                int ignoredBorderX = mask ? 0 : std::min(4, vectors.nBlkX / 4);
                int ignoredBorderY = mask ? 0 : std::min(4, vectors.nBlkY / 4);

                auto reject = [&](float globalDif, float zeroWeight) {
                    return RejectBadBlocks(&tr, blockDx.data(), blockDy.data(), blockSAD.data(), blockX.data(), blockY.data(), blockWeight.data(), vectors.nBlkX, vectors.nBlkY, d->wrong, globalDif, d->thscd1, zeroWeight, blockWeightMask.data(), ignoredBorderX, ignoredBorderY);
                };

                // leave out the blocks that can't be trusted whatever the global motion is
                reject(1000.0f, 1.0f);

                // Zero vectors count less, as uniform areas and overlays have them even if the camera moves. But if most of the picture
                // stands still it's more likely that only objects move, and those must not be mistaken for the camera. The weight
                // changes gradually, or the result would jump from frame to frame when the share is close to a limit. (Between
                // fields of opposite parity zero vectors aren't those of a still picture.)
                const float still = fieldShift == 0.0f ? StillShare(vectors, mvn, d->SAD, blockWeight, vsapi) : 0.0f;
                const float zerow = d->zerow + (1 - d->zerow) * std::clamp((still - 0.5f) / 0.3f, 0.0f, 1.0f);
                accepted = reject(1000.0f, zerow);

                // Zoom and rotation are only fitted to blocks that are spread over at least about an eighth of the picture's
                // size. The noise in vectors closer together adds more motion far away from them than leaving both out.
                const double minSpread = (static_cast<double>(d->vi->width) * d->vi->width + static_cast<double>(d->vi->height) * d->vi->height) / 12 / 64;

                const float errordif = 0.01f;   // error difference to terminate iterations

                // fit the global motion to the others and leave out those that differ from it, until that makes no difference
                for (; iter < 100; iter++) {
                    float errorprev = errorcur;
                    errorcur = FitTransform(&tr, blockDx.data(), blockDy.data(), blockX.data(), blockY.data(), blockWeight.data(), vectors.nBlkX, vectors.nBlkY, d->zoom, d->rot, minSpread, d->pixaspect / nFields);
                    if (((errorprev - errorcur) < errordif * 0.5f && iter > 1) || errorcur < errordif)
                        break; // check convergence, accuracy increased in v1.2.5
                    accepted = reject(errorcur * 2, zerow);
                }
            }

            // mask data has been fully consumed, release it as early as possible
            vsapi->freeFrame(mask);
            mask = nullptr;

            // we get transform (null if scenechange)

            float xcenter = (float)d->vi->width / 2;
            float ycenter = (float)d->vi->height / 2;

            MotionData m;
            m.badMotion = true; // bad until a valid transform is computed below

            // if not bad result (with every block rejected errorcur is 0 and tells nothing, and nothing real turns by 90 degrees)
            if (accepted > 0 && errorcur < d->error && tr.dxx > 0) {
                m.badMotion = false;
                // convert transform data to ordinary motion format
                if (backward) { // tr leads from frame n - 1 to n
                    transform trinv;
                    inversetransform(&tr, &trinv);
                    tr = trinv;
                }
                transform2motion(&tr, 1, xcenter, ycenter, d->pixaspect / nFields, &m.dx, &m.dy, &m.rot, &m.zoom);

                m.dy += fieldShift / (d->pixaspect / nFields); // fieldbased correction (the shift is in lines, dy isn't)
            }

            if (d->info) {
#define INFO_SIZE 128
                char info[INFO_SIZE + 1] = { 0 };

                snprintf(info, INFO_SIZE, "fn=%d iter=%d error=%.3f dx=%.2f dy=%.2f rot=%.3f zoom=%.5f bad=%d", n, iter, errorcur, m.dx, m.dy, m.rot, m.zoom, m.badMotion);
#undef INFO_SIZE

                vsapi->mapSetData(dst_props, prop_DepanAnalyse_info, info, -1, dtUtf8, maReplace);
            }

            mapSetMotion(dst_props, m, vsapi);

            return dst;
        } catch (const std::exception &e) {
            vsapi->setFilterError(("DepanAnalyse: " + std::string(e.what())).c_str(), frameCtx);
            vsapi->freeFrame(mask);
            vsapi->freeFrame(dst);
            return nullptr;
        }
    }

    return nullptr;
}

static void VS_CC depanAnalyseCreate(const VSMap *in, VSMap *out, [[maybe_unused]] void *userData, VSCore *core, const VSAPI *vsapi) noexcept {
    std::unique_ptr<DepanAnalyseData> d = std::make_unique<DepanAnalyseData>(vsapi);

    try {
        int err;

        const char *prefix = vsapi->mapGetData(in, "prefix", 0, &err);
        if (prefix)
            d->prefix = prefix;
        else
            d->prefix = DEFAULT_MVUTENSILS_PREFIX;

        d->zoom = !!vsapi->mapGetInt(in, "zoom", 0, &err);
        if (err)
            d->zoom = true;

        d->rot = !!vsapi->mapGetInt(in, "rot", 0, &err);
        if (err)
            d->rot = true;

        d->pixaspect = vsapi->mapGetFloatSaturated(in, "pixaspect", 0, &err);
        if (err)
            d->pixaspect = 1.0f;

        d->error = vsapi->mapGetFloatSaturated(in, "error", 0, &err);
        if (err)
            d->error = 15.0f;

        d->info = !!vsapi->mapGetInt(in, "info", 0, &err);

        d->wrong = vsapi->mapGetFloatSaturated(in, "wrong", 0, &err);
        if (err)
            d->wrong = 10.0f;

        d->zerow = vsapi->mapGetFloatSaturated(in, "zerow", 0, &err);
        if (err)
            d->zerow = 0.05f;

        d->thscd1 = vsapi->mapGetInt(in, "thscd1", 0, &err);
        if (err)
            d->thscd1 = MV_DEFAULT_SCD1;

        d->thscd2 = vsapi->mapGetFloatSaturated(in, "thscd2", 0, &err);
        if (err)
            d->thscd2 = MV_DEFAULT_SCD2;

        d->fields = !!vsapi->mapGetInt(in, "fields", 0, &err);

        d->tff = !!vsapi->mapGetInt(in, "tff", 0, &err);
        d->tff_exists = !err;

        if (!std::isfinite(d->pixaspect) || d->pixaspect <= 0.0f)
            throw std::runtime_error("pixaspect must be a finite positive value");

        if (!std::isfinite(d->error) || !std::isfinite(d->wrong) || !std::isfinite(d->zerow))
            throw std::runtime_error("error, wrong and zerow must be finite values");

        d->clip = vsapi->mapGetNode(in, "clip", 0, nullptr);
        d->vi = vsapi->getVideoInfo(d->clip);

        if (!vsh::isConstantVideoFormat(d->vi))
            throw std::runtime_error("clip must have constant format and dimensions");

        d->vectors = vsapi->mapGetNode(in, "vectors", 0, nullptr);

        MotionBlockPyramid vectors(d->vectors, d->prefix, vsapi);

        CheckClipLength(d->vectors, "vectors", d->vi->numFrames, "clip", vsapi);

        d->mask = vsapi->mapGetNode(in, "mask", 0, &err);

        if (d->mask) {
            const VSVideoInfo *maskvi = vsapi->getVideoInfo(d->mask);

            CheckClipLength(d->mask, "mask", d->vi->numFrames, "clip", vsapi);


            if (!vsh::isConstantVideoFormat(maskvi) ||
                maskvi->width != d->vi->width ||
                maskvi->height != d->vi->height ||
                (maskvi->format.sampleType == stInteger && maskvi->format.bitsPerSample > 16) ||
                (maskvi->format.sampleType == stFloat && maskvi->format.bitsPerSample != 32)) {
                throw std::runtime_error("mask must have constant format, the same dimensions as clip, and 8..16 bit integer or 32 bit float samples");
            }

            d->maskFormat = maskvi->format;
        }

        vectors.ScaleThSCD(d->thscd1, d->thscd2, vectors.bitsPerSample);
        d->geometry = vectors.Geometry();
        d->SAD = selectSADFunctionAnySource(vectors.nBlkSizeX, vectors.nBlkSizeY, SelectOnBitsPerSample(vectors.bitsPerSample, 8, 16, 32));

        if (abs(vectors.nDeltaFrame) != 1)
            throw std::runtime_error("vectors clip must be created with delta=1 or -1");

        if (vectors.nRealWidth != d->vi->width || vectors.nRealHeight != d->vi->height)
            throw std::runtime_error("vectors must come from a clip with the same dimensions as clip");

        d->deltaFrame = vectors.nDeltaFrame;

    } catch (const std::exception &e) {
        vsapi->mapSetError(out, ("DepanAnalyse: " + std::string(e.what())).c_str());
        return;
    }

    VSFilterDependency deps[3] = {
        {d->clip, d->fields ? rpGeneral : rpStrictSpatial},
        {d->vectors, rpGeneral},
    };
    int numDeps = 2;
    if (d->mask)
        deps[numDeps++] = { d->mask, (d->deltaFrame > 0) ? rpGeneral : rpStrictSpatial }; // optional: only a real node may be a dependency

    bool info = d->info;

    vsapi->createVideoFilter(out, "DepanAnalyse", d->vi, depanAnalyseGetFrame, filterFree<DepanAnalyseData>, fmParallel, deps, numDeps, d.get(), core);
    d.release();

    if (vsapi->mapGetError(out))
        return;

    if (info) {
        if (!invokeFrameProps(prop_DepanAnalyse_info, out, core, vsapi)) {
            vsapi->mapSetError(out, std::string("DepanAnalyse: failed to invoke text.FrameProps: ").append(vsapi->mapGetError(out)).c_str());
            return;
        }
    }
}


void depanAnalyseRegister(VSPlugin *plugin, const VSPLUGINAPI *vspapi) {
    vspapi->registerFunction("DepanAnalyse",
                 "clip:vnode;"
                 "vectors:vnode;"
                 "mask:vnode:opt;"
                 "zoom:int:opt;"
                 "rot:int:opt;"
                 "pixaspect:float:opt;"
                 "error:float:opt;"
                 "info:int:opt;"
                 "wrong:float:opt;"
                 "zerow:float:opt;"
                 "thscd1:int:opt;"
                 "thscd2:float:opt;"
                 "fields:int:opt;"
                 "tff:int:opt;"
                 "prefix:data:opt;",
                 "clip:vnode;",
                 depanAnalyseCreate, nullptr, plugin);
}
