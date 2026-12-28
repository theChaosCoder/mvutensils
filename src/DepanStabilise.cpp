#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <numbers>
#include <optional>
#include <string>
#include <vector>

#include <VapourSynth4.h>
#include <VSHelper4.h>

#include "Common.h"
#include "DepanShared.h"
#include "DepanCompensatePlane.h"

constexpr char prop_DepanStabilise_info[] = "DepanStabilise_info";


// A frame's camera motion, or its position as the sum of the motion of the frames up to it. These terms can be added,
// subtracted and averaged as they are. Chaining transforms instead lets the small rotation and zoom errors of every frame act
// on the whole distance covered so far, which shakes the picture in a long pan. In float, rounding errors do the same.
struct CameraPosition {
    double dx = 0.0;   // in pixels
    double dy = 0.0;   // in lines
    double rot = 0.0;  // in degrees
    double zoom = 0.0; // as natural logarithm
};

static CameraPosition operator+(const CameraPosition &a, const CameraPosition &b) {
    return { a.dx + b.dx, a.dy + b.dy, a.rot + b.rot, a.zoom + b.zoom };
}

static CameraPosition operator-(const CameraPosition &a, const CameraPosition &b) {
    return { a.dx - b.dx, a.dy - b.dy, a.rot - b.rot, a.zoom - b.zoom };
}


struct DepanStabiliseData {
    VSNode *clip = nullptr;
    VSNode *data = nullptr;
    float cutoff;
    float damping;
    float initzoom;
    bool addzoom;
    int prev;
    int next;
    int mirror;
    int blur;
    float dxmax;
    float dymax;
    float zoommax;
    float rotmax;
    int subpixel;
    float pixaspect;
    int fitlast;
    float tzoom;
    bool info;
    int method;
    bool fields;
    bool tff;
    bool tff_exists;

    const VSVideoInfo *vi;

    int nfields;

    std::vector<std::optional<MotionData>> motion;


    CameraPosition nonlinfactor; // how much the smoothing forces grow with the error (method 0)

    float fps;        // frame per second
    float freqnative; // native frequency

    std::vector<float> wint; // average window, by the distance in frames (method 1)
    int radius;              // the largest distance in wint
    std::vector<float> winz; // the same for the adaptive zoom
    int radiusz;

    int startframes; // over how many frames the speed is averaged that the smoothing starts with (method 0)
    bool restarts;   // whether it can start over in the middle of a scene, see StartsOver

    int before; // how many frames before and after the current one its correction depends on
    int after;

    float xcenter; // center of frame
    float ycenter;

    std::mutex motion_mutex;
    std::atomic_flag warned = ATOMIC_FLAG_INIT; // WarnIfOutOfRange fires at most once per instance

    const VSAPI *vsapi;

    DepanStabiliseData(const VSAPI *vsapi) : vsapi(vsapi) {};

    ~DepanStabiliseData() {
        vsapi->freeNode(clip);
        vsapi->freeNode(data);
    }
};


// The motion in the data clip is only limited to far more than any real motion (see mapGetMotion), so garbage in it can still
// ask for a shift by many frame widths. The compensate kernels never read outside the plane, whatever the shift is, but the
// frames are still wrong, so say so once rather than silently emitting broken output.
static void WarnIfOutOfRange(DepanStabiliseData *d, const transform &tr, int ndest, VSCore *core, const VSAPI *vsapi) {
    const float sane = (float)(d->vi->width + d->vi->height) * 8.0f;
    if (std::isfinite(tr.dxc) && std::isfinite(tr.dyc) && fabsf(tr.dxc) <= sane && fabsf(tr.dyc) <= sane)
        return;
    if (d->warned.test_and_set(std::memory_order_relaxed)) // once per filter instance
        return;

    char msg[320];
    snprintf(msg, sizeof(msg),
        "DepanStabilise: the correction of frame %d is far out of range (dx=%.4g, dy=%.4g for a %dx%d frame), "
        "the motion in the data clip is probably wrong. Affected frames are stabilised incorrectly.",
        ndest, (double)tr.dxc, (double)tr.dyc, d->vi->width, d->vi->height);
    vsapi->logMessage(mtWarning, msg, core);
}


// The last frame at most count frames after n (count can be as large as INT_MAX)
static int LastFrame(const DepanStabiliseData *d, int n, int count) {
    return n + std::min(count, d->vi->numFrames - 1 - n);
}


// The positions of the frames first to last relative to first
static std::vector<CameraPosition> CameraPath(const DepanStabiliseData *d, int first, int last) {
    std::vector<CameraPosition> path(last - first + 1);
    for (int n = first + 1; n <= last; n++) {
        const MotionData &motion = *d->motion[n];
        path[n - first] = path[n - first - 1] + CameraPosition{ motion.dx, static_cast<double>(motion.dy) * d->pixaspect / d->nfields, motion.rot, std::log(static_cast<double>(motion.zoom)) };
    }
    return path;
}


// The motion that moves a frame by move and zooms it by zoom
static MotionData Correction(const DepanStabiliseData *d, const CameraPosition &move, float zoom) {
    return { static_cast<float>(move.dx), static_cast<float>(move.dy / d->pixaspect * d->nfields), static_cast<float>(move.rot), static_cast<float>(std::exp(move.zoom) * zoom) };
}


// Soft limit v.1.8.2: the geometric mean of a value and its limit
static float SoftLimit(float value, float limit) {
    return copysignf(sqrtf(fabsf(value) * limit), value);
}


// The zoom that hides all borders exposed by the correction dif, at most initzoom
static float NeededZoom(const DepanStabiliseData *d, const MotionData &dif) {
    const float pixaspect = d->pixaspect / d->nfields;
    const float aspect = d->ycenter / (d->xcenter * pixaspect); // height of the picture relative to its width
    const float sinus = fabsf(sinf(dif.rot * std::numbers::pi_v<float> / 180));
    const float cosinus = fabsf(cosf(dif.rot * std::numbers::pi_v<float> / 180));

    // Every corner of the frame has to be taken from inside the picture
    const float zoomx = (1 - fabsf(dif.dx) / d->xcenter) / ((cosinus + sinus * aspect) * dif.zoom);
    const float zoomy = (1 - fabsf(dif.dy) * pixaspect / d->ycenter) / ((cosinus + sinus / aspect) * dif.zoom);
    return std::clamp(std::min(zoomx, zoomy), 0.0f, d->initzoom);
}


// The adaptive zoom for the frame at n of size frames, where correction(k) is how the one at k is corrected without it
template <typename F>
static float AdaptiveZoom(const DepanStabiliseData *d, int size, int n, F correction) {
    const int radiusz = d->radiusz;
    const int first = std::max(0, n - 2 * radiusz);
    const int last = std::min(size - 1, n + 2 * radiusz);

    // find the zoom that fills the borders of each frame around n
    std::vector<float> azoom(last - first + 1);
    for (int k = first; k <= last; k++)
        azoom[k - first] = NeededZoom(d, correction(k));

    // Average the strongest zoom within radiusz frames of each frame. That changes slowly and is still enough for n, as it's
    // within reach of every frame averaged here.
    float sum = 0, norm = 0;
    for (int k = std::max(first, n - radiusz); k <= std::min(last, n + radiusz); k++) {
        const auto from = azoom.begin() + (std::max(first, k - radiusz) - first);
        const auto to = azoom.begin() + (std::min(last, k + radiusz) - first);
        const float weight = d->winz[std::abs(k - n)];
        sum += *std::min_element(from, to + 1) * weight;
        norm += weight;
    }
    return sum / norm;
}


// Whether a correction (method 0) goes beyond a negative limit, at which the smoothing starts over
static bool StartsOver(const DepanStabiliseData *d, const MotionData &dif) {
    if ((d->dxmax < 0 && fabsf(dif.dx) > -d->dxmax) || (d->dymax < 0 && fabsf(dif.dy) > -d->dymax) || (d->rotmax < 0 && fabsf(dif.rot) > -d->rotmax))
        return true;
    if (d->zoommax >= 0)
        return false;
    const float zoom = d->addzoom ? dif.zoom * NeededZoom(d, dif) / d->initzoom : dif.zoom;
    return fabsf(zoom - 1) > -d->zoommax - 1;
}


// How far each frame of the path has to be moved to get to its smoothed position (method 0). base becomes the last frame up to
// the one at n where the smoothing started.
static std::vector<CameraPosition> InertialMoves(const DepanStabiliseData *d, const std::vector<CameraPosition> &path, int n, int *base) {
    const CameraPosition nonlinfactor = d->nonlinfactor;
    const double freqnative = d->freqnative;
    const double cdamp = 12.56 * d->damping / d->fps;
    const double cquad = 39.44 / (static_cast<double>(d->fps) * d->fps);
    const int size = static_cast<int>(path.size());

    std::vector<CameraPosition> smoothed(size);

    // Starts at the position of frame k with the average speed of the frames after it. Starting at rest would hold the picture
    // back in a scene where the camera already moves, until the smoothing has caught up. The zoom follows within a frame anyway.
    auto start = [&](int k) {
        smoothed[k] = path[k];
        if (const int count = std::min(d->startframes, size - 1 - k); count > 0) {
            const CameraPosition moved = path[k + count] - path[k];
            smoothed[k + 1] = path[k] + CameraPosition{ moved.dx / count, moved.dy / count, moved.rot / count, 0.0 };
        }
    };

    // The next value of a smoothed coordinate. It follows the original one like a mass on a damped spring, and both forces
    // grow with the error (nonlin) to keep corrections below dxmax etc. Stepping frame by frame is only stable while the
    // damping takes away less than twice the speed difference and the spring less than four times the distance per frame, so
    // neither grows beyond taking away all of it. Without that a single jolt, or dxmax etc. far below the actual motion,
    // made the corrections explode.
    auto smooth = [&](double CameraPosition::*coord, int k, double freq, double nonlin) {
        const double orig0 = path[k].*coord, orig1 = path[k - 1].*coord, orig2 = path[k - 2].*coord;
        const double smoothed1 = smoothed[k - 1].*coord, smoothed2 = smoothed[k - 2].*coord;
        const double damp = cdamp * freq;
        const double quad = cquad * freq * freq;

        const double distance = smoothed1 - orig1;
        const double pull = quad * distance * std::min(1 + nonlin * std::abs(distance), 1 / quad);

        // predictor:
        double speed = smoothed1 - smoothed2 - orig1 + orig2;
        const double predicted = 2 * smoothed1 - smoothed2 -
                                 damp * speed * std::min(1 + 0.5 * nonlin / freqnative * std::abs(speed), 1 / damp) - pull;
        // corrector, one iteration must be enough:
        speed = predicted - smoothed2 - orig0 + orig2; // of two frames
        return 2 * smoothed1 - smoothed2 -
               damp * 0.5 * speed * std::min(1 + 0.5 * nonlin / freqnative * 0.5 * std::abs(speed), 1 / damp) - pull;
    };

    // recurrent calculation of the smoothed path
    int started = 0;
    start(0);
    *base = 0;
    for (int k = 1; k < size; k++) {
        if (k > started + 1) { // start sets the first two
            smoothed[k].dx = smooth(&CameraPosition::dx, k, freqnative, nonlinfactor.dx);
            smoothed[k].dy = smooth(&CameraPosition::dy, k, freqnative, nonlinfactor.dy);
            // double cutoff frequency for rotation
            smoothed[k].rot = smooth(&CameraPosition::rot, k, 2 * freqnative, nonlinfactor.rot);
            // very light (2 frames interval) stabilization of zoom
            smoothed[k].zoom = 0.5 * (path[k].zoom + smoothed[k - 1].zoom);
        }
        if (StartsOver(d, Correction(d, smoothed[k] - path[k], 1.0f))) {
            started = k;
            start(k);
            if (k <= n)
                *base = k;
        }
    }

    for (int k = 0; k < size; k++)
        smoothed[k] = smoothed[k] - path[k];
    return smoothed;
}


// Limits a correction to about dxmax, dymax, rotmax and zoommax (method 0), its zoom being relative to initzoom. It doesn't go
// beyond negative limits in the first place, see StartsOver.
static void InertialLimit(const DepanStabiliseData *d, MotionData *dif) {
    // The soft limit only halves the exponent, so shifts get it twice and a hard bound after that, like in pinterf/mvtools DePan
    // (its ADD_SAFETY block, where large corrections drop back to the limit and negative ones even change sign)
    auto limitshift = [](float shift, float limit) {
        if (fabsf(shift) > limit)
            shift = SoftLimit(shift, limit);
        if (fabsf(shift) > limit)
            shift = SoftLimit(shift, limit);
        return std::clamp(shift, -1.5f * limit, 1.5f * limit);
    };
    if (d->dxmax >= 0)
        dif->dx = limitshift(dif->dx, d->dxmax);
    if (d->dymax >= 0)
        dif->dy = limitshift(dif->dy, d->dymax);
    if (d->rotmax >= 0 && fabsf(dif->rot) > d->rotmax)
        dif->rot = SoftLimit(dif->rot, d->rotmax);
    if (d->zoommax >= 0 && fabsf(dif->zoom - 1) > d->zoommax - 1)
        dif->zoom = 1 + SoftLimit(dif->zoom - 1, d->zoommax - 1);
}


// Method 0: moves the frame at n in the path to its smoothed position. base becomes the frame where the smoothing started.
static MotionData InertialCorrection(const DepanStabiliseData *d, const std::vector<CameraPosition> &path, int n, int ndest, int *base) {
    const std::vector<CameraPosition> moves = InertialMoves(d, path, n, base);

    float zoom = d->initzoom;
    if (d->addzoom) {
        zoom = AdaptiveZoom(d, static_cast<int>(path.size()), n, [&](int k) {
            MotionData dif = Correction(d, moves[k], 1.0f);
            InertialLimit(d, &dif);
            return dif;
        });
    }

    MotionData dif = Correction(d, moves[n], zoom / d->initzoom);
    InertialLimit(d, &dif);

    // fit last - decrease motion correction near end of clip - added in v.1.2.0
    const int framesleft = d->vi->numFrames - ndest - 1;
    if (framesleft < d->fitlast) {
        float endFactor = (float)framesleft / d->fitlast; // decrease factor
        dif.dx *= endFactor;
        dif.dy *= endFactor;
        dif.rot *= endFactor;
        dif.zoom = 1 + (dif.zoom - 1) * endFactor;
    }

    dif.zoom *= d->initzoom;
    return dif;
}


// How many frames before and after the one at n in the path are averaged for it (method 1): as many as the window and the
// path allow on both sides
static int AverageDistance(const DepanStabiliseData *d, const std::vector<CameraPosition> &path, int n) {
    return std::min({ d->radius, n, static_cast<int>(path.size()) - 1 - n });
}


// How far the frame at n in the path is from the average position of the frames around it
static CameraPosition MoveToAverage(const DepanStabiliseData *d, const std::vector<CameraPosition> &path, int n) {
    const int distance = AverageDistance(d, path, n);

    CameraPosition sum;
    double norm = 0, normzoom = 0;
    for (int k = -distance; k <= distance; k++) {
        const CameraPosition apart = path[n + k] - path[n];
        const double weight = d->wint[std::abs(k)];
        sum.dx += apart.dx * weight;
        sum.dy += apart.dy * weight;
        sum.rot += apart.rot * weight;
        norm += weight;
        if (std::abs(k) <= 1) { // very short interval
            sum.zoom += apart.zoom * weight;
            normzoom += weight;
        }
    }
    return { sum.dx / norm, sum.dy / norm, sum.rot / norm, sum.zoom / normzoom };
}


// Method 1: moves the frame at n in the path to the average position of the frames around it
static MotionData AverageCorrection(const DepanStabiliseData *d, const std::vector<CameraPosition> &path, int n) {
    float zoom = d->initzoom;
    if (d->addzoom) {
        zoom = AdaptiveZoom(d, static_cast<int>(path.size()), n, [&](int k) { return Correction(d, MoveToAverage(d, path, k), 1.0f); });

        // the same limit as in InertialLimit, as a single mismeasured frame can need any zoom
        const float added = 1 - zoom / d->initzoom;
        const float limit = fabsf(d->zoommax) - 1;
        if (added > limit)
            zoom = (1 - SoftLimit(added, limit)) * d->initzoom;
    }

    return Correction(d, MoveToAverage(d, path, n), zoom);
}


// Gets the motion of the frames first to last into d->motion and the pictures of the frames nprev to nnext. Returns true once
// all of it is there. Motion that's already known isn't requested again.
// A requested frame stays in memory until the current frame is done, and the data clip has full pictures too, so the motion of
// a long range is requested in batches whose frames are released as soon as it has been read.
static bool FetchFrames(DepanStabiliseData *d, int first, int last, int nprev, int nnext, int activationReason, void **frameData, VSFrameContext *frameCtx, const VSAPI *vsapi) {
    constexpr int batchsize = 64;

    if (activationReason != arInitial && activationReason != arAllFramesReady)
        return false;

    std::scoped_lock guard(d->motion_mutex);

    int next = first; // first frame whose motion hasn't been requested yet

    if (activationReason == arAllFramesReady) {
        next = static_cast<int>(reinterpret_cast<intptr_t>(frameData[1]));
        const bool done = next > last;

        for (int n = static_cast<int>(reinterpret_cast<intptr_t>(frameData[0])); n < next; n++) {
            if (!d->motion[n].has_value()) { // unless another frame needed it too and was faster
                const VSFrame *dataframe = vsapi->getFrameFilter(n, d->data, frameCtx);
                MotionData m;
                bool ok = mapGetMotion(m, vsapi->getFramePropertiesRO(dataframe), vsapi);
                vsapi->freeFrame(dataframe);
                if (!ok) {
                    vsapi->setFilterError("DepanStabilise: required frame properties not found in data clip.", frameCtx);
                    return false;
                }
                d->motion[n] = m;
            }
            if (!done) // the pictures are requested along with the last batch and may be from the same clip
                vsapi->releaseFrameEarly(d->data, n, frameCtx);
        }

        if (done)
            return true;
    }

    frameData[0] = reinterpret_cast<void *>(static_cast<intptr_t>(next));
    for (int requested = 0; next <= last && requested < batchsize; next++) {
        if (!d->motion[next].has_value()) {
            vsapi->requestFrameFilter(next, d->data, frameCtx);
            requested++;
        }
    }
    frameData[1] = reinterpret_cast<void *>(static_cast<intptr_t>(next));

    if (next > last) {
        for (int n = nprev; n <= nnext; n++)
            vsapi->requestFrameFilter(n, d->clip, frameCtx);
    }

    return false;
}


// Moves the current frame by the stabilising transform; borders still not filled from neighbour frames are mirrored
// and filled.
static void compensateFrame(const VSFrame *src, VSFrame *dst, DepanStabiliseData *d, int notfilled, const transform *trdif, int *work2width4356, const VSAPI *vsapi) {
    compensate_frame(src, dst, d->vi->format, *trdif, d->subpixel, d->mirror * notfilled, d->blur, notfilled != 0, work2width4356, vsapi);
}


// Fills the exposed borders of dst, which is frame ndest, from clip frame n, which tr moves into place
static void fillBorder(VSFrame *dst, DepanStabiliseData *d, int ndest, int n, transform tr, int mirror, bool fill, int *work2width4356, VSFrameContext *frameCtx, const VSAPI *vsapi) {
    std::unique_ptr<const VSFrame, decltype(vsapi->freeFrame)> src(vsapi->getFrameFilter(n, d->clip, frameCtx), vsapi->freeFrame);

    float fieldShift = 0.0f;
    if (d->fields) {
        // the motion data doesn't include the half line between fields of opposite parity, so add it back
        fieldShift = FieldShift(src.get(), n, dst, ndest, d->tff_exists, d->tff, vsapi);
        tr.dyc += fieldShift;
    }

    compensate_frame(src.get(), dst, d->vi->format, tr, 0, mirror, d->blur, fill, work2width4356, vsapi, fieldShift);
}


static void fillBorderPrev(VSFrame *dst, DepanStabiliseData *d, int nbase, int ndest, const transform *trdif, int *work2width4356, int *notfilled, VSFrameContext *frameCtx, const VSAPI *vsapi) {
    int nprev = ndest - d->prev; // get prev frame number
    if (nprev < nbase)
        nprev = nbase; //  prev distance not exceed base

    int nprevbest = nprev;
    float dabsmin = 10000;

    transform tr = *trdif; // luma transform
    // The transform moving nprevbest into place. Without a qualifying frame nprevbest stays nprev, the frame tr ends
    // up accumulated to.
    std::optional<transform> trbest;

    for (int n = ndest - 1; n >= nprev; n--) { // summary inverse transform
        transform trcur;
        motion2transform(d->motion[n + 1]->dx, d->motion[n + 1]->dy, d->motion[n + 1]->rot, d->motion[n + 1]->zoom, d->pixaspect / d->nfields, d->xcenter, d->ycenter, 1, 1.0f, &trcur);
        sumtransform(&tr, &trcur, &tr);
        float dxt1, dyt1, rott1, zoomt1;
        transform2motion(&tr, 1, d->xcenter, d->ycenter, d->pixaspect / d->nfields, &dxt1, &dyt1, &rott1, &zoomt1);
        if ((fabsf(dxt1) + fabsf(dyt1) + ndest - n) < dabsmin) { // most centered and nearest
            dabsmin = fabsf(dxt1) + fabsf(dyt1) + ndest - n;
            nprevbest = n;
            trbest = tr;
        }
    }

    fillBorder(dst, d, ndest, nprevbest, trbest.value_or(tr), d->mirror, true, work2width4356, frameCtx, vsapi);

    *notfilled = 0; // mark as FILLED
}


static void fillBorderNext(VSFrame *dst, DepanStabiliseData *d, int ndest, const transform *trdif, int *work2width4356, int *notfilled, VSFrameContext *frameCtx, const VSAPI *vsapi) {
    const int nnext = LastFrame(d, ndest, d->next);
    int nnextbest = nnext;
    float dabsmin = 1000;

    transform tr = *trdif; // luma transform for current frame
    // The transform moving nnextbest into place. Without a qualifying frame nnextbest stays nnext, the frame tr ends
    // up accumulated to.
    std::optional<transform> trbest;

    for (int n = ndest + 1; n <= nnext; n++) {
        if (!d->motion[n]->badMotion) { //if good
            transform trcur, trinv;
            motion2transform(d->motion[n]->dx, d->motion[n]->dy, d->motion[n]->rot, d->motion[n]->zoom, d->pixaspect / d->nfields, d->xcenter, d->ycenter, 1, 1.0f, &trcur);
            inversetransform(&trcur, &trinv);
            // tr leads from the output to frame n - 1 and trinv from frame n - 1 to frame n, so trinv applies last
            // (the other order only works for pure shifts, which commute)
            sumtransform(&tr, &trinv, &tr);
            float dxt1, dyt1, rott1, zoomt1;
            transform2motion(&tr, 1, d->xcenter, d->ycenter, d->pixaspect / d->nfields, &dxt1, &dyt1, &rott1, &zoomt1);
            if ((fabsf(dxt1) + fabsf(dyt1) + n - ndest) < dabsmin) { // most centered and nearest
                dabsmin = fabsf(dxt1) + fabsf(dyt1) + n - ndest;
                nnextbest = n;
                trbest = tr;
            }
        } else { // bad
            if (!trbest) {
                nnextbest = n - 1; // limit fill frame to last good
                trbest = tr;       // accumulated up to n - 1
            }
            break;
        }
    }

    fillBorder(dst, d, ndest, nnextbest, trbest.value_or(tr), d->mirror * *notfilled, *notfilled != 0, work2width4356, frameCtx, vsapi);

    *notfilled = 0; // mark as filled
}


// show text info on frame image
static void attachInfo(VSFrame *dst, int nbase, int ndest, const MotionData &dif, const VSAPI *vsapi) {
#define INFO_SIZE 128
    char info[INFO_SIZE + 1] = { 0 };

    snprintf(info, INFO_SIZE, "frame=%d %s=%d dx=%.2f dy=%.2f rot=%.3f zoom=%.5f", ndest, nbase == ndest ? "BASE!" : "base ", nbase, dif.dx, dif.dy, dif.rot, dif.zoom);
#undef INFO_SIZE

    VSMap *dst_props = vsapi->getFramePropertiesRW(dst);
    vsapi->mapSetData(dst_props, prop_DepanStabilise_info, info, -1, dtUtf8, maReplace);
}


static const VSFrame *VS_CC depanStabiliseGetFrame(int ndest, int activationReason, void *instanceData, void **frameData, VSFrameContext *frameCtx, VSCore *core, const VSAPI *vsapi) noexcept {
    DepanStabiliseData *d = reinterpret_cast<DepanStabiliseData *>(instanceData);

    // With negative limits the smoothing can start over at any frame, and where it does depends on where it started before. So the
    // first frame only changes every d->before frames then, or neighbouring frames could end up with different starts.
    int nfirst = std::max(0, d->restarts ? (ndest / d->before - 1) * d->before : ndest - d->before);
    int nlast = LastFrame(d, ndest, d->after);
    const int nprev = std::max({ 0, ndest - d->prev, d->method == 0 ? nfirst : ndest - d->radius });
    const int nnext = LastFrame(d, ndest, d->next);

    if (FetchFrames(d, nfirst, std::max(nlast, nnext), nprev, nnext, activationReason, frameData, frameCtx, vsapi)) {
        // stay within the scene
        for (int n = ndest; n > nfirst; n--) {
            if (d->motion[n]->badMotion)
                nfirst = n; // bad frame becomes the lower bound (excluded by the nfirst+1 loop start)
        }
        for (int n = ndest + 1; n <= nlast; n++) {
            if (d->motion[n]->badMotion)
                nlast = n - 1;
        }


        const VSFrame *src = nullptr;
        VSFrame *dst = nullptr;

        try {
            const std::vector<CameraPosition> path = CameraPath(d, nfirst, nlast);
            const int n = ndest - nfirst;

            int nbase; // first frame the correction is based on
            MotionData dif;
            if (d->method == 0) {
                int base;
                dif = InertialCorrection(d, path, n, ndest, &base);
                nbase = nfirst + base;
            } else {
                nbase = ndest - AverageDistance(d, path, n);
                dif = AverageCorrection(d, path, n);
            }

            transform trdif;
            motion2transform(dif.dx, dif.dy, dif.rot, dif.zoom, d->pixaspect / d->nfields, d->xcenter, d->ycenter, 1, 1.0f, &trdif);

            // ---------------------------------------------------------------------------
            WarnIfOutOfRange(d, trdif, ndest, core, vsapi);

            src = vsapi->getFrameFilter(ndest, d->clip, frameCtx);
            dst = vsapi->newVideoFrame(&d->vi->format, d->vi->width, d->vi->height, src, core);

            //--------------------------------------------------------------------------
            // Ready to make motion stabilization,

            std::vector<int> work2width4356(2 * d->vi->width + 4356); // work

            // --------------------------------------------------------------------
            // use some previous frame to fill borders
            int notfilled = 1; // init as not filled (borders by neighbor frames)

            if (d->prev > 0)
                fillBorderPrev(dst, d, nbase, ndest, &trdif, work2width4356.data(), &notfilled, frameCtx, vsapi);

            // use next frame to fill borders
            if (d->next > 0)
                fillBorderNext(dst, d, ndest, &trdif, work2width4356.data(), &notfilled, frameCtx, vsapi);

            compensateFrame(src, dst, d, notfilled, &trdif, work2width4356.data(), vsapi);

            vsapi->freeFrame(src);
            src = nullptr;

            if (d->info)
                attachInfo(dst, nbase, ndest, dif, vsapi);

            return dst;
        } catch (const std::exception &e) {
            vsapi->setFilterError(("DepanStabilise: " + std::string(e.what())).c_str(), frameCtx);
            vsapi->freeFrame(src);
            vsapi->freeFrame(dst);
            return nullptr;
        }
    }

    return nullptr;
}


// The weights of a cosine window that falls from 1 to 0 at size frames. No more of them than the clip has frames are ever used,
// and size can be infinite.
static std::vector<float> CosineWindow(float size, int numFrames) {
    constexpr float PI = std::numbers::pi_v<float>;
    std::vector<float> window(static_cast<size_t>(std::min<double>(size, numFrames)) + 1);
    for (size_t i = 0; i < window.size(); i++)
        window[i] = i < size ? cosf(i * 0.5f * PI / size) : 0.0f;
    return window;
}


static void VS_CC depanStabiliseCreate(const VSMap *in, VSMap *out, [[maybe_unused]] void *userData, VSCore *core, const VSAPI *vsapi) noexcept {
    std::unique_ptr<DepanStabiliseData> d = std::make_unique<DepanStabiliseData>(vsapi);

    int err;

    d->cutoff = vsapi->mapGetFloatSaturated(in, "cutoff", 0, &err);
    if (err)
        d->cutoff = 1.0f;

    d->damping = vsapi->mapGetFloatSaturated(in, "damping", 0, &err);
    if (err)
        d->damping = 0.9f;

    d->initzoom = vsapi->mapGetFloatSaturated(in, "initzoom", 0, &err);
    if (err)
        d->initzoom = 1.0f;

    d->addzoom = !!vsapi->mapGetInt(in, "addzoom", 0, &err);

    d->prev = vsapi->mapGetIntSaturated(in, "prev", 0, &err);

    d->next = vsapi->mapGetIntSaturated(in, "next", 0, &err);

    d->mirror = vsapi->mapGetIntSaturated(in, "mirror", 0, &err);

    d->blur = vsapi->mapGetIntSaturated(in, "blur", 0, &err);

    d->dxmax = vsapi->mapGetFloatSaturated(in, "dxmax", 0, &err);
    if (err)
        d->dxmax = 60.0f;

    d->dymax = vsapi->mapGetFloatSaturated(in, "dymax", 0, &err);
    if (err)
        d->dymax = 30.0f;

    d->zoommax = vsapi->mapGetFloatSaturated(in, "zoommax", 0, &err);
    if (err)
        d->zoommax = 1.05f;

    d->rotmax = vsapi->mapGetFloatSaturated(in, "rotmax", 0, &err);
    if (err)
        d->rotmax = 1.0f;

    d->subpixel = vsapi->mapGetIntSaturated(in, "subpixel", 0, &err);
    if (err)
        d->subpixel = 2;

    d->pixaspect = vsapi->mapGetFloatSaturated(in, "pixaspect", 0, &err);
    if (err)
        d->pixaspect = 1.0f;

    d->fitlast = vsapi->mapGetIntSaturated(in, "fitlast", 0, &err);

    d->tzoom = vsapi->mapGetFloatSaturated(in, "tzoom", 0, &err);
    if (err)
        d->tzoom = 3.0f;

    d->info = !!vsapi->mapGetInt(in, "info", 0, &err);

    d->method = vsapi->mapGetIntSaturated(in, "method", 0, &err);

    d->fields = !!vsapi->mapGetInt(in, "fields", 0, &err);

    d->tff = !!vsapi->mapGetInt(in, "tff", 0, &err);
    d->tff_exists = !err;


    try {
        // sanity checks
        if (!std::isfinite(d->cutoff) || d->cutoff <= 0.0f)
            throw std::runtime_error("cutoff must be a finite value greater than 0");

        if (d->prev < 0)
            throw std::runtime_error("prev must not be negative");

        if (d->next < 0)
            throw std::runtime_error("next must not be negative");

        if (d->subpixel < 0 || d->subpixel > 2)
            throw std::runtime_error("subpixel must be between 0 and 2 (inclusive)");

        if (!std::isfinite(d->pixaspect) || d->pixaspect <= 0.0f)
            throw std::runtime_error("pixaspect must be a finite value greater than 0");

        if (!std::isfinite(d->damping) || d->damping < 0.0f)
            throw std::runtime_error("damping must be a finite non-negative value");

        if (!std::isfinite(d->initzoom) || d->initzoom <= 0.0f)
            throw std::runtime_error("initzoom must be a finite value greater than 0");

        if (!std::isfinite(d->dxmax) || !std::isfinite(d->dymax) || !std::isfinite(d->zoommax) || !std::isfinite(d->rotmax))
            throw std::runtime_error("dxmax, dymax, zoommax and rotmax must be finite values");

        if (!std::isfinite(d->tzoom) || d->tzoom < 0.0f)
            throw std::runtime_error("tzoom must be a finite non-negative value");

        if (d->mirror < 0 || d->mirror > 15)
            throw std::runtime_error("mirror must be between 0 and 15 (inclusive)");

        if (d->blur < 0)
            throw std::runtime_error("blur must not be negative");

        if (d->method < 0 || d->method > 1)
            throw std::runtime_error("method must be between 0 and 1 (inclusive)");


        d->clip = vsapi->mapGetNode(in, "clip", 0, nullptr);
        d->vi = vsapi->getVideoInfo(d->clip);

        if (!vsh::isConstantVideoFormat(d->vi) ||
            (d->vi->format.colorFamily != cfYUV && d->vi->format.colorFamily != cfGray) ||
            (d->vi->format.sampleType == stInteger && d->vi->format.bitsPerSample > 16) ||
            (d->vi->format.sampleType == stFloat && d->vi->format.bitsPerSample != 32) ||
            d->vi->format.subSamplingW > 1 ||
            d->vi->format.subSamplingH > 1 ||
            (d->vi->format.subSamplingW == 0 && d->vi->format.subSamplingH == 1))
            throw std::runtime_error("clip must have constant format and dimensions, 8..16 bit integer or 32 bit float samples, and it must be Gray, 420, 422, or 444, and not RGB");

        if (d->vi->fpsNum == 0 || d->vi->fpsDen == 0)
            throw std::runtime_error("clip must have known frame rate");

        // tzoom is in seconds and the adaptive zoom is smoothed over fps * tzoom / 4 frames. It's a float, so 4 / fps can end up
        // slightly too low.
        if (d->addzoom && !(static_cast<double>(d->tzoom) * d->vi->fpsNum / d->vi->fpsDen >= 3.9999))
            throw std::runtime_error("with addzoom, tzoom must be at least 4 / fps seconds, so the zoom is smoothed over at least one frame");

        d->data = vsapi->mapGetNode(in, "data", 0, nullptr);

        CheckClipLength(d->data, "data", d->vi->numFrames, "clip", vsapi);

        if (d->addzoom)
            d->initzoom = std::max(d->initzoom, 1.0f); // the adaptive zoom never decreases the image size

        // relative to initzoom, 1 means no zoom at all
        d->zoommax = d->zoommax >= 0 ? std::max(d->zoommax, 1.0f) : -std::max(-d->zoommax, 1.0f);
        d->restarts = d->method == 0 && (d->dxmax < 0 || d->dymax < 0 || d->rotmax < 0 || d->zoommax < 0);

        // correction for fieldbased
        if (d->fields)
            d->nfields = 2;
        else
            d->nfields = 1;


        d->motion.resize(d->vi->numFrames);

        // frames per secomd
        d->fps = (float)d->vi->fpsNum / d->vi->fpsDen;

        // FIXME, investigate the window size more, maybe max isn't the right solution here
        const float wintsize = std::max(1.0f, std::floor(d->fps / (4 * d->cutoff)));
        d->wint = CosineWindow(wintsize, d->vi->numFrames);
        d->radius = static_cast<int>(d->wint.size()) - 1;

        // at least one frame even when float rounding puts fps * tzoom just under 4 (tzoom is unused without addzoom)
        d->winz = CosineWindow(std::max(1.0f, std::floor(d->fps * d->tzoom / 4)), d->vi->numFrames);
        d->radiusz = static_cast<int>(d->winz.size()) - 1;
    } catch (const std::exception &e) {
        vsapi->mapSetError(out, ("DepanStabilise: " + std::string(e.what())).c_str());
        return;
    }

    // frame 0 is a forced scene start: present (known) and bad; the rest stay nullopt (not fetched)
    d->motion[0] = MotionData{ 0.0f, 0.0f, 0.0f, 1.0f, true };


    // prepare coefficients for inertial motion smoothing filter

    //  relative frequency lambda at half height of response
    float lambda = sqrtf(1 + 6 * d->damping * d->damping + sqrtf((1 + 6 * d->damping * d->damping) * (1 + 6 * d->damping * d->damping) + 3));
    // native oscillation frequency
    d->freqnative = d->cutoff / lambda;

    d->startframes = static_cast<int>(std::clamp<double>(d->fps / (2 * d->cutoff), 1, d->vi->numFrames));

    double before, after;
    if (d->method == 0) {
        // Inertial smoothing starts from the unsmoothed position, so it has to start early enough to have forgotten it by the
        // current frame. Otherwise the picture shakes a little, as the start moves along with the frames. It decays to 1/e in
        // 1 / decay seconds, and ten times that leaves next to nothing at the default cutoff. It takes longer the lower the
        // cutoff is, because of the growing damping (see InertialMoves). At a high cutoff or a low frame rate the forces
        // allowed per frame limit how fast it can get, and it needs about 30 frames.
        const float damping = d->damping;
        const float decay = 2 * std::numbers::pi_v<float> * d->freqnative * (damping > 1 ? 1 / (damping + sqrtf(damping * damping - 1)) : damping);
        before = std::max(30.0f, std::ceil((8 + 2 / d->cutoff) * d->fps / decay));
        after = d->startframes;
    } else {
        before = after = d->radius;
    }
    if (d->addzoom) { // the zoom depends on the correction of frames up to two radiusz away
        before += 2.0 * d->radiusz;
        after += 2.0 * d->radiusz;
    }
    d->before = static_cast<int>(std::min<double>(before, d->vi->numFrames));
    d->after = static_cast<int>(std::min<double>(after, d->vi->numFrames));

    // approximate factor values for nonlinear members as half of max
    auto nonlin = [](float max) { return max != 0.0f ? 5.0 / fabsf(max) : 0.0; };
    d->nonlinfactor.dx = nonlin(d->dxmax);
    d->nonlinfactor.dy = nonlin(d->dymax);
    d->nonlinfactor.rot = nonlin(d->rotmax) * std::numbers::pi / 180; // the original DePan applied it to radians, so it hardly matters


    d->initzoom = 1 / d->initzoom;

    d->xcenter = d->vi->width / 2.0f; // center of frame
    d->ycenter = d->vi->height / 2.0f;


    VSFilterDependency deps[2] = {
        {d->clip, rpGeneral},
        {d->data, rpGeneral},
    };

    bool info = d->info;

    vsapi->createVideoFilter(out, "DepanStabilise", d->vi, depanStabiliseGetFrame, filterFree<DepanStabiliseData>, fmParallel, deps, ARRAY_SIZE(deps), d.get(), core);
    d.release();

    if (vsapi->mapGetError(out))
        return;

    if (info) {
        if (!invokeFrameProps(prop_DepanStabilise_info, out, core, vsapi)) {
            vsapi->mapSetError(out, std::string("DepanStabilise: failed to invoke text.FrameProps: ").append(vsapi->mapGetError(out)).c_str());
            return;
        }
    }
}


void depanStabiliseRegister(VSPlugin *plugin, const VSPLUGINAPI *vspapi) {
    vspapi->registerFunction("DepanStabilise",
                 "clip:vnode;"
                 "data:vnode;"
                 "cutoff:float:opt;"
                 "damping:float:opt;"
                 "initzoom:float:opt;"
                 "addzoom:int:opt;"
                 "prev:int:opt;"
                 "next:int:opt;"
                 "mirror:int:opt;"
                 "blur:int:opt;"
                 "dxmax:float:opt;"
                 "dymax:float:opt;"
                 "zoommax:float:opt;"
                 "rotmax:float:opt;"
                 "subpixel:int:opt;"
                 "pixaspect:float:opt;"
                 "fitlast:int:opt;"
                 "tzoom:float:opt;"
                 "info:int:opt;"
                 "method:int:opt;"
                 "fields:int:opt;"
                 "tff:int:opt;",
                 "clip:vnode;",
                 depanStabiliseCreate, nullptr, plugin);
}
