"""bench.py VIDEO PART FORMAT BLOCK/OVERLAP ROUNDS NAME=PLUGIN:NAMESPACE...
PART steps: ms per frame with one thread for Super, Analyse and Degrain (radius 2); PART chain: Super + AnalyseMany + Degrain (radius 3), all
threads. All builds are loaded into one process and take turns, so clock and temperature are the same for all; the median of the rounds counts.
Prints one JSON line: {name: [ms...]} and the md5 of Degrain's pictures."""
import sys, time, os, json, hashlib, numpy as np, vapoursynth as vs
video, part, fmt, block, rounds = sys.argv[1:6]; b, o = map(int, block.split("/")); core = vs.core
builds = {}
for a in sys.argv[6:]:
    name, rest = a.split("=", 1); path, ns = rest.rsplit(":", 1)
    if path: core.std.LoadPlugin(path)
    builds[name] = getattr(core, ns)
core.num_threads = os.cpu_count() if part == "chain" else 1; core.max_cache_size = 12000
n = int(os.environ.get("N", 48 if part == "chain" else 6))
def keep(c):
    c.std.SetVideoCache(mode=1, fixedsize=1, maxsize=n + 8, maxhistory=n + 8)
    for _ in c.frames(close=True): pass
    return c
def ms(f, frames):
    c = f(); c.std.SetVideoCache(mode=0); t = time.perf_counter()
    for _ in c.frames(close=True): pass
    return 1000 * (time.perf_counter() - t) / frames
def noise(n, f):
    g = f.copy(); r = np.random.default_rng(n); real = f.format.sample_type == vs.FLOAT; by = 1 / 255 if real else 2 ** f.format.bits_per_sample / 256
    for p in range(3):
        a = np.asarray(g[p]); x = a + r.normal(0, (5, 3.2, 3.2)[p] * by, a.shape).astype(np.float32); a[:] = x if real else np.clip(np.rint(x), 0, 2 ** f.format.bits_per_sample - 1)
    return g
src = core.bs.VideoSource(video, cachemode=2, cachepath="/tmp/mvu-video")
c = core.resize.Bicubic(src, format=getattr(vs, fmt))[80:80 + n]; c = keep(c.std.ModifyFrame(c, noise))
steps, pics = {}, {}
if part == "chain":
    x = c * int(os.environ.get("LOOPS", 3))
    def chain(m):
        s = m.Super(x, blksize=b, overlap=o); return m.Degrain(x, s, m.AnalyseMany(s, radius=3))
    for k, m in builds.items(): steps[k] = [lambda m=m: chain(m)]
else:
    for k, m in builds.items():
        s = keep(m.Super(c, blksize=b, overlap=o)); v = [keep(y) for y in m.AnalyseMany(s, radius=2)]
        steps[k] = [lambda m=m: m.Super(c, blksize=b, overlap=o), lambda m=m, s=s: m.Analyse(s, delta=1), lambda m=m, s=s, v=v: m.Degrain(c, s, v)]
        h = hashlib.md5()
        for f in m.Degrain(c, s, v).frames(close=True):
            for p in range(3): h.update(np.asarray(f[p]).tobytes())
        pics[k] = h.hexdigest()[:8]
t = {k: [[] for _ in v] for k, v in steps.items()}; names = list(steps)
for r in range(int(rounds)):
    for i in range(len(steps[names[0]])):
        for k in names[r % len(names):] + names[:r % len(names)]: t[k][i].append(ms(steps[k][i], len(x) if part == "chain" else n))
print(json.dumps(dict(part=part, fmt=fmt, block=block, ms={k: [float(np.median(y)) for y in v] for k, v in t.items()}, pics=pics)), flush=True)
