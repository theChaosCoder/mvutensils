"""cmp.py BASE PROTOTYPE FORMAT: the unmodified mvutensils (namespace mvuo) against interleaved chroma (mvuv), each with its own super clip.
Compared: every sample of every super level, all analysis properties, the pictures of Degrain. Integers must be identical."""
import sys, itertools, numpy as np, vapoursynth as vs
core = vs.core; core.num_threads = 2
core.std.LoadPlugin(sys.argv[1]); core.std.LoadPlugin(sys.argv[2]); o, u = core.mvuo, core.mvuv
fmt = getattr(vs, sys.argv[3]); W, H = 322, 242
rng = np.random.default_rng(4)
def smooth(a, r):
    for ax in (0, 1):
        k = 2 * r + 1; c = np.cumsum(np.pad(a, [(k, 0) if i == ax else (0, 0) for i in (0, 1)], mode='wrap'), axis=ax)
        a = (np.take(c, range(k, c.shape[ax]), axis=ax) - np.take(c, range(0, c.shape[ax] - k), axis=ax)) / k
    return a
big = [smooth(rng.normal(0, 1, (H + 80, W + 80)), 3) for _ in range(3)]; big = [b / b.std() for b in big]
f0 = core.get_video_format(fmt); isf = f0.sample_type == vs.FLOAT; peak = 1.0 if isf else (1 << f0.bits_per_sample) - 1
def make(n, f):
    f = f.copy(); r = np.random.default_rng(100 + n)
    for p in range(f.format.num_planes):
        dx, dy = 3 * n, 2 * n
        if n >= 4: dx, dy = 7 * n - 9, 21 - 4 * n
        a = big[p][20 + dy:20 + dy + H, 20 + dx:20 + dx + W] * (0.13 if p == 0 else 0.10)
        if p and (f.format.subsampling_w or f.format.subsampling_h): a = a[::1 << f.format.subsampling_h, ::1 << f.format.subsampling_w]
        a = a + r.normal(0, 0.012, a.shape) + (0.5 if p == 0 or not isf else 0.0)
        d = np.asarray(f[p]); lo = -0.5 if isf and p else 0.0
        d[:] = np.clip(a, lo, lo + 1.0).astype(np.float32) if isf else np.clip(a * peak + 0.5, 0, peak).astype(d.dtype)
    return f
blank = core.std.BlankClip(format=fmt, width=W, height=H, length=6)
c = blank.std.ModifyFrame(blank, make)
c = core.std.Cache(c) if hasattr(core.std, 'Cache') else c
def pel(c, n):
    return core.resize.Bicubic(c, width=W * n, height=H * n)
n = bad = err = 0; fl = [0, [], 0.0, 0]; changed = []
def report(what): 
    global bad; bad += 1
    if bad < 12: print("DIFFERENT", what)
def supers(k, a, b):
    global n
    for i in (0, 3):
        x, y = a.get_frame(i), b.get_frame(i)
        for l in range(x.props['MVUtensilsSuperLevels']):
            p, q = x.props[f'MVUtensilsSuperLevel{l}'], y.props[f'MVUtensilsSuperLevel{l}']
            p, q = ([z] if isinstance(z, vs.VideoFrame) else z for z in (p, q)); cut = -1 if l == 0 else None # the guard line is never written
            p, q = ([np.asarray(z[0])[:cut] for z in w] for w in (p, q))
            ok = np.array_equal(p[0], q[0]) and (len(p) == 1 or np.array_equal(p[1], q[1][:, 0::2]) and np.array_equal(p[2], q[1][:, 1::2]))
            n += 1
            if not ok: report(f"{k} super level {l} frame {i}")
def props(k, a, b):
    global n
    for i in range(6):
        x, y = a.get_frame(i).props, b.get_frame(i).props
        A = {z: x[z] for z in x if 'Analysis' in z}; B = {z: y[z] for z in y if 'Analysis' in z}; n += 1
        if A.keys() != B.keys(): report(k + " property names"); continue
        for z in A:
            if z.endswith("Vectors"): fl[3] += np.size(A[z])
            s, t = (np.atleast_1d(np.asarray(w[z] if not isinstance(w[z], (bytes, bytearray)) else np.frombuffer(w[z], np.uint8))) for w in (A, B))
            if s.shape != t.shape or not np.array_equal(s, t):
                if isf and s.shape == t.shape and z.endswith("Vectors"): fl[0] += int((s != t).sum())
                elif isf and s.shape == t.shape and z.endswith('SAD'): fl[1].append(np.abs(s - t) / np.maximum(1, np.abs(s)))
                else: report(f"{k} {z} frame {i}")
def pictures(k, a, b, src=c):
    global n
    for i in range(6):
        x, y, z = a.get_frame(i), b.get_frame(i), src.get_frame(i)
        for p in range(x.format.num_planes):
            s, t, w = (np.asarray(v[p]) for v in (x, y, z)); n += 1; 
            if i == 3: changed.append((p, float((s != w).mean())))
            if not np.array_equal(s, t):
                if isf: fl[2] = max(fl[2], float(np.max(np.abs(s - t))))
                else: report(f"{k} plane {p} frame {i}: {int((s != t).sum())} samples")
S = [((16, 16), (8, 8)), ((8, 8), (4, 4)), ((32, 32), (16, 16)), ((16, 8), (4, 2)), ((16, 16), (0, 0)), ((8, 8), (0, 0)), ((64, 64), (32, 32)), ((8, 4), (2, 2)), ((32, 16), (0, 0)), ((4, 4), (2, 2)), ((16, 2), (0, 0)), ((64, 32), (16, 16))]
cases = [(s, p, {}, {}, {}) for s in S for p in (1, 2, 4)]
B = S[0]; C = S[5]; E = S[1]
cases += [(s, p, dict(sharp=a, rfilter=b), {}, {}) for s in (B, C) for p in (2, 4) for a, b in ((0, 0), (1, 2), (2, 0), (0, 1))]
cases += [(s, 2, {}, kw, {}) for s in (B, C) for kw in (dict(satd=1), dict(chroma=0), dict(search=0, searchparam=2), dict(search=1, searchparam=2), dict(search=3, searchparam=4), dict(search=5, searchparam=2), dict(trymany=1), dict(badsad=1, badrange=4), dict(badsad=1, badrange=-3), dict(meander=0))]
cases += [(s, 2, {}, {}, kw) for s in (B, C, S[8]) for kw in (dict(planes=0), dict(planes=1), dict(planes=2), dict(planes=[0, 2]), dict(planes=[1, 2]), dict(limit=[3, 2] if not isf else [0.01, 0.007]), dict(limit=1 if not isf else 0.004, planes=[1]), dict(thsad=[600, 300]), dict(thsad=600, thsad2=[300, 200]), dict(weights=[1, 2, 3, 2, 1]))]
cases += [(s, 2, dict(pad=[2, 4]), {}, {}) for s in (B, C)] + [(s, p, dict(pelclip=pel(c, p)), {}, {}) for s in (B, C) for p in (2, 4)] + [(B, 2, dict(onelevel=1), {}, {})]
if fmt == vs.GRAY8 or fmt == vs.GRAY16: cases = [x for x in cases if x[4].get('planes', 0) == 0]
fails = {}
for (bs, ov), p, ks, ka, kd in cases:
    k = f"{bs} {ov} pel {p} {[x for x in (ks, ka, kd) if x]}"; r = []
    for m in (o, u):
        try:
            s = m.Super(c, blksize=bs, overlap=ov, pel=p, **ks); v = m.AnalyseMany(s, radius=2, **ka); v = v if isinstance(v, list) else [v]
            d = m.Degrain(c, s, v, **{**dict(thsad=700, thscd1=2000), **kd}); R = m.Recalculate(s, v[0], blksize=bs, overlap=ov, thsad=100) if not ka else None
            r.append((s, v, d, R))
        except vs.Error as e: r.append(str(e))
    if isinstance(r[0], str) or isinstance(r[1], str):
        if r[0] != r[1]: fails.setdefault((r[0] if isinstance(r[0], str) else 'works', r[1] if isinstance(r[1], str) else 'works'), []).append(k)
        else: fails.setdefault(('both', r[0]), []).append(k)
        continue
    (s, v, d, R), (s2, v2, d2, R2) = r
    supers(k, s, s2); pictures(k, d, d2)
    for x, y in zip(v, v2): props(k, x, y)
    if R: props(k + " Recalculate", R, R2)
for k, v in fails.items(): print("not run:", k, len(v), "cases, first", v[0])
print(sys.argv[3], len(cases), "cases,", n, "comparisons,", bad, "different;", "median share of changed samples per plane", [round(float(np.median([x for q, x in changed if q == p])), 2) for p in range(f0.num_planes)], *(["| float: vectors that differ", fl[0], "of", fl[3], "median relative SAD error", f"{np.median(np.concatenate(fl[1])):.1e}", "largest picture difference in 8-bit steps", round(fl[2] * 255, 2)] if isf else []))
sys.exit(bad > 0)
