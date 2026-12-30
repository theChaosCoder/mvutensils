"""Several builds of the plugin in turn in one process, on 1080p pictures with added noise: fps, and the gain against the first build.

python bench.py VIDEO FORMATS THREADS CONFIGS PARTS NAMESPACE=PLUGIN NAMESPACE=PLUGIN ...
python bench.py clip.mkv YUV420P8,YUV420P16 12 16/8/2,16/8/4 chain,analyse mvuo=/path/original.so mvup=/path/prefetch.so

CONFIGS are blksize/overlap/pel. The part chain is Super, AnalyseMany with radius 2 and Degrain, analyse is Analyse alone. Give two builds:
the one in the middle of three runs under other conditions. ROUNDS, FRAMES and PAUSE (seconds before each run, for machines that get hot)
come from the environment. Needs numpy and BestSource."""
import hashlib
import os
import sys
import time

import numpy as np
import vapoursynth as vs

core = vs.core
video, formats, threads, configs, parts = sys.argv[1:6]
builds = dict(a.split("=", 1) for a in sys.argv[6:])
names = list(builds)
rounds = int(os.environ.get("ROUNDS", 7))
frames = int(os.environ.get("FRAMES", 120))
pause = float(os.environ.get("PAUSE", 0))
PICTURES = 30
for path in builds.values():
    core.std.LoadPlugin(os.path.abspath(path))
core.max_cache_size = 4000


def keep(clip):
    n = clip.num_frames + 8
    clip.std.SetVideoCache(mode=1, fixedsize=1, maxsize=n, maxhistory=n)
    for _ in clip.frames(close=True):
        pass
    return clip


def noise(n, f):
    out = f.copy()
    rng = np.random.default_rng(n)
    scale = 2 ** f.format.bits_per_sample / 256
    for p, sigma in enumerate((5, 3.2, 3.2)):
        a = np.asarray(out[p])
        a[:] = np.clip(np.rint(a + rng.normal(0, sigma * scale, a.shape)), 0, 2 ** f.format.bits_per_sample - 1)
    return out


def digest(clip):
    h = hashlib.md5()
    for f in clip.frames(close=True):
        for p in range(3):
            h.update(np.ascontiguousarray(np.asarray(f[p])))
    return h.hexdigest()


def chain(name, clip, blksize, overlap, pel):
    mvu = getattr(core, name)
    sup = mvu.Super(clip, blksize=blksize, overlap=overlap, pel=pel)
    return mvu.Degrain(clip, sup, mvu.AnalyseMany(sup, blksize=blksize, overlap=overlap, radius=2))


source = core.bs.VideoSource(video)[60:60 + PICTURES]
for fmt in formats.split(","):
    core.num_threads = os.cpu_count()
    clip = keep(core.resize.Bicubic(source, 1920, 1080, format=getattr(vs, fmt)))
    clip = keep(clip.std.ModifyFrame(clip, noise))
    for config in configs.split(","):
        conf = tuple(map(int, config.split("/")))
        for part in parts.split(","):
            for th in map(int, threads.split(",")):
                core.num_threads = os.cpu_count()
                loops = max(1, round(frames * (1 if th > 1 else 0.25) / PICTURES))
                if part == "chain":
                    same = len({digest(chain(n, clip[:12], *conf)) for n in names}) == 1
                    out = {n: chain(n, clip * loops, *conf) for n in names}
                else:
                    same = None
                    blksize, overlap, pel = conf
                    sup = keep(getattr(core, names[0]).Super(clip[:12], blksize=blksize, overlap=overlap, pel=pel)) * (loops * PICTURES // 12)
                    out = {n: getattr(core, n).Analyse(sup, blksize=blksize, overlap=overlap, delta=1) for n in names}
                for c in out.values():
                    c.std.SetVideoCache(mode=0)
                core.num_threads = th
                took = {n: [] for n in names}
                for i in range(rounds):
                    for n in names if i % 2 else names[::-1]:
                        time.sleep(pause)
                        start = time.perf_counter()
                        for _ in out[n].frames(prefetch=th, close=True):
                            pass
                        if i:  # the first round only warms up
                            took[n].append((time.perf_counter() - start) / out[n].num_frames)
                base = np.array(took[names[0]])
                line = f"{fmt:10} {config:8} {part:8} {th:2} threads  {names[0]} {1 / np.median(base):6.1f} fps"
                for n in names[1:]:
                    t = np.array(took[n])
                    line += f" | {n} {1 / np.median(t):6.1f} fps, in pairs {100 * np.median(base / t) - 100:+5.1f} %, best run {100 * base.min() / t.min() - 100:+5.1f} %"
                print(line + {True: " | same pictures", False: " | PICTURES DIFFER", None: ""}[same], flush=True)
