# Prefetch in the motion search: measurements

The first commit of this branch (`d3f31c7`) makes `Analyse` ask for the pixels of the block 24 places ahead, so that they are in the
cache when the search arrives. It changes `src/MotionBlockPyramid.cpp` only. This folder has the results and the script behind them,
the plugin doesn't need it.

All gains are against the parent commit `09c4fb0`, built in the same way. All pictures are 1920x1080, 4:2:0, with added noise.

## All threads, whole chain

Super + AnalyseMany with radius 2 + Degrain. Ryzen 5 9600X with 12 threads, two passes of the whole measurement:

| Block / overlap, pel | Bits | Original | Prefetch | Gain, pass 1 / 2 | Control, pass 1 / 2 |
|---|---|---:|---:|---:|---:|
| 16 / 8, pel 2 | 8 | 110.3 fps | 120.8 fps | +8.6 / +9.6 % | -2.2 / -3.7 % |
| 16 / 8, pel 2 | 16 | 76.4 fps | 84.9 fps | +11.9 / +10.0 % | -1.0 / -2.7 % |
| 32 / 16, pel 2 | 8 | 240.8 fps | 246.1 fps | +2.4 / +4.5 % | +2.5 / -3.6 % |
| 32 / 16, pel 2 | 16 | 141.4 fps | 148.7 fps | +5.3 / +4.2 % | +2.4 / +3.2 % |
| 8 / 4, pel 2 | 8 | 33.8 fps | 34.8 fps | +3.5 / +6.5 % | +0.2 / +2.4 % |
| 8 / 4, pel 2 | 16 | 25.8 fps | 28.1 fps | +6.6 / +4.2 % | -0.8 / -1.9 % |
| 16 / 8, pel 4 | 8 | 73.1 fps | 77.5 fps | +7.0 / +8.0 % | +0.7 / +0.6 % |
| 16 / 8, pel 4 | 16 | 46.6 fps | 47.6 fps | +2.5 / -1.4 % | +0.5 / +0.9 % |

The control is a second build of the original, so it shows the noise. A browser was open on this machine, more so in pass 2. The frame
rates are those of pass 1. With 16 / 8 the gain is clear, for 32 / 16 and 16 bits with pel 4 it is close to the noise.

Apple M4 with 10 threads:

| Block / overlap, pel | Bits | Original | Prefetch | Gain | Control |
|---|---|---:|---:|---:|---:|
| 16 / 8, pel 2 | 8 | 90.0 fps | 91.3 fps | +1.7 % | -0.1 % |
| 16 / 8, pel 2 | 16 | 78.4 fps | 81.5 fps | +4.0 % | -0.5 % |
| 32 / 16, pel 2 | 8 | 131.4 fps | 134.6 fps | +3.0 % | +0.8 % |
| 32 / 16, pel 2 | 16 | 104.8 fps | 111.0 fps | +5.2 % | +0.2 % |
| 8 / 4, pel 2 | 8 | 35.5 fps | 35.9 fps | +0.9 % | |
| 8 / 4, pel 2 | 16 | 35.3 fps | 35.6 fps | +0.7 % | |
| 16 / 8, pel 4 | 8 | 60.7 fps | 66.3 fps | +10.2 % | 0.0 % |
| 16 / 8, pel 4 | 16 | 39.7 fps | 44.8 fps | +14.6 % | +4.7 % |

EPYC 7543 virtual machine with 4 threads, 16 / 8, pel 2. Its times scatter by up to 6 %, the CPU cycles are steadier:

| Bits | Original | Prefetch | Gain, time | Gain, cycles | Control, cycles |
|---|---:|---:|---:|---:|---:|
| 8 | 14.3 fps | 15.2 fps | +6.7 % | +6.9 % | +0.8 % |
| 16 | 9.2 fps | 9.6 fps | +4.7 % | +9.8 % | +0.7 % |

## Fewer threads

The same chain, 16 / 8, pel 2, on the Ryzen 5 9600X (6 cores, 12 threads), pass 1 / 2:

| Threads | 8 bits | 16 bits |
|---|---:|---:|
| 1 | +21.3 / +19.9 % | +29.5 / +30.9 % |
| 6 | -4.8 / -4.9 % | +19.7 / +24.1 % |
| 12 | +8.6 / +9.6 % | +11.9 / +10.0 % |

8 bits with 6 threads is an open question: the typical run was slower in both passes, the best run was 10 and 14 % faster.

## Analyse alone

All threads, 16 / 8, pel 2:

| | 8 bits | 16 bits |
|---|---:|---:|
| Ryzen 5 9600X, 12 threads, pass 1 / 2 | +10.0 / +11.7 % | +16.1 / +9.5 % |
| Apple M4, 10 threads | +3.1 % | +6.4 % |

One thread. Time on the M4, CPU cycles on the EPYC:

| Block / overlap, pel | M4, 8 bits | M4, 16 bits | M4, float | EPYC, 8 bits | EPYC, 16 bits |
|---|---:|---:|---:|---:|---:|
| 16 / 8, pel 2 | +5 % | +10 % | +12 % | +11 % | +10 % |
| 8 / 4, pel 2 | 0 % | +4 % | +6 % | +4 % | +4 % |
| 32 / 16, pel 2 | +14 % | +13 % | +11 % | +7 % | +14 % |
| 16 / 0, pel 2 | +13 % | +14 % | +14 % | +10 % | +7 % |
| 16 / 8, pel 1 | -1 % | 0 % | +4 % | +7 % | +5 % |
| 16 / 8, pel 4 | +18 % | +16 % | +11 % | +15 % | +19 % |

## Output

Identical. 648 combinations of settings were compared on the EPYC (AVX2) and the M4, and every chain above on the M4 and on the Ryzen
(Zen 4 build).

## How it was measured

* Both builds run in turn in one process, and swap places from round to round. The gain is the median over the rounds of the time of the
  original divided by the time of the prefetch build in the same round.
* Ryzen: GCC 16.2.1, Zen 4 flags, a clip of its own. EPYC: Clang 19.1.7, AVX2. M4: Apple Clang 21. The last two used
  [this clip](https://www.pexels.com/de-de/download/video/4094956/?fps=60.0&h=720&w=1280), scaled up from 720p. So the frame rates of the
  Ryzen can't be compared with the others.
* Not built with MSVC.

[bench.py](bench.py) repeats the whole chain and `Analyse` with any number of threads. It needs builds under different namespaces, which
`prototype/build.sh` in commit `ae7bc05` of the branch `interleaved-chroma` makes: check that commit out for the original, and put
`src/MotionBlockPyramid.cpp` of this branch into it for the other one.

    python bench.py clip.mkv YUV420P8,YUV420P16 12 16/8/2 chain,analyse mvuo=original.so mvup=prefetch.so
