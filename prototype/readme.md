# Prototype: interleaved chroma

This branch tests one idea on top of mvutensils v12 (`09c4fb0`): the super clip stores U and V in one plane as `U V U V ...`
instead of two planes. A chroma block is then fetched, compared and blended once instead of twice, with twice the width.

It is an experiment to measure the gain, not a release.

## State

| | |
|---|---|
| Converted | Super, Analyse, AnalyseMany, Recalculate, Degrain; the masks and SCDetection only read vectors; Depan is unchanged |
| Missing | Compensate, FlowInter, FlowBlur, FlowFPS and the other Flow filters. They are neither built nor registered. The Visual Studio project in `msvc/` isn't updated |
| Integer output | identical to v12, vectors and pictures: GRAY, 4:2:0, 4:2:2, 4:4:0 and 4:4:4 with 8 to 16 bits, on AVX2, AVX-512 and NEON |
| Float output | nearly identical, because sums are added in a different order: 51 of 4.3 million vectors differ in 4:2:0 |
| Super clips | two frames per level instead of three, so they can't be exchanged with those of a released version |
| Limit | 128 wide blocks with chroma that isn't subsampled horizontally (4:4:4, 4:4:0) give "unsupported block size". They would need 256 wide kernels |

## Speed

How much faster than v12, 4:2:0 footage with added noise (another clip on each machine: 1080p on the Ryzen, 720p on the M4),
Super + AnalyseMany + Degrain with radius 3, all threads:

| Bits | Block / overlap | Ryzen 5 9600X (AVX-512) | Apple M4 |
|---|---|---:|---:|
| 8 | 16 / 8 | +24.5 % | +11.0 % |
| 8 | 8 / 4 | +22.2 % | +12.1 % |
| 8 | 32 / 16 | +14.6 % | +4.3 % |
| 16 | 16 / 8 | +13.4 % | +9.8 % |
| 16 | 8 / 4 | +18.9 % | +12.1 % |
| 16 | 32 / 16 | +5.8 % | +1.2 % |

The filters on their own, one thread, Degrain with radius 2, sum = Super + 4 Analyse + Degrain:

| Ryzen 5 9600X | Super | Analyse | Degrain | Sum |
|---|---:|---:|---:|---:|
| 8 bit, 16 / 8 | +13.9 % | +12.0 % | +27.0 % | +13.7 % |
| 8 bit, 8 / 4 | +12.4 % | +14.9 % | +27.5 % | +16.2 % |
| 8 bit, 32 / 16 | +12.0 % | +13.1 % | +14.9 % | +13.2 % |
| 16 bit, 16 / 8 | +11.5 % | +11.4 % | +27.0 % | +13.0 % |
| 16 bit, 8 / 4 | +12.0 % | +21.3 % | +38.3 % | +23.1 % |
| 16 bit, 32 / 16 | +11.3 % | +2.9 % | +10.4 % | +4.0 % |
| float, 16 / 8 | +2.0 % | +5.6 % | +29.0 % | +7.6 % |
| float, 8 / 4 | +1.4 % | +27.0 % | +46.6 % | +28.9 % |
| float, 32 / 16 | +2.3 % | -3.9 % | +10.7 % | -2.3 % |

A second copy of the v12 build, measured in the same way, stayed within 2 % (Ryzen) and 1 % (M4).

## What to know about these numbers

* Noise matters. Without the added noise the gain of the sum on the M4 is about 3 points smaller, because the search then
  rejects more candidates by luma alone.
* On ARM part of the Degrain gain is the compiler. Apple clang doesn't vectorise the narrow 16 bit Degrain kernels, but does
  vectorise the wider ones that interleaved chroma uses. With equally good kernels for both layouts 16 bit Degrain gains 9 to
  13 % there, not 32 %. On x86 clang 19 vectorises both.
* Apple clang doesn't vectorise the 8 bit Degrain kernels at all, in v12 either. Copying the reference pointers to local variables in
  `Degrain_C8` is enough to change that, and makes 8 bit Degrain in v12 about 68 % faster at 16 / 8. That isn't part of this branch.
* A third to a half of the Analyse gain on the M4 comes from one kernel call instead of two. A combined U and V kernel gets
  that part with separate planes too.
* Slower than v12: Degrain when only one of U and V is processed, because both are always computed together (15 to 31 % slower
  on Zen 3; on the M4 up to 49 % in 8 bit, no loss in 16 bit), and Super with float input on the M4 (5 to 7 %).

## Build and compare

The first commit of this branch is v12 with a selectable namespace, the second one is the prototype. Build both and load them
side by side:

```sh
export CXX=clang++ LDX=-fuse-ld=lld VSINC=/path/to/vapoursynth/include   # no LDX on macOS
git worktree add ../v12 HEAD~1
../v12/prototype/build.sh $PWD/v12.so mvuo 3          # 0 = baseline, 1 = AVX2, 3 = Zen 4, arm
prototype/build.sh $PWD/interleaved.so mvuv 3

prototype/cmpall.sh python $PWD/v12.so $PWD/interleaved.so   # every sample of every filter
python prototype/benchall.py video.mkv chain YUV420P8,YUV420P16 16/8,8/4,32/16 7 \
    base=$PWD/v12.so:mvuo interleaved=$PWD/interleaved.so:mvuv
```

Linking takes minutes because of the 25 radii of Degrain. `kMaxDegrainRadius` in `src/Degrains.h` can be lowered to 3 in both trees for a
quick test, the numbers above were measured that way.

`steps` instead of `chain` measures the filters one by one. The scripts need numpy and the BestSource plugin.
