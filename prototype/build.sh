#!/bin/sh
# build.sh OUT NAMESPACE LEVEL: the plugin under a namespace of its own, so that several builds can be loaded side by side.
# LEVEL: arm, 0 = baseline, 1 = AVX2, 3 = Zen 4; the flags are those of meson.build in release mode. CXX, LDX (extra linker
# flags), EXTRA (extra compiler flags) and VSINC (the directory of VapourSynth4.h) come from the environment.
# Depan is left out, so fftw is not needed.
cd "$(dirname "$0")/.." || exit 1
OUT=$1; NS=$2; LEVEL=$3
OBJ=$(mktemp -d)
V3="-march=x86-64-v3"; V4="-march=x86-64-v4"; Z4="-march=znver4 -mno-sse4a -mno-avx512bf16"
case $LEVEL in
    arm) ARCH=-DMVTOOLS_ARM; M=""; A2=""; A5="";;
    0) ARCH=-DMVTOOLS_X86; M=""; A2=$V3; A5=$V4;;
    1) ARCH=-DMVTOOLS_X86; M=$V3; A2=$V3; A5=$V4;;
    3) ARCH=-DMVTOOLS_X86; M=$Z4; A2=$Z4; A5=$Z4;;
    *) echo "unknown level $LEVEL"; exit 1;;
esac
n=0
for f in src/*.cpp; do
    b=$(basename $f .cpp)
    case $b in
        Depan*|Flow*|Compensate) continue;; # not part of the comparison
        *_AVX2) [ $LEVEL = arm ] && continue; F=$A2;;
        *_AVX512) [ $LEVEL = arm ] && continue; F="$A5 -mprefer-vector-width=512";;
        SADFunctions_Float) F="$M -ffast-math";;
        *) F=$M;;
    esac
    n=$((n + 1))
    $CXX -std=c++20 -O3 -DNDEBUG -flto -fPIC -fvisibility=hidden -fvisibility-inlines-hidden -fno-math-errno $ARCH \
        "-I$VSINC" -DVS_USE_API_42 '-DPACKAGE_VERSION="12"' "-DMVU_NAMESPACE=\"$NS\"" -DMVU_NO_DEPAN $F $EXTRA -c $f -o "$OBJ/$b.o" &
done
wait
[ "$(ls "$OBJ" | wc -l)" -eq $n ] || { echo "a file did not compile"; exit 1; }
$CXX -O3 -flto -shared -fPIC $M $LDX "$OBJ"/*.o -o "$OUT" && rm -r "$OBJ"
