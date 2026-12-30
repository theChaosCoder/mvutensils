#!/bin/bash
# cmpall.sh PYTHON BASE PROTOTYPE [FORMATS]
H=$(cd "$(dirname "$0")" && pwd); T=$(mktemp -d)
F=${4:-YUV420P8 YUV420P10 YUV420P16 YUV420PS YUV422P8 YUV422P16 YUV440P8 YUV440P16 YUV444P8 YUV444P16 YUV444PS GRAY8}
n=0
for f in $F; do $1 "$H/cmp.py" "$2" "$3" $f > "$T/$f" 2>&1 & n=$((n + 1)); [ $((n % ${JOBS:-6})) = 0 ] && wait; done; wait
for f in $F; do tail -n 14 $T/$f | cut -c1-400; done; rm -r $T
