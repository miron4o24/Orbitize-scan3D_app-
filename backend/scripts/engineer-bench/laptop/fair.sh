#!/bin/bash
# fair.sh <code> <kind> <tag> <parts two digits>: outlines photo by photo, then depth, build and score; every step its own limited process
S="$BENCH_TMP"; c=$1; k=$2; t=$3; shift 3
for p in "$@"; do
 $S/go2.sh -tag ${t}_outl -code $c -gb 5 -kind py -parts $(for i in 1 2 3 4 5 6; do printf "+outl.py,$k,tless_$p,$i"; done | cut -c2-) | grep -a "exit\|STOP\|NOT START\|^OUTL"
 $S/go2.sh -tag $t -code $c -gb 5 -kind $k -parts $((10#$p)) | grep -a "exit\|STOP\|NOT START\|^{" | cut -c1-120
done
