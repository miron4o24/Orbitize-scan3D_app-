#!/bin/bash
# tr.sh <code> <modes> <parts...>: build from saved inputs, print RESULT lines
S="$BENCH_TMP"; c=$1; m=$2; shift 2
for p in "$@"; do q=""; for k in ${m//./ }; do q="$q+tr4.py,tless_${p}_$k"; done
$S/go.sh -tag q_$c -code $c -gb 4 -kind py -parts "${q#+}" | grep -a "Error\|STOP\|NOT START"; done
$S/res.sh q_$c | grep -a "^RESULT" | sed 's/ trusted.*//' | cut -c8-
