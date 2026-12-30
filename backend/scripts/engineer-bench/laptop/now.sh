S="$BENCH_TMP"; T="$BENCH_TMP"
date +%H:%M; cat $T/bv1csy51p.output; $S/dr.sh last_drawn; cat $T/b8bfumv40.output 2>/dev/null | cut -c1-90 | tail -3; $S/res.sh q_r24 '*OD*' | grep -a "^RESULT" | cut -c8-105
