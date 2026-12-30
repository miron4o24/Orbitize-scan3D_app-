good=0
for p in 21 12 19 5 6 20 16; do bad=0
 for c in base r9; do echo "## part $p code $c"; o=$($BENCH_TMP/go.sh -tag fair_$c -code $c -kind real -parts $p | grep -a "exit\|IoU\|STOP\|Error\|error"); echo "$o" | cut -c1-260; echo "$o" | grep -aq '"error"\|exit [^0]\|NOT STARTED\|STOPPED\|Error' && { bad=1; break; }; done
 [ $bad = 0 ] && good=$((good+1)); [ $good = 2 ] && break
done; echo "usable $good"
