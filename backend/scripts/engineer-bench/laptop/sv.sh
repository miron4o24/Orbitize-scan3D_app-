for c in base r9; do echo "## 04 on a table, $c"; $BENCH_TMP/go.sh -tag t4_$c -code $c -kind real2 -parts 4 | grep -a "exit\|IoU\|Error\|STOP"; done
sv(){ $BENCH_TMP/go.sh -tag sv_$1_$2 -code r9 -gb 5 -kind py -parts sv.py,tless_$1,$2 | grep -a "exit\|STOP"; }
for p in 04 10 22 15; do echo "$p"; sv $p base.OD; sv $p O.D; done
for p in 02 03 05 06 08 09 11 24 25 27 29; do echo "$p"; sv $p base.OD; done
