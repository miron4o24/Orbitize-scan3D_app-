sv(){ $BENCH_TMP/go.sh -tag sv_$1_$2 -code r9 -gb 5 -kind py -parts sv.py,tless_$1,$2 | grep -a "exit\|STOP\|WAIT"; }
$BENCH_TMP/go.sh -tag whyb -code r9 -gb 5 -kind py -parts why.py,tless_04,black | grep -a exit
sv 04 base.O; sv 04 OD.D; sv 10 base.OD; sv 10 O.D
$BENCH_TMP/go.sh -tag align2 -code r9 -gb 3 -kind py -parts align.py,sv | grep -a exit
