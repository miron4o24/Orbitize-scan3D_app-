P=4+24+8+11+15+2+10+22+3+5+6+9+25+27+29
$BENCH_TMP/go.sh -tag ref_r9 -code r9 -kind set4 -parts $P | grep -a "exit\|Error\|STOP"
$BENCH_TMP/go.sh -tag ref_base -code base -kind set4 -parts $P | grep -a "exit\|Error\|STOP"
