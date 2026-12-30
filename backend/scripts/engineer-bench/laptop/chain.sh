#!/bin/bash
S="$BENCH_TMP"
D=clevis+flange_hub+gear_hub+heat_sink+enclosure+cover_plate+boss_plate+motor_bracket+pillow_block+pocket_block
f(){ grep -a "exit\|Error\|STOP\|NOT START"; }
$S/go2.sh -tag last_drawn -code r26 -kind drawn -gb 5 -parts $D | f
$S/go2.sh -tag fair4_base -code base -kind set4b -gb 5 -parts 20+16+23+18 | f
$S/go2.sh -tag fair4_new -code r26 -kind set4n -gb 5 -parts 20+16+23+18 | f
$S/go2.sh -tag last_real -code r26 -kind set4 -gb 5 -parts 2+3+4+5+6+8+9+10+11+15+22+24+25+27+29 | f
