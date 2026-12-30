$BENCH_TMP/go.sh -tag mkd -code r11 -kind py -parts mkd.py,clevis,motor_bracket,enclosure,cover_plate,boss_plate+mkd.py,pocket_block,flange_hub,gear_hub,heat_sink,pillow_block | grep -a "exit\|saved\|Error"
for p in clevis motor_bracket enclosure cover_plate boss_plate pocket_block flange_hub gear_hub heat_sink pillow_block tless_02_ tless_24_ tless_08_ tless_15_ tless_22_ tless_10_ tless_09_ tless_06_ tless_05_ tless_03_ tless_11_ tless_04_ tless_25_ tless_27_ tless_29_; do
case $p in tless*) q="tr4.py,${p}base,read+tr4.py,${p}OD,read";; *) q="tr4.py,${p}_base,read";; esac
$BENCH_TMP/go.sh -tag cut2 -code r11 -gb 4 -kind py -parts $q | grep -a "exit\|Error"; done
