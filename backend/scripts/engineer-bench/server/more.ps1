$b=(Split-Path (Split-Path $PSScriptRoot)); $dev="$b\engineer-dev"
foreach($n in 'cable_clip','cap','phone_stand','thin_box'){ $s="$b\cad\parts\$n"; $d="$dev\drawn\$n"; if(Test-Path $d){continue}; New-Item -ItemType Directory "$d\cad" | Out-Null
  Copy-Item "$s\photos" "$d\photos" -Recurse; Copy-Item "$s\truth.stl" $d; foreach($q in 'shots.json','levels'){ if(Test-Path "$s\cad\$q"){ Copy-Item "$s\cad\$q" "$d\cad\$q" -Recurse } else { "no $n $q" } } }
foreach($k in 'real','drawn'){ foreach($d in Get-ChildItem "$dev\$k" -Directory){ "$($d.Name): photos $(@(Get-ChildItem "$($d.FullName)\photos").Count), depth $(@(Get-ChildItem "$($d.FullName)\cad\levels").Count), shots $(Test-Path "$($d.FullName)\cad\shots.json"), truth $(Test-Path "$($d.FullName)\truth.stl")" } }
