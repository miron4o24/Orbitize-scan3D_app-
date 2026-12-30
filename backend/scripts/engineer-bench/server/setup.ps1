$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'
$b=(Split-Path (Split-Path (Split-Path (Split-Path $PSScriptRoot)))); $dev=(Split-Path $PSScriptRoot); $v=(Split-Path $dev)
if(Test-Path "$dev\drawn\clevis"){ 'already set up'; exit }
New-Item -Force -ItemType Directory "$dev","$dev\code","$dev\real","$dev\drawn","$dev\tools","$dev\out" | Out-Null
foreach($n in '09','25','27','29'){ $s="$v\normals\benchreal\cadg\tless_$n"; $d="$dev\real\tless_$n"; New-Item -ItemType Directory "$d\cad" | Out-Null
  Copy-Item "$s\photos" "$d\photos" -Recurse; Copy-Item "$s\truth.stl" $d; foreach($q in 'shots.json','levels'){ if(Test-Path "$s\cad\$q"){ Copy-Item "$s\cad\$q" "$d\cad\$q" -Recurse } else { "no $n $q" } } }
foreach($n in Get-ChildItem "$v\engineer-2026-12-29" -Directory | ? Name -ne 'data' | % Name){ $s="$v\engineer-2026-12-29\$n"; $d="$dev\drawn\$n"; New-Item -ItemType Directory "$d\cad" | Out-Null
  Copy-Item "$s\photos" "$d\photos" -Recurse; Copy-Item "$s\truth.stl" $d; foreach($q in 'shots.json','levels'){ if(Test-Path "$s\cad\$q"){ Copy-Item "$s\cad\$q" "$d\cad\$q" -Recurse } else { "no $n $q" } } }
Get-ChildItem "$v\cad\parts" -Directory | % Name
'--'; Get-ChildItem "$dev\*" | % FullName
