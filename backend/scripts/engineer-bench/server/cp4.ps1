$t=(Split-Path (Split-Path $PSScriptRoot))
foreach($n in '19','05','06','20','16'){ $a="$t\cad\tless\tless_$n"; $b="$t\engineer-dev\real\tless_$n"
 if(Test-Path $b){ "$n exists"; continue }
 New-Item -ItemType Directory $b | Out-Null; Copy-Item -Recurse "$a\photos" $b; Copy-Item "$a\off.json","$a\truth.stl" $b; "$n copied $((Get-ChildItem -Recurse -File $b).Count) files" }
