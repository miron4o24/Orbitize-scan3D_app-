$v=(Split-Path (Split-Path $PSScriptRoot)); $d="$v\engineer-dev"
foreach($k in 'real','real2'){ Get-ChildItem "$d\$k" -Directory | % { "$k $($_.Name) photos=$(@(Get-ChildItem "$($_.FullName)\photos" -ErrorAction SilentlyContinue).Count) truth=$(Test-Path "$($_.FullName)\truth.stl") shots=$(Test-Path "$($_.FullName)\cad\shots.json") depth=$(@(Get-ChildItem "$($_.FullName)\cad\levels\*.npz" -ErrorAction SilentlyContinue).Count)" } }
"-- source"; Get-ChildItem "$v\cad\tless" -Directory | % Name
"-- all score files"; Get-ChildItem "$d\out" -Recurse -Filter 'results_*.json' | % { "$($_.Directory.Name)/$($_.Name)" } | sort | Out-String -Width 200
