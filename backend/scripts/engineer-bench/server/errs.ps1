# errs.ps1 -tag T: silent errors and the safety check's verdict in every log of a run
param([string]$tag)
[Console]::OutputEncoding=[Text.Encoding]::UTF8
$o="$(Split-Path $PSScriptRoot)\out\$tag"
foreach($f in Get-ChildItem "$o\*.err.txt"){ $x=Get-Content $f.FullName -Encoding UTF8; if(-not $x){continue}
 $bad=@($x | ? {$_ -match '^(\w+\.)*\w*(Error|Fail|Exception)\b|paging file|bad allocation|MemoryError'} | select -Unique); $ok=@($x | ? {$_ -match "'keep'"})
 "$($f.Name -replace '\.err\.txt','') errors: $($bad.Count) $(($bad -join ' || ').Substring(0,[math]::Min(200,($bad -join ' || ').Length)))"; $ok | % { "    " + $_ } }
