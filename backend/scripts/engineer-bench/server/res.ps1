param([string]$tag,[string]$like='*')
$d="$(Split-Path $PSScriptRoot)\out"; [Console]::OutputEncoding=[Text.Encoding]::UTF8
Get-ChildItem "$d\$tag\*.txt","$d\$tag\results*.json" -ErrorAction SilentlyContinue | ? {$_.Name -notmatch 'err' -and $_.Name -like $like} | sort LastWriteTime | % { "-- $($_.Name) $($_.LastWriteTime.ToString('HH:mm'))"; try{ $s=[IO.File]::Open($_.FullName,'Open','Read','ReadWrite'); (New-Object IO.StreamReader($s)).ReadToEnd(); $s.Close() }catch{} }
