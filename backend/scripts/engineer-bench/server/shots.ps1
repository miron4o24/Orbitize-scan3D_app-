param([string]$from,[string]$to,[string]$parts)
# copies only the finished outlines (cad/shots.json) of a part, never the depth or a result
$dev=Split-Path (Split-Path $MyInvocation.MyCommand.Path)
foreach($n in $parts.Split('+')){ $a="$dev\$from\tless_$n"; $b="$dev\$to\tless_$n"
 if(-not (Test-Path "$a\cad\shots.json")){ "$n no outlines"; continue }
 New-Item -ItemType Directory -Force "$b\cad" | Out-Null
 if(-not (Test-Path "$b\photos")){ Copy-Item "$a\truth.stl" $b; Copy-Item "$a\photos" $b -Recurse }
 Copy-Item "$a\cad\shots.json" "$b\cad\"; "$n copied, depth maps there: $(@(Get-ChildItem "$b\cad\levels" -EA 0).Count)" }
