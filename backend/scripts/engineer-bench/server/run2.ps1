# One test at a time, memory limited, low priority, never beside a live scan. Writes only inside engineer-dev.
param([string]$tag,[string]$kind,[string]$parts,[string]$code='',[double]$gb=0,[int]$secs=600,[int]$settle=0)
$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; [Console]::OutputEncoding=[Text.Encoding]::UTF8
if(-not $code){$code=$tag}
$b=(Split-Path (Split-Path (Split-Path (Split-Path $PSScriptRoot)))); $dev=(Split-Path $PSScriptRoot); $c="$dev\code\$code"; $w="$dev\$kind"; $o="$dev\out\$tag"
$python="$b\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force "$o",$w,"$dev\data" | Out-Null
$env:PYTHONIOENCODING='utf-8'; $env:PYTHONUTF8='1'; $env:PYTHONDONTWRITEBYTECODE='1'; $env:PYTHONPATH="$c;$c\scripts;$dev\tools"
$env:SEG_MODEL="$b\tools\seg\isnet-general-use.onnx"; $env:SAM_MODEL_DIR="$b\tools\sam"; $env:DEPTH_MODEL="$b\tools\depth\depth_anything_v2_large.onnx"; $env:DATA_DIR="$dev\data"
$env:FLORENCE_DIR="$b\tools\florence2\base"; $env:SAM2_DIR="$b\tools\sam2\large"
$env:OMP_NUM_THREADS='4'; $env:PAR_MODELS='1'; $env:BENCH_S="$secs"
function Free { (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB }
function Scan {
  foreach($f in Get-ChildItem "$b\data" -Directory){ $s="$($f.FullName)\status.json"; if(Test-Path $s){ $t=''; try{$t=[IO.File]::ReadAllText($s)}catch{}; if($t -match '"state":\s*"(queued|reconstructing|meshing|cleaning)"'){ return $true } } }
  $live=@(Get-CimInstance Win32_Process -Filter "name='python.exe'"); $own=@($live | ? {$_.CommandLine -match 'uvicorn app\.main'} | % ProcessId)
  return [bool]@($live | ? { $own -contains $_.ParentProcessId -and $_.CommandLine -notmatch 'uvicorn app\.main' }).Count
}
function Other { [bool]@(Get-CimInstance Win32_Process -Filter "name='python.exe'" | ? { $_.CommandLine -match 'videotest|cad_bench|cad_real_bench|capped\.py|pytest|engineer-dev' }).Count }
function Go($label,$argline,$need){
  $env:BENCH_GB="$need"
  if($script:turn){ sleep -m $script:turn }; $lock=$null; $said=$false; $until=(Get-Date).AddMinutes(50)
  while($true){
    if((Get-Date) -gt $until){ if($lock){$lock.Close()}; "$label NOT STARTED"; return }
    if(-not $lock){ try{ $lock=[IO.File]::Open("$dev\data\one.lock",'OpenOrCreate','ReadWrite','None') }catch{ $lock=$null; sleep -m 700; continue }; sleep -m $settle }
    if(-not ((Scan) -or (Other) -or (Free) -lt ($need+2.5))){ break }
    if(-not $said){ $said=$true; "$label waiting: scan=$(Scan) other=$(Other) free=$([math]::Round((Free),1))" }; sleep 2 }
  $p=Start-Process -PassThru -NoNewWindow -FilePath $python -ArgumentList $argline -WorkingDirectory $c -RedirectStandardOutput "$o\$label.out.txt" -RedirectStandardError "$o\$label.err.txt"
  $null=$p.Handle; try{$p.PriorityClass='BelowNormal'}catch{}; $low=99; $n=0; $peak=0
  while(-not $p.HasExited){ sleep 1; $n++; $f=Free; if($f -lt $low){$low=$f}
    if($n%2 -eq 0){ $all=@(Get-CimInstance Win32_Process -Property ProcessId,ParentProcessId,PrivatePageCount); $ids=@([int]$p.Id); do{ $m=$ids.Count; $ids=@($ids + @($all | ? { $ids -contains $_.ParentProcessId } | % { [int]$_.ProcessId }) | select -Unique) } while($ids.Count -gt $m); $u=(($all | ? { $ids -contains $_.ProcessId }) | Measure PrivatePageCount -Sum).Sum/1GB; if($u -gt $peak){$peak=$u} }
    $why= if($f -lt 2.5){'server memory low'} elseif($n%10 -eq 0 -and (Scan)){'a live scan started'} else {''}
    if($why -and -not $p.HasExited){ Stop-Process -Id $p.Id -Force; "$label STOPPED: $why" } }
  $p.WaitForExit(); $lock.Close(); $script:turn=1500
  "== $label exit $($p.ExitCode) ${n}s lowest free $([math]::Round($low,1)) peak $([math]::Round($peak,2))GB"
  Get-Content "$o\$label.out.txt" -Encoding UTF8 | select -Last 12 | % { if($_.Length -gt 1500){$_.Substring(0,1500)}else{$_} }
  if($p.ExitCode){ Get-Content "$o\$label.err.txt" -Encoding UTF8 -Tail 15 }
}
$real = $kind -match '^(real|set4)'
if($gb -eq 0){ $gb = if($real){5}else{2.5} }
foreach($n in $parts.Split('+')){
  $env:BENCH_TAG="_$n"
  if($kind -eq 'fetch'){ Go "fetch_$n" "-B -u scripts\cad_real_bench.py $dev\real fetch $n" 2.5; continue }
  if($kind -eq 'py'){ Go ($n -replace '\W','_') "-B -u $dev\tools\$($n -replace ',',' ')" $gb; continue }
  if($kind -eq 'test'){ Go ($n -replace '\W','_') "-B -m pytest -q -x -p no:cacheprovider tests\$n" $gb; continue }
  if($real){ Go $n "-B -u $dev\tools\bench4.py $w run $([int]$n)" $gb; $t='tless_{0:d2}' -f [int]$n
    foreach($q in 'sheet.jpg','ours.stl','cad\draft.json','cad\real\part.stl','cad\real\design.json','error.txt'){ if(Test-Path "$w\$t\$q"){ Copy-Item "$w\$t\$q" "$o\$($t)_$(Split-Path $q -Leaf)" } }
    if(Test-Path "$w\results_$n.json"){ Move-Item -Force "$w\results_$n.json" "$o\results_$n.json" } }
  else { Go $n "-B -u scripts\cad_bench.py $w run $n" $gb
    Get-ChildItem $w -File | ? Name -match "_$n\.(json|jpg)$" | Move-Item -Force -Destination $o }
}
'DONE'
