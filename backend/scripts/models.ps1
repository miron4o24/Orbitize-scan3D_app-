# Downloads the AI models into tools\ if they are missing or damaged. Dot-sourced by setup-windows.ps1 and
# install-task.ps1, so updating the backend also fetches models that a newer version needs.
$ProgressPreference = 'SilentlyContinue' # the progress bar makes Invoke-WebRequest ~10x slower
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$SEG_URL = 'https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx'
$SEG_SHA256 = '60920E99C45464F2BA57BEE2AD08C919A52BBF852739E96947FBB4358C0D964A'
$DEPTH_URL = 'https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx'
$DEPTH_SHA256 = 'AFB6A5C28F3B6BF1618C6E43F02073EF9DFDC70E937502D51603E57B0A1DF10C'
$DEPTH_BASE_URL = 'https://huggingface.co/onnx-community/depth-anything-v2-base/resolve/main/onnx/model.onnx'
$DEPTH_BASE_SHA256 = 'DAB40F67D5EAD5E0ED52ACFAE41A717A708B02BC57F6CB761C5DE828F26A7289'
$DEPTH_LARGE_URL = 'https://huggingface.co/onnx-community/depth-anything-v2-large/resolve/main/onnx/model.onnx'
$DEPTH_LARGE_SHA256 = 'A93AA89B5E92E30E0AFBE0F7C3EC692B35CFCA791AE9004A190FB0CA2010E905'
$SAM_BASE = 'https://huggingface.co/Acly/MobileSAM/resolve/0d3b403339b4674a82493d5e97964dd78089ddc8'
$SAM_ENCODER_SHA256 = '580F5FB648EA1062C0AABC26217AED56921985F03F0CBBD852BBA81D760CC749'
$SAM_DECODER_SHA256 = '8976B90A87BA50A6A72217A5FF994F7D25CE16F2229FCC1ED259E1294C622FFE'
# The AI model's fallback from one frame (app/single3d.py): TripoSR's weights and code, pinned.
$TRIPOSR_BASE = 'https://huggingface.co/stabilityai/TripoSR/resolve/5b521936b01fbe1890f6f9baed0254ab6351c04a'
$TRIPOSR_CKPT_SHA256 = '429E2C6B22A0923967459DE24D67F05962B235F79CDE6B032AA7ED2FFCD970EE'
$TRIPOSR_CONFIG_SHA256 = '74CA708CE086BF68E97709EA6B3D91F14717921C04691E84043F0EB8FCC68E62'
$TRIPOSR_COMMIT = '107cefdc244c39106fa830359024f6a2f1c78871'
# The video scan's depth from many frames at once (app/multiview.py): Depth Anything 3 Base, code and weights Apache-2.0.
$DA3_COMMIT = '3d835ec1a5802d64a8b8b15f817a1ab54809bfe4'
$DA3_BASE = 'https://huggingface.co/depth-anything/DA3-BASE/resolve/f4a6c9b3c95e41c82048423d3493a81ec3fa810e'
$DA3_CONFIG_SHA256 = '5E34115EBC17BD2D8D43033C5F72E9446AC8833FD61D3FA160B7E67E0BB5B7B5'
$DA3_WEIGHTS_SHA256 = 'E01067DC1659613083D9145A9A2547CCDBE6CCBBF83C4FE7B3E8A4E2BDAE78B5'
# Engineering mode (app/cad/locate.py): Florence-2 base (MIT) finds which thing in the photo is the part, SAM 2.1 large
# (Apache-2.0) cuts it out. Pinned revisions; file name -> SHA-256.
$FLORENCE_BASE = 'https://huggingface.co/florence-community/Florence-2-base/resolve/00921df66db728a9ceb750f5eca43e5c203a2051'
$FLORENCE_FILES = [ordered]@{
  'added_tokens.json' = '1D75DEDA84DFA81FB6C09301F3FED00F9695059568BBB1403A6BF299CD84FC37'
  'config.json' = '2A4DFE9885D183DA121F239ADA734BD700EE6908B650A7A25AB32EB104FE1D7A'
  'generation_config.json' = '0251459C49CC358AC033B5D4B8569E61AC22BDE5D76BE404B97A44CFB33FB12E'
  'merges.txt' = '1CE1664773C50F3E0CC8842619A93EDC4624525B728B188A9E0BE33B7726ADC5'
  'model.safetensors' = '62F3E696DA74F8869A68DDB529A9B3E14EB25B21C592CB3DEA6179BF944DF6A0'
  'preprocessor_config.json' = '1396EC5A0A7ADFE1C04FB777B09E8BA753BE6DBB5868212AB3C3EF39D91FE031'
  'processor_config.json' = 'CD0E3BF41A39B1276503FBD273BC03B9AFC70D7A15EA681A92A1B4B77F858EE6'
  'special_tokens_map.json' = '72FF172DC769BC1551B1B4211628CE3271643BC60379E4DA45D85A9BE9332C39'
  'tokenizer.json' = '3AD7001F773409ABE6BBA33EAC92662611A73D72F459BDA2F00D2A221DD31CE4'
  'tokenizer_config.json' = 'CB5F80BD9AFA767BB1BB798EE5F0A79EAE45239B8E72506166B4218175A16723'
  'vocab.json' = 'ED19656EA1707DF69134C4AF35C8CEDA2CC9860BF2C3495026153A133670AB5E'
}
$SAM2_BASE = 'https://huggingface.co/facebook/sam2.1-hiera-large/resolve/665f8e2ad61cf5f53d65644ff27c8ee525124610'
$SAM2_FILES = [ordered]@{
  'config.json' = '00446988CF4D617118D2D347EABE2C46AEBED744628FACDD540508BE30B69EC3'
  'model.safetensors' = 'DC407DCE21301FD94ABB395C5099B4F2C455FDC8A8F261AC3D0EA6D4CD197230'
  'preprocessor_config.json' = '6EBF229EE259368CE4A8D4F2FE893A72B053023710853E257253939E601F583D'
  'processor_config.json' = 'F8A68E865CFAD115C1C2763F3D93ECA7B1C622DA06DA2A9273EB437FB2389B6D'
  'video_preprocessor_config.json' = '9FCCFE5F464EC38C2F236D0E6A68E95511C80C22132FC2FA4B9F7B65F24FAD95'
}
$modelDir = Join-Path (Split-Path $PSScriptRoot -Parent) 'tools'

function Install-TripoSRCode {
  $code = Join-Path $modelDir 'triposr\code'
  $mark = Join-Path $code "commit-$TRIPOSR_COMMIT"
  if (Test-Path $mark) { Write-Host 'Already installed'; return }
  $zip = Join-Path $modelDir 'triposr\code.zip'
  New-Item -ItemType Directory -Force (Split-Path $zip) | Out-Null
  Write-Host "Downloading TripoSR code ($TRIPOSR_COMMIT)"
  Invoke-WebRequest "https://github.com/VAST-AI-Research/TripoSR/archive/$TRIPOSR_COMMIT.zip" -OutFile $zip -UseBasicParsing
  $tmp = Join-Path $modelDir 'triposr\code.tmp'
  Remove-Item $tmp, $code -Recurse -Force -ErrorAction SilentlyContinue
  Expand-Archive $zip $tmp -Force
  Move-Item (Join-Path $tmp "TripoSR-$TRIPOSR_COMMIT") $code
  Remove-Item $tmp, $zip -Recurse -Force
  if (-not (Test-Path (Join-Path $code 'tsr\system.py'))) { throw 'The TripoSR code download is incomplete. Run this again.' }
  New-Item -ItemType File $mark | Out-Null
  Write-Host 'OK'
}

function Install-DA3Code {
  $dir = Join-Path $modelDir 'da3'
  $mark = Join-Path $dir "commit-$DA3_COMMIT"
  if (Test-Path $mark) { Write-Host 'Already installed'; return }
  New-Item -ItemType Directory -Force $dir | Out-Null
  $zip = Join-Path $dir 'code.zip'
  Write-Host "Downloading Depth Anything 3 code ($DA3_COMMIT)"
  Invoke-WebRequest "https://github.com/ByteDance-Seed/Depth-Anything-3/archive/$DA3_COMMIT.zip" -OutFile $zip -UseBasicParsing
  $tmp = Join-Path $dir 'code.tmp'
  $src = Join-Path $dir 'src'
  Remove-Item $tmp, $src -Recurse -Force -ErrorAction SilentlyContinue
  Expand-Archive $zip $tmp -Force
  Move-Item (Join-Path $tmp "Depth-Anything-3-$DA3_COMMIT\src") $src
  Move-Item (Join-Path $tmp "Depth-Anything-3-$DA3_COMMIT\LICENSE") (Join-Path $dir 'LICENSE') -Force
  Remove-Item $tmp, $zip -Recurse -Force
  if (-not (Test-Path (Join-Path $src 'depth_anything_3\model\da3.py'))) { throw 'The Depth Anything 3 code download is incomplete. Run this again.' }
  New-Item -ItemType File $mark | Out-Null
  Write-Host 'OK'
}

function Install-Model($file, $url, $sha256) {
  if ((Test-Path $file) -and (Get-FileHash $file -Algorithm SHA256).Hash -eq $sha256) { Write-Host 'Already installed'; return }
  New-Item -ItemType Directory -Force (Split-Path $file) | Out-Null
  Write-Host "Downloading $url"
  Invoke-WebRequest $url -OutFile "$file.part" -UseBasicParsing
  if ((Get-FileHash "$file.part" -Algorithm SHA256).Hash -ne $sha256) { throw 'The model download is damaged. Run this again.' }
  Move-Item "$file.part" $file -Force
  Write-Host 'OK'
}

function Install-Models {
  Write-Host "`n==> AI object finder (180 MB, tells the object apart from the background)" -ForegroundColor Cyan
  Install-Model (Join-Path $modelDir 'seg\isnet-general-use.onnx') $SEG_URL $SEG_SHA256
  Write-Host "`n==> AI depth model (100 MB, Depth Anything V2 Small: the shape of plain and shiny surfaces)" -ForegroundColor Cyan
  Install-Model (Join-Path $modelDir 'depth\depth_anything_v2_small.onnx') $DEPTH_URL $DEPTH_SHA256
  # The bigger model is used when present (app/depth.py). Its licence is CC BY-NC 4.0: non-commercial use only.
  Write-Host "`n==> Better AI depth model (390 MB, Depth Anything V2 Base: painted and printed surfaces stay smooth)" -ForegroundColor Cyan
  Install-Model (Join-Path $modelDir 'depth\depth_anything_v2_base.onnx') $DEPTH_BASE_URL $DEPTH_BASE_SHA256
  # The best one, used when present: Base still works if this download fails. Same CC BY-NC 4.0 licence.
  Write-Host "`n==> Best AI depth model (1.3 GB, Depth Anything V2 Large: fine raised and sunken detail)" -ForegroundColor Cyan
  Install-Model (Join-Path $modelDir 'depth\depth_anything_v2_large.onnx') $DEPTH_LARGE_URL $DEPTH_LARGE_SHA256
  Write-Host "`n==> AI depth from many frames at once (540 MB, Depth Anything 3 Base: plain surfaces without dents)" -ForegroundColor Cyan
  Install-Model (Join-Path $modelDir 'da3\model\config.json') "$DA3_BASE/config.json" $DA3_CONFIG_SHA256
  Install-Model (Join-Path $modelDir 'da3\model\model.safetensors') "$DA3_BASE/model.safetensors" $DA3_WEIGHTS_SHA256
  Install-DA3Code
  Write-Host "`n==> AI outline sharpener (45 MB, MobileSAM: cuts the object out where the 3D shape points)" -ForegroundColor Cyan
  Install-Model (Join-Path $modelDir 'sam\mobile_sam_image_encoder.onnx') "$SAM_BASE/mobile_sam_image_encoder.onnx" $SAM_ENCODER_SHA256
  Install-Model (Join-Path $modelDir 'sam\sam_mask_decoder_multi.onnx') "$SAM_BASE/sam_mask_decoder_multi.onnx" $SAM_DECODER_SHA256
  Write-Host "`n==> AI model's fallback from one picture (1.7 GB, TripoSR: a 3D model from a single frame, free)" -ForegroundColor Cyan
  Install-Model (Join-Path $modelDir 'triposr\weights\config.yaml') "$TRIPOSR_BASE/config.yaml" $TRIPOSR_CONFIG_SHA256
  Install-Model (Join-Path $modelDir 'triposr\weights\model.ckpt') "$TRIPOSR_BASE/model.ckpt" $TRIPOSR_CKPT_SHA256
  Install-TripoSRCode
  Write-Host "`n==> Engineering mode's object finder (460 MB, Florence-2 base: which thing in the photo is the part)" -ForegroundColor Cyan
  foreach ($f in $FLORENCE_FILES.Keys) { Install-Model (Join-Path $modelDir "florence2\base\$f") "$FLORENCE_BASE/$f" $FLORENCE_FILES[$f] }
  Write-Host "`n==> Engineering mode's outline cutter (900 MB, SAM 2.1 large: the part's exact edge)" -ForegroundColor Cyan
  foreach ($f in $SAM2_FILES.Keys) { Install-Model (Join-Path $modelDir "sam2\large\$f") "$SAM2_BASE/$f" $SAM2_FILES[$f] }
}
