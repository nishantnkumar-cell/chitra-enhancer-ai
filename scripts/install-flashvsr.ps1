# Installs FlashVSR+, an optional video upscaler for Chitra Enhancer, for this user only.
#
# Needs an NVIDIA graphics card (12 GB for a 2x enlargement of standard definition)
# and uv (https://docs.astral.sh/uv/) on the PATH, or its path in -Uv. Downloads about
# 10 GB: a private Python, PyTorch, the FlashVSR+ program and its weights (both
# Apache-2.0), into %LOCALAPPDATA%\chitra-enhance\flashvsr. Deleting that folder
# removes all of it. Run it again to carry on after a failure.
param([string]$Uv = "uv", [string]$Folder = "$env:LOCALAPPDATA\chitra-enhance\flashvsr")
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$env:UV_PYTHON_INSTALL_DIR = "$Folder\python-base"
$env:UV_PYTHON_PREFERENCE = "only-managed"
$python = "$Folder\venv\Scripts\python.exe"
$src = "$Folder\src"
$commit = "b515ffc6dba57fdc9ad84c66cadd87d05f27590a"
$weights = "https://huggingface.co/ruchangyao/FlashVSR_plus/resolve/46b79520946ac67dec94d1566490690953c7debc"

function Run([string]$what, [scriptblock]$step) {
  Write-Host $what
  $ErrorActionPreference = "Continue"
  & $step 2>&1 | ForEach-Object { "$_" } | Select-Object -Last 4
  if ($LASTEXITCODE -ne 0) { throw "$what failed ($LASTEXITCODE)" }
}

function Get-Weights([string]$name, [string]$sha) {
  $path = Join-Path "$src\ckpts" $name
  if (-not (Test-Path $path)) {
    Run "Downloading $name" { curl.exe -sSL --fail --retry 3 -C - -o "$path.part" "$weights/$name" }
    if ((Get-FileHash "$path.part" -Algorithm SHA256).Hash -ne $sha) {
      Remove-Item "$path.part"
      throw "$name did not match its checksum and was deleted"
    }
    Move-Item "$path.part" $path
  }
}

New-Item -ItemType Directory -Force "$src\ckpts\turbo" | Out-Null
if (-not (Test-Path "$src\inference")) {
  Run "Downloading FlashVSR+" { curl.exe -sSL --fail --retry 3 -o "$Folder\src.tgz" "https://codeload.github.com/OpenImagingLab/FlashVSR_Plus/tar.gz/$commit" }
  Run "Unpacking it" { tar.exe -xzf "$Folder\src.tgz" -C $src --strip-components=1 }
  Remove-Item "$Folder\src.tgz"
}
if (-not (Test-Path $python)) {
  Run "Making a Python environment" { & $Uv venv --python 3.10 --allow-existing "$Folder\venv" }
}
Run "Installing PyTorch (about 3 GB)" { & $Uv pip install --python $python "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu128 }
Run "Installing the other libraries" { & $Uv pip install --python $python -r "$src\requirements.txt" "triton-windows>=3.3,<3.4" }
Get-Weights "TCDecoder.ckpt" "e224bdcf2f52745cbf4d393ff5374c2ba09e90285d5d19062d2bf63b915b6161"
Get-Weights "turbo/lq_proj_in.safetensors" "e77b378ae12342eefbb58f924256f362a151b93ce73dd32808fcdaca9c051496"
Run "Checking the graphics card" { & $python -I -c "import torch, triton; assert torch.cuda.is_available(), 'no NVIDIA card found'; print(torch.cuda.get_device_name(0))" }
# Last, because the program takes this file as the sign that all is there.
Get-Weights "turbo/dit.safetensors" "7862b92178176fa3aebc34c6c071daca6b56ab1dddb8e7ff9a01c47f5226ec8b"
Write-Host "FlashVSR is ready"
