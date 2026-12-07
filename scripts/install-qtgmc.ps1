# Installs QTGMC, an optional deinterlacer for Chitra Enhancer, for this user only.
#
# Needs uv (https://docs.astral.sh/uv/) on the PATH, or its path in -Uv. Downloads a
# private Python, VapourSynth and the plugins QTGMC uses (some under GPL 2) into
# %LOCALAPPDATA%\chitra-enhance\qtgmc. Deleting that folder removes all of it.
param([string]$Uv = "uv", [string]$Folder = "$env:LOCALAPPDATA\chitra-enhance\qtgmc")
$ErrorActionPreference = "Stop"
$env:UV_PYTHON_INSTALL_DIR = "$Folder\python-base"
$env:UV_PYTHON_PREFERENCE = "only-managed"
$python = "$Folder\Scripts\python.exe"

function Run([string]$what, [scriptblock]$step) {
  Write-Host $what
  $ErrorActionPreference = "Continue"
  & $step 2>&1 | ForEach-Object { "$_" } | Select-Object -Last 4
  if ($LASTEXITCODE -ne 0) { throw "$what failed ($LASTEXITCODE)" }
}

if (-not (Test-Path $python)) {
  Run "Making a Python environment" { & $Uv venv --python 3.12 --allow-existing $Folder }
}
# Newer VapourSynth versions no longer load some of the plugins.
Run "Installing VapourSynth" { & $Uv pip install --python $python "vapoursynth==74" vsrepo vsutil }
Run "Fetching the plugin list" { & "$Folder\Scripts\vsrepo.exe" update }
Run "Installing QTGMC and its plugins" { & "$Folder\Scripts\vsrepo.exe" install havsfunc mvtools znedi3 fmtc misc neo_fft3d dfttest }
Run "Checking" { & $python -I -c "import vapoursynth as vs, havsfunc; c = vs.core; c.mv, c.znedi3, c.fmtc; print('QTGMC is ready')" }
