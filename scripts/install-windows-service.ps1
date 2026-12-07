<#
.SYNOPSIS
  Installs Chitra Enhancer as a Windows service for your Tailscale network.
.DESCRIPTION
  Run from an administrator PowerShell. The service starts with Windows, whether
  or not anyone is signed in, runs under its own restricted account
  (NT SERVICE\ChitraEnhancer), listens only on this computer's Tailscale
  address, and asks for a secret key with every request.

  Program: C:\Program Files\Chitra Enhancer Service
  Models, settings, key, log and work files: C:\ProgramData\ChitraEnhancer
  (readable by administrators and the service only)

  Running it again updates the program and keeps the key.
.PARAMETER Program
  A folder with chitra-enhance.exe, the ONNX Runtime DLLs, ffmpeg.exe and
  ffprobe.exe. Default: the folder this script is in.
.PARAMETER Models
  A folder of .onnx models to give the service (for example the folder
  `chitra-enhance models list` shows).
.PARAMETER Model
  The model used when a sender asks for none, by file name without .onnx.
.PARAMETER PhotoModel
  A different usual model for pictures (clips keep -Model), by file name without
  .onnx. Left out, an earlier installation's choice is kept; "" removes it.
.PARAMETER Port
  The port to listen on. Default 8765.
#>
param(
  [string]$Program = $PSScriptRoot,
  [Parameter(Mandatory = $true)][string]$Models,
  [string]$Model = "4xNomos8k_span_otf_weak_fp16_opset17",
  [AllowEmptyString()][string]$PhotoModel,
  [ValidateRange(1024, 65535)][int]$Port = 8765
)
$ErrorActionPreference = "Stop"
$name    = "ChitraEnhancer"
$account = "NT SERVICE\$name"
$rule    = "Chitra Enhancer (Tailscale only)"
$target  = Join-Path $env:ProgramFiles "Chitra Enhancer Service"
$state   = Join-Path $env:ProgramData "ChitraEnhancer"
$config  = Join-Path $state "config.json"

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { throw "Run this from an administrator PowerShell." }
foreach ($f in "chitra-enhance.exe", "onnxruntime.dll", "ffmpeg.exe", "ffprobe.exe") {
  if (-not (Test-Path (Join-Path $Program $f))) { throw "$f is not in $Program" }
}
if (-not (Test-Path (Join-Path $Models "$Model.onnx"))) { throw "$Model.onnx is not in $Models" }

if ($PhotoModel -and -not (Test-Path (Join-Path $Models "$PhotoModel.onnx"))) { throw "$PhotoModel.onnx is not in $Models" }

$tailscale = Join-Path $env:ProgramFiles "Tailscale\tailscale.exe"
if (-not (Test-Path $tailscale)) { throw "Tailscale is not installed." }
$address = (& $tailscale ip -4 | Select-Object -First 1).Trim()
if ($address -notmatch '^100\.') { throw "Tailscale has no address; sign in to it first." }

# Stop an earlier installation before replacing its files.
$installed = [bool](Get-Service $name -ErrorAction SilentlyContinue)
if ($installed) {
  Stop-Service $name -Force -ErrorAction SilentlyContinue
  (Get-Service $name).WaitForStatus("Stopped", [TimeSpan]::FromSeconds(60))
}

function Invoke-Acl { & "$env:SystemRoot\System32\icacls.exe" @args | Out-Null; if ($LASTEXITCODE -ne 0) { throw "icacls failed on $($args[0])" } }

# Settings, key and work files: administrators, Windows and the service only.
# Anyone may create folders in ProgramData, so a folder that someone else made
# before this ran is refused, links out of it are refused, and it is locked
# before anything is written into it: Administrators own everything in it and
# every entry someone added is dropped. (Set by well-known identifiers, so this
# works in every language.)
if (Test-Path $state) {
  $owner = (Get-Acl $state).GetOwner([Security.Principal.SecurityIdentifier]).Value
  if ($owner -notin "S-1-5-32-544", "S-1-5-18") {
    throw "$state was not made by an administrator (owner $owner); delete it and run this again."
  }
}
New-Item -ItemType Directory -Force $state | Out-Null
$links = @(Get-Item $state -Force) + @(Get-ChildItem $state -Recurse -Force -ErrorAction SilentlyContinue) |
  Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint }
if ($links) { throw "$state holds links to other places ($($links[0].FullName)); remove them and run this again." }
Invoke-Acl $state /setowner "*S-1-5-32-544" /T
Invoke-Acl $state /reset /T
Invoke-Acl $state /inheritance:r /grant:r "*S-1-5-32-544:(OI)(CI)F" "*S-1-5-18:(OI)(CI)F"

New-Item -ItemType Directory -Force $target, "$state\models", "$state\jobs" | Out-Null
Copy-Item (Join-Path $Program "chitra-enhance.exe"), (Join-Path $Program "ffmpeg.exe"), (Join-Path $Program "ffprobe.exe") $target -Force
Copy-Item (Join-Path $Program "*.dll") $target -Force
foreach ($extra in "LICENSE", "THIRD_PARTY_LICENCES.txt", "MODEL_LICENCES.md", "APACHE-2.0.txt", "USER_GUIDE.md") {
  if (Test-Path (Join-Path $Program $extra)) { Copy-Item (Join-Path $Program $extra) $target -Force }
}
Copy-Item (Join-Path $Models "*.onnx") "$state\models" -Force
$exe = Join-Path $target "chitra-enhance.exe"

# Keep the key (and the picture model) of an earlier installation; a settings
# file without an installed service is not trusted.
$key = $null
if ($installed -and (Test-Path $config)) {
  $before = Get-Content $config -Raw | ConvertFrom-Json
  $key = $before.key
  if (-not $PSBoundParameters.ContainsKey("PhotoModel")) { $PhotoModel = $before.photo_model }
}
if (-not $key) { $key = (& $exe new-key).Trim() }

if (-not (Get-Service $name -ErrorAction SilentlyContinue)) {
  New-Service -Name $name -DisplayName "Chitra Enhancer" -BinaryPathName "`"$exe`" serve --windows-service --config `"$config`"" -StartupType Automatic | Out-Null
}
function Invoke-Sc { & "$env:SystemRoot\System32\sc.exe" @args | Out-Null; if ($LASTEXITCODE -ne 0) { throw "sc.exe $($args[0]) failed ($LASTEXITCODE)" } }
Invoke-Sc config $name "obj=" $account "start=" "delayed-auto" "depend=" "Tailscale"
Invoke-Sc sidtype $name unrestricted
Invoke-Sc failure $name "reset=" "86400" "actions=" "restart/5000/restart/30000/restart/60000"
Invoke-Sc failureflag $name 1
Invoke-Sc description $name "Enhances pictures and short clips for your own computers over Tailscale."

# The service reads the settings and models, and may change only its work
# files and log.
Invoke-Acl $state /grant:r "${account}:(OI)(CI)RX"
Invoke-Acl "$state\jobs" /grant:r "${account}:(OI)(CI)M"
if (-not (Test-Path "$state\service.log")) { New-Item -ItemType File "$state\service.log" | Out-Null }
Invoke-Acl "$state\service.log" /grant:r "${account}:M"

$settings = [ordered]@{
  listen  = @("${address}:$Port")
  key     = $key
  data    = "$state\jobs"
  models  = "$state\models"
  model   = $Model
  ffmpeg  = "$target\ffmpeg.exe"
  runtime = "$target\onnxruntime.dll"
  log     = "$state\service.log"
}
if ($PhotoModel) { $settings["photo_model"] = $PhotoModel }
# UTF-8; the program accepts the byte order mark Windows adds.
$settings | ConvertTo-Json | Set-Content $config -Encoding UTF8

Get-NetFirewallRule -DisplayName $rule -ErrorAction SilentlyContinue | Remove-NetFirewallRule
New-NetFirewallRule -DisplayName $rule -Direction Inbound -Action Allow -Protocol TCP -LocalPort $Port -LocalAddress $address -RemoteAddress "100.64.0.0/10" -Program $exe | Out-Null

Start-Service $name
Start-Sleep -Seconds 3
"Service: $((Get-Service $name).Status), running as $account"
"Address: http://${address}:$Port/  (open it in a browser on any of your Tailscale devices)"
"Key:     the `"key`" line in $config (open it as administrator)"
