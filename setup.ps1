$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$root=Join-Path $PWD 'venv'
$env:UV_PYTHON_INSTALL_DIR="$root\runtime"
$env:UV_CACHE_DIR="$root\cache"
$env:UV_NO_CACHE='1'
$env:UV_LINK_MODE='copy'
New-Item -Type Directory -Force "$root\tmp" | Out-Null
$env:TEMP=$env:TMP="$root\tmp"
uv python install 3.12 --no-bin --no-registry
if ($LASTEXITCODE) {exit $LASTEXITCODE}
uv venv --allow-existing --managed-python --python 3.12 venv
if ($LASTEXITCODE) {exit $LASTEXITCODE}
uv pip install --python .\venv\Scripts\python.exe --index https://download.pytorch.org/whl/cu130 -r requirements.txt
