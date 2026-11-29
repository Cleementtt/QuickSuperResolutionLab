# Create .venv and install all dependencies (Windows).
# Usage: powershell -ExecutionPolicy Bypass -File setup.ps1    then: .venv\Scripts\Activate.ps1
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
python -m venv .venv
$py = '.venv\Scripts\python.exe'
& $py -m pip install --upgrade pip
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    Write-Host 'NVIDIA GPU found: installing CUDA build of PyTorch'
    & $py -m pip install torch --index-url https://download.pytorch.org/whl/cu128
} else {
    Write-Host 'No NVIDIA GPU: installing CPU build of PyTorch'
    & $py -m pip install torch --index-url https://download.pytorch.org/whl/cpu
}
& $py -m pip install -r requirements.txt
& $py -m ipykernel install --user --name superres --display-name 'Python (superres)'
& $py -c "import torch; print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available())"
