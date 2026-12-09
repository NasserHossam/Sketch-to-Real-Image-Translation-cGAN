# CPU training preset: 128 px, 5,000 training images, 15 epochs (~45 min/epoch on an i7-6700HQ).
# Stop with Ctrl+C at any time; continue later with:  .\train_local.ps1 -Resume
param([switch]$Resume)
Set-Location $PSScriptRoot
$cmd = @("src/train.py", "--data_root", "data/edges2shoes", "--img_size", "128",
         "--max_samples", "5000", "--epochs", "15", "--batch_size", "4", "--num_workers", "2")
if ($Resume) { $cmd += @("--resume", "checkpoints/last.pt") }
& "$PSScriptRoot\.venv\Scripts\python.exe" @cmd
