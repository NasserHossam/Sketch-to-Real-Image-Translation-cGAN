# Crash-proof training queue: finishes handbags, then Sketchy, then builds the results.
# Each run is resumed from its last.pt if it crashes, until all epochs are done.
#
#   powershell -ExecutionPolicy Bypass -File tools\run_all.ps1 [-WaitPid <pid of a run already going>] [-SkipSketchy]
#   -SkipSketchy: leave Sketchy to the Kaggle notebook (notebooks/train_kaggle.ipynb)
#
# Progress: outputs\queue_status.txt  |  per-run logs: outputs\<dataset>\train_log_queue.txt
[CmdletBinding()]
param([int]$WaitPid = 0, [switch]$SkipSketchy)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$status = "outputs\queue_status.txt"
$py = ".venv\Scripts\python.exe"
$env:PYTHONUNBUFFERED = "1"
function Log($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Out-File -Encoding utf8 -Append $status }

# epochs completed according to a checkpoint (0 if none)
function Get-DoneEpochs($ckpt) {
    if (-not (Test-Path $ckpt)) { return 0 }
    $n = & $py -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['epoch'] + 1)" $ckpt
    return [int]$n
}

function Train-UntilDone($name, $dataArgs, $epochs) {
    $ck = "checkpoints\$name"; $out = "outputs\$name"
    New-Item -ItemType Directory -Force $ck, $out | Out-Null
    for ($attempt = 1; $attempt -le 6; $attempt++) {
        $done = Get-DoneEpochs "$ck\last.pt"
        if ($done -ge $epochs) { Log "$name complete ($done/$epochs epochs)"; return $true }
        $resume = if ($done -gt 0) { "--resume $ck/last.pt" } else { "" }
        Log "$name attempt $attempt starting at epoch $($done + 1)/$epochs"
        # num_workers 0: loader worker processes are what crashed before on this machine
        cmd /c "$py src/train.py $dataArgs --img_size 128 --max_samples 5000 --epochs $epochs --decay_start 8 --batch_size 4 --num_workers 0 --out_dir $out --ckpt_dir $ck $resume >> $out\train_log_queue.txt 2>&1"
        Log "$name attempt $attempt exited with code $LASTEXITCODE"
        Start-Sleep -Seconds 30
    }
    Log "$name gave up after 6 attempts"
    return $false
}

Log "queue started (pid $PID)"
if ($WaitPid -gt 0) {
    Log "waiting for already-running PID $WaitPid"
    while (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 60 }
    Log "PID $WaitPid exited"
}
Train-UntilDone "edges2handbags" "--data_root data/edges2handbags" 15 | Out-Null
if ($SkipSketchy) { Log "sketchy skipped (to be trained on Kaggle)" }
else { Train-UntilDone "sketchy" "--data_root data/sketchy --max_val 200" 15 | Out-Null }
Log "building results"
cmd /c "$py tools/make_results.py >> outputs\make_results_log.txt 2>&1"
Log "all done (make_results exit code $LASTEXITCODE)"
