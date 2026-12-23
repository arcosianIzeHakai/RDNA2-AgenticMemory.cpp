#!/usr/bin/env pwsh
# Paired SSSD measurement - interleaved A/B/B/A blocks of SSSD off (A) and on (B)
# on one agent-replay prompt. NOT run by the CPU lane: it starts llama-server and
# is executed on the GPU lane when the GPU is safe.
#
# Each sample: fresh server, one chat completion with the replay prompt, then
# record decode tok/s (from the server log timings), the accepted/drafted token
# counts, and the SSSD gate counters (n_suspend, n_probe, ema_accept, window,
# backoff, suspended) from the runtime status endpoint when the telemetry
# exposure is present - null otherwise.
#
# Output: one JSON object per line (JSONL), fields:
#   block, arm ("A"|"B"), order, repeat, ok, tok_s, n_drafted, n_accepted,
#   n_suspend, n_probe, ema_accept, win_drafted, win_accepted, probe_backoff,
#   probe_rounds, suspended, log
#
# Example:
#   pwsh scripts/measure-sssd-paired.ps1 -Server build/phase7-rocm102/bin/llama-server.exe `
#       -Model D:/models/qwen2.5-0.5b-instruct-q4_k_m.gguf -PromptFile tmp/agent-replay.txt `
#       -Repeats 3 -Ngl 0 -OutJsonl tmp/sssd-paired.jsonl
param(
    [Parameter(Mandatory)][string]$Server,
    [Parameter(Mandatory)][string]$Model,
    [Parameter(Mandatory)][string]$PromptFile,
    [int]$Repeats = 3,
    [int]$NGen = 128,
    [int]$Ngl = 0,
    [int]$Port = 19555,
    [string]$SssdArgs = '--spec-type sssd',
    [string]$ServerArgs = '-ctk q8_0 -ctv q8_0 -fa on',
    [string]$OutJsonl = 'tmp/sssd-paired.jsonl'
)

$ErrorActionPreference = 'Stop'
$serverDir = Split-Path -Parent (Resolve-Path $Server)
$env:PATH = "$serverDir;$env:PATH"
$prompt = Get-Content -LiteralPath $PromptFile -Raw
New-Item -ItemType Directory -Force -Path (Split-Path -Parent (Resolve-Path -LiteralPath '.')) | Out-Null
$outDir = Split-Path -Parent $OutJsonl
if ($outDir) { New-Item -ItemType Directory -Force -Path $outDir | Out-Null }

function Invoke-Sample([int]$block, [string]$arm, [int]$order) {
    $log = Join-Path ([IO.Path]::GetTempPath()) ("sssd-paired-$block-$arm-$order.log")
    $args = @('-m', $Model, '-ngl', "$Ngl", '-c', '4096', '-b', '512', '-ub', '256',
        '--host', '127.0.0.1', '--port', "$Port", '-np', '1')
    if ($ServerArgs) { $args += $ServerArgs.Split(' ') }
    if ($arm -eq 'B') { $args += $SssdArgs.Split(' ') }
    $proc = Start-Process -FilePath $Server -ArgumentList $args -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput "$log.out" -RedirectStandardError "$log"
    try {
        $base = "http://127.0.0.1:$Port"
        $ready = $false
        for ($i = 0; $i -lt 240; $i++) {
            Start-Sleep -Milliseconds 500
            if ($proc.HasExited) { break }
            try { if ((Invoke-WebRequest "$base/health" -TimeoutSec 2 -UseBasicParsing).StatusCode -eq 200) { $ready = $true; break } } catch {}
        }
        if (-not $ready) { throw "the server did not become ready" }
        # PS 5.1's ConvertTo-Json wraps long strings, so the body is built in Python.
        $bodyFile = Join-Path ([IO.Path]::GetTempPath()) ("sssd-paired-body-$block-$arm-$order.json")
        & python -c "import json,sys; open(sys.argv[3],'w',encoding='utf-8').write(json.dumps({'prompt': open(sys.argv[1],encoding='utf-8').read(), 'n_predict': int(sys.argv[2]), 'temperature': 0, 'top_k': 1, 'seed': 1, 'cache_prompt': False}))" $PromptFile $NGen $bodyFile
        $started = Get-Date
        $reply = Invoke-WebRequest "$base/completion" -Method POST -InFile $bodyFile `
            -ContentType 'application/json' -TimeoutSec 900 -UseBasicParsing
        $elapsed = ((Get-Date) - $started).TotalSeconds
        $parsed = $reply.Content | ConvertFrom-Json
        $nGen = if ($parsed.timings -and $parsed.timings.predicted_n) { [int]$parsed.timings.predicted_n } else { $NGen }
        $tok_s = if ($elapsed -gt 0) { [math]::Round($nGen / $elapsed, 3) } else { $null }
        $status = $null
        try { $status = (Invoke-WebRequest "$base/v1/runtime?op=status" -TimeoutSec 5 -UseBasicParsing).Content | ConvertFrom-Json } catch {}
        $spec = if ($status -and $status.speculative) { $status.speculative } else { $null }
        $sssd = $null
        try { $sssd = (Invoke-WebRequest "$base/v1/runtime?op=sssd" -TimeoutSec 5 -UseBasicParsing).Content | ConvertFrom-Json } catch {}
        [pscustomobject]@{
            block = $block; arm = $arm; order = $order; ok = $true; tok_s = $tok_s
            n_drafted = $sssd.n_gen_drafts; n_accepted = $sssd.n_acc_drafts
            n_suspend = $spec.n_suspend; n_probe = $spec.n_probe; ema_accept = $spec.ema_accept
            win_drafted = $spec.win_drafted; win_accepted = $spec.win_accepted
            probe_backoff = $spec.probe_backoff; probe_rounds = $spec.probe_rounds
            suspended = $spec.suspended
            acc_tokens = $sssd.n_acc_tokens; acceptance_rate = $sssd.acceptance_rate
            n_sa_rebuilds = $sssd.n_sa_rebuilds; log = $log
        }
    } catch {
        [pscustomobject]@{ block = $block; arm = $arm; order = $order; ok = $false; error = "$_"; log = $log }
    } finally {
        if ($proc -and -not $proc.HasExited) { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue; $proc.WaitForExit(15000) | Out-Null }
    }
}

Remove-Item -LiteralPath $OutJsonl -ErrorAction SilentlyContinue
foreach ($block in 1..$Repeats) {
    # A/B/B/A: the two arms are adjacent in both directions, so a drift in the
    # machine's state cancels within a block instead of biasing one arm.
    $order = 0
    foreach ($arm in @('A', 'B', 'B', 'A')) {
        ++$order
        $sample = Invoke-Sample $block $arm $order
        $sample | ConvertTo-Json -Compress | Add-Content -LiteralPath $OutJsonl
        Write-Host ("block {0} order {1} arm {2}: ok={3} tok_s={4}" -f $block, $order, $arm, $sample.ok, $sample.tok_s)
    }
}
Write-Host "samples: $OutJsonl"
