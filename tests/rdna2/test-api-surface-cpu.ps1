# 1223 - route-level API surface probe (CPU only).
#
# Starts one llama-server on a tiny CPU model, probes every registered route
# family (Chat, Responses, Anthropic, embeddings, rerank, memory, runtime ops)
# and records the status. A registered route must never answer 404: a
# well-formed request either succeeds or is refused by argument/state, which is
# a structured error from the handler, not a missing route.
#
# Skips (exit 77) when the server binary or the model is not present; this is a
# route-level check, not live inference qualification.
param(
    [Parameter(Mandatory = $true)][string]$Server,
    [Parameter(Mandatory = $true)][string]$Model,
    [string]$ToolchainBin = "",
    [int]$Port = 0,
    [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"

# The server loads its sibling ggml/HIP DLLs and the ROCm runtime from the
# toolchain, never from the caller's PATH order.
$serverDir = Split-Path -Parent $Server
$env:PATH = $serverDir + ";" + $(if ($ToolchainBin) { $ToolchainBin + ";" } else { "" }) + $env:PATH

if (-not (Test-Path -LiteralPath $Server)) { Write-Host "SKIP: llama-server not found"; exit 77 }
if (-not (Test-Path -LiteralPath $Model))  { Write-Host "SKIP: tiny model not found";  exit 77 }

if ($Port -le 0) { $Port = 18000 + (Get-Random -Maximum 2000) }
if ([string]::IsNullOrEmpty($OutDir)) { $OutDir = Join-Path $env:TEMP ("rdna2-api-surface-" + $Port) }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
# Keep the runtime's durable state inside the test directory, and start every
# run from a clean one. The shared per-user data dir carries other lanes'
# state (a large, actively written workspace index) and made the inference
# probes hang instead of answering; a reused per-test dir accumulates the
# same kind of index from earlier runs, which is reconciled on every request
# and also pushes the chat-family probes past their timeout.
$env:LOCALAPPDATA = Join-Path $OutDir "local-app-data"
$env:APPDATA = Join-Path $OutDir "app-data"
Remove-Item -LiteralPath $env:LOCALAPPDATA, $env:APPDATA -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path $env:LOCALAPPDATA, $env:APPDATA | Out-Null
# The runtime indexes its workspace synchronously on the first chat-family
# request. ctest runs this probe with the build tree as the working
# directory, so an unpinned workspace makes that request index hundreds of
# MB of build artifacts (tens of seconds to minutes) before it answers. The
# route surface does not depend on the workspace content: pin a tiny one.
$env:LLAMA_RUNTIME_WORKSPACE = Join-Path $OutDir "workspace"
New-Item -ItemType Directory -Force -Path $env:LLAMA_RUNTIME_WORKSPACE | Out-Null
Set-Content -LiteralPath (Join-Path $env:LLAMA_RUNTIME_WORKSPACE "README.md") "api-surface probe workspace"
$base = "http://127.0.0.1:$Port"
$stdout = Join-Path $OutDir "server.out.log"
$stderr = Join-Path $OutDir "server.err.log"

$serverArgs = @("-m", $Model, "-ngl", "0", "-c", "256", "-b", "32", "-ub", "32",
    "-t", "2", "--host", "127.0.0.1", "--port", "$Port")
$process = Start-Process -FilePath $Server -ArgumentList $serverArgs -PassThru -WindowStyle Hidden `
    -RedirectStandardOutput $stdout -RedirectStandardError $stderr

$failures = New-Object System.Collections.Generic.List[string]
$results = New-Object System.Collections.Generic.List[object]

function Probe([string]$Method, [string]$Path, [string]$Body = "", [int]$RequireStatus = 0) {
    $status = -1
    $bodyText = ""
    try {
        $params = @{
            Uri = $base + $Path
            Method = $Method
            TimeoutSec = 60
            UseBasicParsing = $true
            Headers = @{ "Content-Type" = "application/json" }
        }
        if ($Method -eq "POST" -and $Body -ne "") { $params["Body"] = $Body }
        $response = Invoke-WebRequest @params
        $status = [int]$response.StatusCode
        $bodyText = [string]$response.Content
    } catch {
        if ($_.Exception.Response) {
            $status = [int]$_.Exception.Response.StatusCode
            try {
                $reader = New-Object System.IO.StreamReader($_.Exception.Response.GetResponseStream())
                $bodyText = $reader.ReadToEnd()
            } catch { $bodyText = "" }
        } else {
            $status = -1
            $bodyText = $_.Exception.Message
        }
    }
    $summary = if ($bodyText.Length -gt 160) { $bodyText.Substring(0, 160) } else { $bodyText }
    $results.Add([pscustomobject]@{ method = $Method; path = $Path; status = $status; body = $summary })
    if ($status -eq 404) { $failures.Add("$Method $Path answered 404 (route not registered)") }
    elseif ($status -eq -1) { $failures.Add("$Method $Path could not be reached: $bodyText") }
    elseif ($RequireStatus -ne 0 -and $status -ne $RequireStatus) {
        $failures.Add("$Method $Path expected $RequireStatus, got $status`: $summary")
    }
    return $status
}

try {
    $ready = $false
    for ($i = 0; $i -lt 240; $i++) {
        Start-Sleep -Milliseconds 500
        if ($process.HasExited) { break }
        try {
            $health = Invoke-WebRequest -Uri "$base/health" -TimeoutSec 2 -UseBasicParsing
            if ([int]$health.StatusCode -eq 200) { $ready = $true; break }
        } catch { }
    }
    if (-not $ready) {
        Get-Content $stderr -Tail 40 -ErrorAction SilentlyContinue | Write-Host
        throw "llama-server did not become ready on port $Port"
    }

    # Read-only surface.
    foreach ($path in @("/health", "/v1/health", "/props", "/models", "/v1/models", "/metrics", "/rdna2/status")) {
        Probe "GET" $path
    }
    # Runtime memory/tool/protocol ops (the unified /v1/runtime surface).
    foreach ($op in @("status", "capabilities", "config",
                      "features", "telemetry", "standing-orders",
                      "definition-of-done", "checkpoints", "argus",
                      "scheduler", "approvals", "taint",
                      "probes", "dashboard")) {
        Probe "GET" "/v1/runtime?op=$op"
    }

    # Inference routes. One token each keeps the CPU run short.
    Probe "POST" "/v1/completions" '{"model":"cpu","prompt":"Hello","max_tokens":1,"temperature":0}' 200
    Probe "POST" "/v1/chat/completions" '{"model":"cpu","messages":[{"role":"user","content":"Hi"}],"max_tokens":1,"temperature":0}'
    Probe "POST" "/v1/responses" '{"model":"cpu","input":"Hi","max_output_tokens":1}'
    Probe "POST" "/v1/messages" '{"model":"cpu","max_tokens":1,"messages":[{"role":"user","content":"Hi"}]}'
    Probe "POST" "/v1/messages/count_tokens" '{"model":"cpu","messages":[{"role":"user","content":"Hi"}]}'
    Probe "POST" "/v1/responses/input_tokens" '{"model":"cpu","input":"Hi"}'

    # Dedicated embed/rerank services and memory paths.
    Probe "POST" "/v1/embeddings" '{"model":"cpu","input":"hello"}'
    Probe "POST" "/v1/rerank" '{"model":"cpu","query":"a","documents":["b"]}'
    Probe "POST" "/v1/memory/search" '{"query":"hello","limit":1}'
    Probe "POST" "/v1/memory/get" '{"id":"missing"}'
    Probe "POST" "/v1/memory/compaction/status" '{}'
    Probe "POST" "/v1/memory/citations/status" '{}'
    Probe "POST" "/v1/runtime" '{"op":"index.search","params":{"query":"hello","limit":1}}'
    Probe "POST" "/v1/runtime" '{"op":"index.embed","params":{"max_chunks":1}}'
    Probe "POST" "/v1/runtime" '{"op":"tool","params":{"tool":"get_info","args":{}}}'
} catch {
    $failures.Add($_.Exception.Message)
} finally {
    if ($process -and -not $process.HasExited) {
        Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
        $process.WaitForExit(15000) | Out-Null
    }
}

$receipt = Join-Path $OutDir "api-surface-receipt.json"
$results | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $receipt -Encoding UTF8
$results | Format-Table -AutoSize | Out-String | Write-Host
Write-Host "receipt: $receipt"

if ($failures.Count -gt 0) {
    foreach ($failure in $failures) { Write-Host "FAIL: $failure" }
    Write-Host "FAIL api_surface_cpu probes=$($results.Count) failures=$($failures.Count)"
    exit 1
}
Write-Host "PASS api_surface_cpu probes=$($results.Count) no_GPU=true"
exit 0
