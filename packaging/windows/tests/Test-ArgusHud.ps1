# SPDX-License-Identifier: MIT
# Unit + headless smoke tests for RDNA2.Hud.ps1 (works on PS 5.1 and PS 7+).
param([string]$WorkDirectory)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (!$WorkDirectory) {
    $WorkDirectory = Join-Path ([IO.Path]::GetTempPath()) ('argus-hud-test-' + [Guid]::NewGuid().ToString('N').Substring(0, 8))
}
$work = [IO.Path]::GetFullPath($WorkDirectory)
New-Item -ItemType Directory -Force -Path $work | Out-Null

$hudPath = Join-Path $root 'RDNA2.Hud.ps1'

# 1. Syntax check.
$tokens = $null; $errors = $null
[Management.Automation.Language.Parser]::ParseFile($hudPath, [ref]$tokens, [ref]$errors) | Out-Null
$script:checks = 0
function Check($value, [string]$label) {
    $script:checks++
    if (!$value) { throw "FAILED:$label" }
}
Check ($errors.Count -eq 0) 'syntax:RDNA2.Hud.ps1'

# Dot-source pure helpers.
. $hudPath

# 2. URL normalization & marker header.
Check ((Get-ArgusNormalizedBaseUrl 'http://127.0.0.1:8080/v1/') -eq 'http://127.0.0.1:8080') 'normalize strips /v1/'
Check ((Get-ArgusNormalizedBaseUrl '127.0.0.1:9000') -eq 'http://127.0.0.1:9000') 'normalize adds http://'
$hdrs = Get-ArgusRequestHeaders 'secret-key'
Check ($hdrs['X-Argus-Hud'] -eq '1') 'X-Argus-Hud header always set'
Check ($hdrs['Authorization'] -eq 'Bearer secret-key') 'Bearer token attached when key provided'

# 3. SSE event parsing.
$evAct = Parse-ArgusSseEvent 'activity' '{"requests_total":5,"last_request_ms":123}'
Check ($evAct.Valid -and $evAct.Type -eq 'activity' -and $evAct.Payload.requests_total -eq 5) 'parse activity event'
$evHb = Parse-ArgusSseEvent 'heartbeat' ''
Check ($evHb.Valid -and $evHb.Type -eq 'heartbeat') 'parse heartbeat event'
$evBad = Parse-ArgusSseEvent 'activity' '{not-json'
Check (!$evBad.Valid) 'malformed JSON rejected cleanly'

# 4. Activity latch.
Check (!(Get-ArgusActivityState $false ([pscustomobject]@{ active = $false; requests_total = 0 }))) 'inactive stays false'
Check (Get-ArgusActivityState $false ([pscustomobject]@{ active = $true; requests_total = 1 })) 'active becomes true'
Check (Get-ArgusActivityState $true ([pscustomobject]@{ active = $false; requests_total = 0 })) 'active stays latched true'

# 5. Poll fallback decision.
Check (!(Test-ArgusShouldFallbackToPoll 0 2)) '0 SSE failures no fallback'
Check (!(Test-ArgusShouldFallbackToPoll 1 2)) '1 SSE failure no fallback'
Check (Test-ArgusShouldFallbackToPoll 2 2) '2 SSE failures triggers poll fallback'

# 6. Position clamping & hud.json round-trip.
$clampedHi = Clamp-ArgusPosition 5000 5000 44 44 0 0 1920 1080
Check ($clampedHi.Left -eq 1876 -and $clampedHi.Top -eq 1036) 'clamp high bound'
$clampedLo = Clamp-ArgusPosition -500 -500 44 44 0 0 1920 1080
Check ($clampedLo.Left -eq 0 -and $clampedLo.Top -eq 0) 'clamp low bound'
$cfgFile = Join-Path $work 'hud.json'
$cfg = Get-ArgusDefaultHudConfig 0 0 1920 1080
$cfg.left = 100; $cfg.top = 200; $cfg.show_before_activity = $true
Write-ArgusHudConfig $cfgFile $cfg
$cfgBack = Read-ArgusHudConfig $cfgFile 0 0 1920 1080
Check ($cfgBack.left -eq 100 -and $cfgBack.top -eq 200 -and $cfgBack.show_before_activity -eq $true) 'hud.json round-trip'

# 7. Badge & truncation helpers.
Check ((Get-ArgusBadgeText 0 0) -eq '') 'badge empty when 0'
Check ((Get-ArgusBadgeText 1 2) -eq '3') 'badge sums missions + dod'
Check ((Get-ArgusBadgeText 7 5) -eq '9+') 'badge caps at 9+'
Check ((Get-ArgusTruncatedText 'hello world' 5).Length -eq 5) 'truncation respects MaxLen'

# 7b. Library helpers.
Check ((Get-LibraryReference 'docs/foo.md' 12) -eq '@docs/foo.md#L12') 'library reference format'
Check ((Get-LibraryReference '' 3) -eq '') 'library reference empty without a path'
Check ((Get-LibraryReference 'a.md' -5) -eq '@a.md#L0') 'library reference clamps a negative line'
$lib = ConvertFrom-LibrarySearchJson '{"cpu_only_vectors":0,"embedding_model":"bge","dmem":{"answer":"the answer","fast_hits":3,"path":"fast"},"results":[{"file_path":"a.md","start_line":7,"snippet":"snip","score":0.5},{"file_path":""}]}'
Check ($lib.MemoryAnswer -eq 'the answer') 'library reads the memory answer'
Check ($lib.Path -eq 'fast') 'library reads the memory path'
Check ($lib.Vectors -eq 0) 'library reads the vector count'
Check ($lib.FastHits -eq 3) 'library reads the fast hit count'
Check (@($lib.Hits).Count -eq 1) 'library keeps only hits with a path'
Check ($lib.Hits[0].FilePath -eq 'a.md' -and $lib.Hits[0].StartLine -eq 7 -and $lib.Hits[0].Score -eq 0.5) 'library reads hit fields'
$libBad = ConvertFrom-LibrarySearchJson '{oops'
Check (@($libBad.Hits).Count -eq 0 -and $libBad.MemoryAnswer -eq '') 'library survives malformed JSON'

# 8. Headless smoke test against a local HttpListener emitting snapshot -> inactive -> active.
$listener = New-Object System.Net.HttpListener
$port = 18940 + (Get-Random -Minimum 0 -Maximum 400)
$prefix = "http://127.0.0.1:$port/"
$listener.Prefixes.Add($prefix)
$listener.Start()

$smokeData = Join-Path $work 'smoke-data'
$smokeLog  = Join-Path $smokeData 'logs\hud.log'
$pwshExe   = (Get-Process -Id $PID).Path
$hudProc   = $null
try {
    $hudArgs = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-STA', '-File', $hudPath,
                 '-ServerUrl', $prefix, '-DataDirectory', $smokeData,
                 '-Hidden', '-SmokeMode', '-SmokeTimeoutSeconds', '5')
    $hudProc = Start-Process -FilePath $pwshExe -ArgumentList $hudArgs -WindowStyle Hidden -PassThru

    $seenHudHeader = $false
    $sentActive = $false
    $deadline = [DateTime]::UtcNow.AddSeconds(6)
    $async = $listener.BeginGetContext($null, $null)
    while ([DateTime]::UtcNow -lt $deadline -and !$hudProc.HasExited) {
        if ($async.AsyncWaitHandle.WaitOne(200)) {
            $ctx = $listener.EndGetContext($async)
            if ($ctx.Request.Headers['X-Argus-Hud'] -eq '1') { $seenHudHeader = $true }
            $urlPath = $ctx.Request.Url.PathAndQuery
            if ($urlPath -like '/health*') {
                $bytes = [Text.Encoding]::UTF8.GetBytes('{"status":"ok"}')
                $ctx.Response.ContentType = 'application/json'
                $ctx.Response.OutputStream.Write($bytes, 0, $bytes.Length)
                $ctx.Response.Close()
            } elseif ($urlPath -like '*op=events*') {
                $ctx.Response.ContentType = 'text/event-stream'
                $ctx.Response.SendChunked = $true
                $snap = "event: snapshot`ndata: {""ok"":true,""active"":false,""requests_total"":0,""active_missions"":0,""dod_open"":0}`n`n"
                $b1 = [Text.Encoding]::UTF8.GetBytes($snap)
                $ctx.Response.OutputStream.Write($b1, 0, $b1.Length)
                $ctx.Response.OutputStream.Flush()
                Start-Sleep -Milliseconds 600
                $act = "event: activity`ndata: {""requests_total"":1,""last_request_ms"":1797965793864}`n`n"
                $b2 = [Text.Encoding]::UTF8.GetBytes($act)
                $ctx.Response.OutputStream.Write($b2, 0, $b2.Length)
                $ctx.Response.OutputStream.Flush()
                $sentActive = $true
                Start-Sleep -Milliseconds 400
                try { $ctx.Response.Close() } catch {}
            } elseif ($urlPath -like '*op=activity*') {
                $bytes = [Text.Encoding]::UTF8.GetBytes('{"ok":true,"active":true,"requests_total":1,"active_missions":0,"dod_open":0}')
                $ctx.Response.ContentType = 'application/json'
                $ctx.Response.OutputStream.Write($bytes, 0, $bytes.Length)
                $ctx.Response.Close()
            } else {
                $ctx.Response.StatusCode = 404
                $ctx.Response.Close()
            }
            $async = $listener.BeginGetContext($null, $null)
        }
    }
    if (!$hudProc.HasExited) { $null = $hudProc.WaitForExit(5000) }
    Check $seenHudHeader 'smoke saw X-Argus-Hud: 1 header'
    Check $sentActive 'smoke sent SSE activity event'
    Check (Test-Path -LiteralPath $smokeLog -PathType Leaf) 'smoke wrote hud.log'
    $logText = Get-Content -LiteralPath $smokeLog -Raw
    Check ($logText -match 'state=Waiting') 'smoke logged Waiting state'
    Check ($logText -match 'bubble=shown state=Active') 'smoke logged bubble shown on activity'
    $waitingIdx = $logText.IndexOf('state=Waiting')
    $shownIdx   = $logText.IndexOf('bubble=shown')
    Check ($waitingIdx -ge 0 -and $shownIdx -gt $waitingIdx) 'bubble shown only after Waiting'
} finally {
    if ($hudProc -and !$hudProc.HasExited) { try { $hudProc.Kill() } catch {} }
    try { $listener.Stop(); $listener.Close() } catch {}
    Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host "PASS: Test-ArgusHud ($script:checks checks)"
