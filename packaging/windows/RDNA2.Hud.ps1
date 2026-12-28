# SPDX-License-Identifier: MIT
# Argus HUD - lightweight native WPF always-on-top overlay for the RDNA2 runtime.
# Client-agnostic: subscribes to /v1/runtime?op=events (with 1 s op=activity poll fallback)
# and sends X-Argus-Hud: 1 on every request so it never triggers itself.
# Compatible with Windows PowerShell 5.1 and PowerShell 7+.
param(
    [string]$ServerUrl = 'http://127.0.0.1:8080',
    [string]$DataDirectory = '',
    [string]$ApiKey = '',
    [int]$ParentPid = 0,
    [int]$DisconnectExitMinutes = 20,
    [switch]$ShowBeforeActivity,
    [switch]$Hidden,
    [switch]$NoTray,
    [switch]$SmokeMode,
    [int]$SmokeTimeoutSeconds = 0
)

Set-StrictMode -Version 2
$ErrorActionPreference = 'Stop'

# ---------------------------------------------------------------------------
# Pure helper functions (dot-sourceable for tests\Test-ArgusHud.ps1)
# ---------------------------------------------------------------------------

function Get-ArgusNormalizedBaseUrl([string]$Url) {
    $u = [string]$Url
    if ([string]::IsNullOrWhiteSpace($u)) { return 'http://127.0.0.1:8080' }
    $u = $u.Trim().TrimEnd('/')
    if ($u -notmatch '^https?://') { $u = 'http://' + $u }
    if ($u.EndsWith('/v1', [StringComparison]::OrdinalIgnoreCase)) {
        $u = $u.Substring(0, $u.Length - 3)
    }
    return $u.TrimEnd('/')
}

function Get-ArgusRequestHeaders([string]$Key = '') {
    $headers = @{ 'X-Argus-Hud' = '1' }
    $effective = $Key
    if ([string]::IsNullOrWhiteSpace($effective)) { $effective = $env:LLAMA_API_KEY }
    if (![string]::IsNullOrWhiteSpace($effective)) {
        $headers['Authorization'] = 'Bearer ' + $effective.Trim()
    }
    return $headers
}

function Parse-ArgusSseEvent([string]$EventType, [string]$DataText) {
    $evName = if ([string]::IsNullOrWhiteSpace($EventType)) { 'message' } else { $EventType.Trim() }
    if ($evName -eq 'comment' -or $evName -eq 'heartbeat') {
        return [pscustomobject]@{ Type = 'heartbeat'; Payload = $null; Valid = $true }
    }
    if ([string]::IsNullOrWhiteSpace($DataText)) {
        return [pscustomobject]@{ Type = $evName; Payload = $null; Valid = $false }
    }
    try {
        $obj = $DataText | ConvertFrom-Json
        return [pscustomobject]@{ Type = $evName; Payload = $obj; Valid = $true }
    } catch {
        return [pscustomobject]@{ Type = $evName; Payload = $null; Valid = $false }
    }
}

function Get-ArgusActivityState([bool]$CurrentActive, $ActivityPayload) {
    if ($CurrentActive) { return $true }
    if ($null -eq $ActivityPayload) { return $false }
    $prop = $ActivityPayload.PSObject.Properties['active']
    if ($null -ne $prop -and [bool]$prop.Value) { return $true }
    $reqProp = $ActivityPayload.PSObject.Properties['requests_total']
    if ($null -ne $reqProp -and [int64]$reqProp.Value -gt 0) { return $true }
    return $false
}

function Test-ArgusShouldFallbackToPoll([int]$ConsecutiveSseFailures, [int]$Threshold = 2) {
    return ($ConsecutiveSseFailures -ge $Threshold)
}

function Clamp-ArgusPosition(
    [double]$Left,
    [double]$Top,
    [double]$Width,
    [double]$Height,
    [double]$ScreenLeft = 0,
    [double]$ScreenTop = 0,
    [double]$ScreenWidth = 1920,
    [double]$ScreenHeight = 1080
) {
    $maxLeft = [math]::Max($ScreenLeft, $ScreenLeft + $ScreenWidth - $Width)
    $maxTop  = [math]::Max($ScreenTop,  $ScreenTop  + $ScreenHeight - $Height)
    $cLeft   = [math]::Min([math]::Max($Left, $ScreenLeft), $maxLeft)
    $cTop    = [math]::Min([math]::Max($Top,  $ScreenTop),  $maxTop)
    return [pscustomobject]@{ Left = [math]::Round($cLeft); Top = [math]::Round($cTop) }
}

function Get-ArgusDefaultHudConfig(
    [double]$ScreenLeft = 0,
    [double]$ScreenTop = 0,
    [double]$ScreenWidth = 1920,
    [double]$ScreenHeight = 1080
) {
    $pos = Clamp-ArgusPosition ($ScreenLeft + $ScreenWidth - 68) ($ScreenTop + $ScreenHeight - 156) 52 104 $ScreenLeft $ScreenTop $ScreenWidth $ScreenHeight
    return [ordered]@{
        schema = 1
        left = [double]$pos.Left
        top = [double]$pos.Top
        panel_open = $false
        show_before_activity = $false
    }
}

function Read-ArgusHudConfig([string]$Path, [double]$ScreenLeft = 0, [double]$ScreenTop = 0, [double]$ScreenWidth = 1920, [double]$ScreenHeight = 1080) {
    $cfg = Get-ArgusDefaultHudConfig $ScreenLeft $ScreenTop $ScreenWidth $ScreenHeight
    if ([string]::IsNullOrWhiteSpace($Path) -or !(Test-Path -LiteralPath $Path -PathType Leaf)) {
        return $cfg
    }
    try {
        $raw = Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($null -ne $raw.PSObject.Properties['left']) { $cfg.left = [double]$raw.left }
        if ($null -ne $raw.PSObject.Properties['top'])  { $cfg.top  = [double]$raw.top }
        if ($null -ne $raw.PSObject.Properties['panel_open']) { $cfg.panel_open = [bool]$raw.panel_open }
        if ($null -ne $raw.PSObject.Properties['show_before_activity']) { $cfg.show_before_activity = [bool]$raw.show_before_activity }
    } catch {
        return (Get-ArgusDefaultHudConfig $ScreenLeft $ScreenTop $ScreenWidth $ScreenHeight)
    }
    $pos = Clamp-ArgusPosition $cfg.left $cfg.top 52 104 $ScreenLeft $ScreenTop $ScreenWidth $ScreenHeight
    $cfg.left = [double]$pos.Left
    $cfg.top  = [double]$pos.Top
    return $cfg
}

function Write-ArgusHudConfig([string]$Path, $Config) {
    if ([string]::IsNullOrWhiteSpace($Path)) { return }
    $dir = Split-Path -Parent $Path
    if ($dir -and !(Test-Path -LiteralPath $dir -PathType Container)) {
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
    }
    $tmp = $Path + '.tmp'
    $Config | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $tmp -Encoding UTF8
    Move-Item -LiteralPath $tmp -Destination $Path -Force
}

function Write-ArgusHudLog([string]$LogPath, [string]$Message, [long]$MaxBytes = 1048576) {
    if ([string]::IsNullOrWhiteSpace($LogPath)) { return }
    try {
        $dir = Split-Path -Parent $LogPath
        if ($dir -and !(Test-Path -LiteralPath $dir -PathType Container)) {
            New-Item -ItemType Directory -Force -Path $dir | Out-Null
        }
        if (Test-Path -LiteralPath $LogPath -PathType Leaf) {
            $len = (Get-Item -LiteralPath $LogPath).Length
            if ($len -gt $MaxBytes) {
                $tail = Get-Content -LiteralPath $LogPath -Tail 500 -ErrorAction SilentlyContinue
                [IO.File]::WriteAllLines($LogPath, [string[]]@($tail), [Text.Encoding]::UTF8)
            }
        }
        $line = ('{0} {1}' -f ([DateTime]::UtcNow.ToString('o')), $Message)
        [IO.File]::AppendAllText($LogPath, $line + [Environment]::NewLine, [Text.Encoding]::UTF8)
    } catch {}
}

function Get-ArgusBadgeText([int]$ActiveMissions, [int]$DodOpen) {
    $sum = [math]::Max(0, $ActiveMissions) + [math]::Max(0, $DodOpen)
    if ($sum -le 0) { return '' }
    if ($sum -gt 9) { return '9+' }
    return [string]$sum
}

function Get-ArgusTruncatedText([string]$Text, [int]$MaxLen = 64) {
    if ([string]::IsNullOrEmpty($Text)) { return '' }
    $clean = ($Text -replace '\s+', ' ').Trim()
    if ($clean.Length -le $MaxLen) { return $clean }
    return $clean.Substring(0, $MaxLen - 1) + [char]0x2026
}

function Get-LibraryReference([string]$FilePath, $StartLine) {
    if ([string]::IsNullOrWhiteSpace($FilePath)) { return '' }
    $line = 0
    if ($null -ne $StartLine) { try { $line = [int]$StartLine } catch { $line = 0 } }
    if ($line -lt 0) { $line = 0 }
    return '@' + $FilePath.Trim() + '#L' + $line
}

# Resolve a path the workspace index returned: absolute stays as-is, relative
# is joined to the runtime workspace when one is configured.
function Resolve-LibraryPath([string]$FilePath) {
    if ([string]::IsNullOrWhiteSpace($FilePath)) { return '' }
    if ([IO.Path]::IsPathRooted($FilePath)) { return $FilePath }
    $ws = $env:LLAMA_RUNTIME_WORKSPACE
    if (![string]::IsNullOrWhiteSpace($ws)) { return (Join-Path $ws $FilePath) }
    return $FilePath
}

function ConvertFrom-LibrarySearchJson([string]$JsonText) {
    $out = [pscustomobject]@{ EmbeddingModel = ''; FastHits = 0; Hits = @(); MemoryAnswer = ''; Path = ''; Vectors = 0 }
    if ([string]::IsNullOrWhiteSpace($JsonText)) { return $out }
    try { $obj = $JsonText | ConvertFrom-Json } catch { return $out }
    if ($null -ne $obj.PSObject.Properties['dmem'] -and $null -ne $obj.dmem) {
        if ($null -ne $obj.dmem.PSObject.Properties['answer']) {
            $out.MemoryAnswer = [string]$obj.dmem.answer
        }
        if ($null -ne $obj.dmem.PSObject.Properties['path']) {
            $out.Path = [string]$obj.dmem.path
        }
        if ($null -ne $obj.dmem.PSObject.Properties['fast_hits']) {
            $out.FastHits = [int]$obj.dmem.fast_hits
        }
    }
    if ($null -ne $obj.PSObject.Properties['cpu_only_vectors']) {
        $out.Vectors = [int]$obj.cpu_only_vectors
    }
    if ($null -ne $obj.PSObject.Properties['embedding_model']) {
        $out.EmbeddingModel = [string]$obj.embedding_model
    }
    $hits = @()
    if ($null -ne $obj.PSObject.Properties['results'] -and $null -ne $obj.results) {
        foreach ($r in @($obj.results)) {
            if ($null -eq $r) { continue }
            $fp = if ($null -ne $r.PSObject.Properties['file_path']) { [string]$r.file_path } else { '' }
            if ([string]::IsNullOrWhiteSpace($fp)) { continue }
            $hits += [pscustomobject]@{
                FilePath  = $fp
                StartLine = if ($null -ne $r.PSObject.Properties['start_line']) { [int]$r.start_line } else { 0 }
                Snippet   = if ($null -ne $r.PSObject.Properties['snippet']) { [string]$r.snippet } else { '' }
                Score     = if ($null -ne $r.PSObject.Properties['score']) { [double]$r.score } else { 0.0 }
            }
        }
    }
    $out.Hits = $hits
    return $out
}

# Return immediately when dot-sourced for unit tests.
if ($MyInvocation.InvocationName -eq '.') { return }

# ---------------------------------------------------------------------------
# Runtime setup
# ---------------------------------------------------------------------------

$baseUrl = Get-ArgusNormalizedBaseUrl $ServerUrl
if ([string]::IsNullOrWhiteSpace($DataDirectory)) {
    $DataDirectory = Join-Path $PSScriptRoot 'user-data'
}
$logsDir   = Join-Path $DataDirectory 'logs'
$logPath   = Join-Path $logsDir 'hud.log'
$cfgPath   = Join-Path $DataDirectory 'hud.json'
$iconPath  = Join-Path $PSScriptRoot 'RDNA2.ico'

# Single-instance mutex (Global\RDNA2ArgusHud, falling back to Local\ if denied).
$mutex = $null
$ownsMutex = $false
if (!$SmokeMode) {
    foreach ($mName in @('Global\RDNA2ArgusHud', 'Local\RDNA2ArgusHud')) {
        try {
            $createdNew = $false
            $mutex = New-Object Threading.Mutex($true, $mName, [ref]$createdNew)
            $ownsMutex = $createdNew
            break
        } catch [UnauthorizedAccessException] {
            continue
        }
    }
    if ($null -ne $mutex -and !$ownsMutex) {
        Write-ArgusHudLog $logPath 'already_running mutex held; exiting secondary instance'
        exit 0
    }
}

Write-ArgusHudLog $logPath ("state=Starting url={0} hidden={1} smoke={2} parent_pid={3}" -f $baseUrl, [bool]$Hidden, [bool]$SmokeMode, $ParentPid)

# Load WPF + WinForms assemblies.
Add-Type -AssemblyName PresentationFramework
Add-Type -AssemblyName PresentationCore
Add-Type -AssemblyName WindowsBase
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
Add-Type -AssemblyName System.Net.Http

# Win32 P/Invoke for WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW and PerMonitorV2 DPI.
if (!('Rdna2ArgusHud.Win32' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;

namespace Rdna2ArgusHud {
    public static class Win32 {
        public const int GWL_EXSTYLE = -20;
        public const long WS_EX_TOOLWINDOW = 0x00000080L;
        public const long WS_EX_NOACTIVATE = 0x08000000L;

        [DllImport("user32.dll", SetLastError = true)]
        private static extern IntPtr GetWindowLongPtr(IntPtr hWnd, int nIndex);

        [DllImport("user32.dll", SetLastError = true)]
        private static extern IntPtr SetWindowLongPtr(IntPtr hWnd, int nIndex, IntPtr dwNewLong);

        [DllImport("user32.dll", EntryPoint = "GetWindowLong", SetLastError = true)]
        private static extern int GetWindowLong32(IntPtr hWnd, int nIndex);

        [DllImport("user32.dll", EntryPoint = "SetWindowLong", SetLastError = true)]
        private static extern int SetWindowLong32(IntPtr hWnd, int nIndex, int dwNewLong);

        [DllImport("user32.dll")]
        public static extern bool SetProcessDpiAwarenessContext(IntPtr dpiContext);

        public static void EnablePerMonitorV2() {
            try { SetProcessDpiAwarenessContext(new IntPtr(-4)); } catch {}
        }

        public static void MakeNoActivateToolWindow(IntPtr hWnd) {
            if (hWnd == IntPtr.Zero) return;
            long ex;
            if (IntPtr.Size == 8) {
                ex = GetWindowLongPtr(hWnd, GWL_EXSTYLE).ToInt64();
                ex |= (WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE);
                SetWindowLongPtr(hWnd, GWL_EXSTYLE, new IntPtr(ex));
            } else {
                ex = GetWindowLong32(hWnd, GWL_EXSTYLE);
                ex |= (WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE);
                SetWindowLong32(hWnd, GWL_EXSTYLE, (int)ex);
            }
        }
    }
}
'@
}
[Rdna2ArgusHud.Win32]::EnablePerMonitorV2()

# HTTP client helper (always sends X-Argus-Hud: 1).
$script:HttpHandler = New-Object System.Net.Http.HttpClientHandler
$script:HttpClient  = New-Object System.Net.Http.HttpClient($script:HttpHandler)
$script:HttpClient.Timeout = [TimeSpan]::FromSeconds(4)
$script:Headers = Get-ArgusRequestHeaders $ApiKey
foreach ($hk in $script:Headers.Keys) {
    $null = $script:HttpClient.DefaultRequestHeaders.TryAddWithoutValidation($hk, [string]$script:Headers[$hk])
}

function Invoke-ArgusGet([string]$RelativePath, [int]$TimeoutSeconds = 3) {
    try {
        $cts = New-Object System.Threading.CancellationTokenSource($TimeoutSeconds * 1000)
        try {
            $resp = $script:HttpClient.GetAsync($baseUrl + $RelativePath, $cts.Token).GetAwaiter().GetResult()
            if (!$resp.IsSuccessStatusCode) { return $null }
            return $resp.Content.ReadAsStringAsync().GetAwaiter().GetResult()
        } finally {
            $cts.Dispose()
        }
    } catch {
        return $null
    }
}

function Invoke-ArgusPostJson([string]$RelativePath, $BodyObject, [int]$TimeoutSeconds = 5) {
    try {
        $json = $BodyObject | ConvertTo-Json -Depth 6 -Compress
        $content = New-Object System.Net.Http.StringContent($json, [Text.Encoding]::UTF8, 'application/json')
        $cts = New-Object System.Threading.CancellationTokenSource($TimeoutSeconds * 1000)
        try {
            $resp = $script:HttpClient.PostAsync($baseUrl + $RelativePath, $content, $cts.Token).GetAwaiter().GetResult()
            if (!$resp.IsSuccessStatusCode) { return $null }
            return $resp.Content.ReadAsStringAsync().GetAwaiter().GetResult()
        } finally {
            $cts.Dispose()
            $content.Dispose()
        }
    } catch {
        return $null
    }
}

# Read virtual screen bounds + persisted config.
$sLeft   = [System.Windows.SystemParameters]::VirtualScreenLeft
$sTop    = [System.Windows.SystemParameters]::VirtualScreenTop
$sWidth  = [System.Windows.SystemParameters]::VirtualScreenWidth
$sHeight = [System.Windows.SystemParameters]::VirtualScreenHeight
$script:HudConfig = Read-ArgusHudConfig $cfgPath $sLeft $sTop $sWidth $sHeight
if ($ShowBeforeActivity) { $script:HudConfig.show_before_activity = $true }

# Shared runtime state.
$script:State = 'Waiting'
$script:ActiveLatched = $false
$script:BubbleVisible = $false
$script:PanelOpen = $false
$script:LibraryOpen = $false
$script:LibraryBusy = $false
$script:Healthy = $false
$script:LastHealthOk = [DateTime]::UtcNow
$script:ActiveMissions = 0
$script:DodOpen = 0
$script:ModelAlias = ''
$script:SseFailures = 0
$script:UsePollFallback = $false
$script:LastPanelRefresh = [DateTime]::MinValue
$script:StartUtc = [DateTime]::UtcNow
$script:SseQueue = [System.Collections.Concurrent.ConcurrentQueue[object]]::new()
$script:SseStop = $false
$script:SseStatus = [hashtable]::Synchronized(@{
    failures  = 0
    connected = $false
    stop      = $false
    reader    = $null
    stream    = $null
    client    = $null
})

# ---------------------------------------------------------------------------
# Embedded XAML UI
# ---------------------------------------------------------------------------

$bubbleXaml = @'
<Window xmlns="http://schemas.microsoft.com/winfx/2006/xaml/presentation"
        xmlns:x="http://schemas.microsoft.com/winfx/2006/xaml"
        Title="Argus HUD"
        Width="52" Height="104"
        WindowStyle="None"
        AllowsTransparency="True"
        Background="Transparent"
        Topmost="True"
        ShowInTaskbar="False"
        ShowActivated="False"
        ResizeMode="NoResize">
    <Grid Width="52" Height="104" Background="Transparent">
        <StackPanel VerticalAlignment="Center" HorizontalAlignment="Center">
            <Border x:Name="LibraryBorder" Width="44" Height="44" CornerRadius="22"
                    Background="#E6141920" BorderBrush="#FF22C55E" BorderThickness="1.5"
                    HorizontalAlignment="Center" Margin="0,0,0,8"
                    Cursor="Hand" ToolTip="Library - search the archive and memory, drag to move">
                <Border.Effect>
                    <DropShadowEffect BlurRadius="8" ShadowDepth="1" Opacity="0.45" Color="Black"/>
                </Border.Effect>
                <TextBlock Text="L" FontFamily="Segoe UI" FontSize="16" FontWeight="Bold"
                           Foreground="White" HorizontalAlignment="Center" VerticalAlignment="Center"/>
            </Border>
            <Border x:Name="BubbleBorder" Width="44" Height="44" CornerRadius="22"
                    Background="#E6141920" BorderBrush="#FF3A82F6" BorderThickness="1.5"
                    HorizontalAlignment="Center"
                    Cursor="Hand" ToolTip="Argus - click to toggle panel, drag to move">
                <Border.Effect>
                    <DropShadowEffect BlurRadius="8" ShadowDepth="1" Opacity="0.45" Color="Black"/>
                </Border.Effect>
                <Grid>
                    <TextBlock x:Name="BubbleGlyph" Text="A" FontFamily="Segoe UI" FontSize="17"
                               FontWeight="Bold" Foreground="White"
                               HorizontalAlignment="Center" VerticalAlignment="Center"/>
                    <Border x:Name="BadgeBorder" MinWidth="18" Height="18" CornerRadius="9"
                            Background="#FF3B82F6" Padding="4,0"
                            HorizontalAlignment="Right" VerticalAlignment="Top"
                            Margin="0,-3,-3,0" Visibility="Collapsed">
                        <TextBlock x:Name="BadgeText" Text="0" FontSize="10" FontWeight="SemiBold"
                                   Foreground="White" HorizontalAlignment="Center" VerticalAlignment="Center"/>
                    </Border>
                </Grid>
            </Border>
        </StackPanel>
    </Grid>
</Window>
'@

$panelXaml = @'
<Window xmlns="http://schemas.microsoft.com/winfx/2006/xaml/presentation"
        xmlns:x="http://schemas.microsoft.com/winfx/2006/xaml"
        Title="Argus Panel"
        Width="320" Height="420"
        WindowStyle="None"
        AllowsTransparency="True"
        Background="Transparent"
        Topmost="True"
        ShowInTaskbar="False"
        ShowActivated="False"
        ResizeMode="NoResize">
    <Border CornerRadius="10" Background="#F512161C" BorderBrush="#FF2B3442" BorderThickness="1" Padding="10">
        <Grid>
            <Grid.RowDefinitions>
                <RowDefinition Height="Auto"/>
                <RowDefinition Height="*"/>
                <RowDefinition Height="Auto"/>
            </Grid.RowDefinitions>
            <DockPanel Grid.Row="0" Margin="0,0,0,8">
                <Ellipse x:Name="StatusDot" Width="8" Height="8" Fill="#FF22C55E" VerticalAlignment="Center" Margin="0,0,6,0"/>
                <TextBlock x:Name="HeaderTitle" Text="Argus" FontSize="13" FontWeight="SemiBold" Foreground="White" VerticalAlignment="Center"/>
                <TextBlock x:Name="ModelLabel" Text="" FontSize="11" Foreground="#FF9CA3AF" VerticalAlignment="Center" Margin="8,0,0,0" TextTrimming="CharacterEllipsis"/>
                <Button x:Name="ClosePanelBtn" Content="x" DockPanel.Dock="Right" Width="22" Height="22"
                        Background="Transparent" Foreground="#FF9CA3AF" BorderThickness="0" Cursor="Hand" HorizontalAlignment="Right"/>
            </DockPanel>
            <ScrollViewer Grid.Row="1" VerticalScrollBarVisibility="Auto">
                <StackPanel x:Name="ContentStack">
                    <TextBlock x:Name="DisconnectBanner" Text="runtime stopped" Foreground="#FFF87171"
                               FontSize="11" Margin="0,0,0,6" Visibility="Collapsed"/>
                    <TextBlock Text="ACTIVE MISSIONS" FontSize="10" FontWeight="SemiBold" Foreground="#FF9CA3AF" Margin="0,2,0,4"/>
                    <StackPanel x:Name="MissionsStack"/>
                    <TextBlock Text="DEFINITION OF DONE" FontSize="10" FontWeight="SemiBold" Foreground="#FF9CA3AF" Margin="0,10,0,4"/>
                    <TextBlock x:Name="DodSummary" Text="0 open" FontSize="11" Foreground="#FFD1D5DB" Margin="0,0,0,4"/>
                    <StackPanel x:Name="DodStack"/>
                    <TextBlock Text="ROUND TABLE BOARD" FontSize="10" FontWeight="SemiBold" Foreground="#FF9CA3AF" Margin="0,10,0,4"/>
                    <TextBlock x:Name="BoardSummary" Text="No board verdict yet." FontSize="11" Foreground="#FFD1D5DB" TextWrapping="Wrap"/>
                    <Button x:Name="OpenBoardInlineBtn" Content="Open board" Margin="0,4,0,0" HorizontalAlignment="Left"
                            Padding="8,2" FontSize="11" Background="#FF1F2937" Foreground="White" BorderBrush="#FF374151" Cursor="Hand"/>
                </StackPanel>
            </ScrollViewer>
            <StackPanel Grid.Row="2" Orientation="Horizontal" HorizontalAlignment="Right" Margin="0,8,0,0">
                <Button x:Name="RefreshBtn" Content="Refresh" Padding="8,3" Margin="0,0,4,0" FontSize="11"
                        Background="#FF1F2937" Foreground="White" BorderBrush="#FF374151" Cursor="Hand"/>
                <Button x:Name="OpenMissionsBtn" Content="Open missions UI" Padding="8,3" Margin="0,0,4,0" FontSize="11"
                        Background="#FF2563EB" Foreground="White" BorderThickness="0" Cursor="Hand"/>
                <Button x:Name="OpenBoardBtn" Content="Open board" Padding="8,3" FontSize="11"
                        Background="#FF1F2937" Foreground="White" BorderBrush="#FF374151" Cursor="Hand"/>
            </StackPanel>
        </Grid>
    </Border>
</Window>
'@

$libraryXaml = @'
<Window xmlns="http://schemas.microsoft.com/winfx/2006/xaml/presentation"
        xmlns:x="http://schemas.microsoft.com/winfx/2006/xaml"
        Title="Library Panel"
        Width="380" Height="480"
        WindowStyle="None"
        AllowsTransparency="True"
        Background="Transparent"
        Topmost="True"
        ShowInTaskbar="False"
        ResizeMode="NoResize">
    <Border CornerRadius="10" Background="#F512161C" BorderBrush="#FF2B3442" BorderThickness="1" Padding="10">
        <Grid>
            <Grid.RowDefinitions>
                <RowDefinition Height="Auto"/>
                <RowDefinition Height="Auto"/>
                <RowDefinition Height="*"/>
                <RowDefinition Height="Auto"/>
            </Grid.RowDefinitions>
            <DockPanel Grid.Row="0" Margin="0,0,0,8">
                <Ellipse x:Name="LibraryStatusDot" Width="8" Height="8" Fill="#FF22C55E" VerticalAlignment="Center" Margin="0,0,6,0"/>
                <TextBlock Text="Library" FontSize="13" FontWeight="SemiBold" Foreground="White" VerticalAlignment="Center"/>
                <Button x:Name="CloseLibraryBtn" Content="x" DockPanel.Dock="Right" Width="22" Height="22"
                        Background="Transparent" Foreground="#FF9CA3AF" BorderThickness="0" Cursor="Hand" HorizontalAlignment="Right"/>
            </DockPanel>
            <Grid Grid.Row="1" Margin="0,0,0,6">
                <Grid.ColumnDefinitions>
                    <ColumnDefinition Width="*"/>
                    <ColumnDefinition Width="Auto"/>
                    <ColumnDefinition Width="Auto"/>
                </Grid.ColumnDefinitions>
                <TextBox x:Name="LibraryQueryBox" Grid.Column="0" Height="26" Padding="6,2" FontSize="12"
                         Background="#FF0B0F14" Foreground="White" BorderBrush="#FF374151" BorderThickness="1"
                         VerticalContentAlignment="Center" ToolTip="Search the indexed workspace and memory"/>
                <Button x:Name="LibrarySearchBtn" Grid.Column="1" Content="Search" Margin="4,0,0,0" Padding="8,2" FontSize="11"
                        Background="#FF2563EB" Foreground="White" BorderThickness="0" Cursor="Hand"/>
                <Button x:Name="LibraryReasonBtn" Grid.Column="2" Content="Reason" Margin="4,0,0,0" Padding="6,2" FontSize="11"
                        Background="#FF1F2937" Foreground="White" BorderBrush="#FF374151" Cursor="Hand"
                        ToolTip="Force the memory query to deliberate with the CPU reasoning helper"/>
            </Grid>
            <ScrollViewer Grid.Row="2" VerticalScrollBarVisibility="Auto">
                <StackPanel>
                    <TextBlock x:Name="LibraryStatusText" Text="Search the indexed workspace and memory." FontSize="11" Foreground="#FF9CA3AF" TextWrapping="Wrap"/>
                    <TextBlock x:Name="LibraryAnswerLabel" Text="MEMORY ANSWER" FontSize="10" FontWeight="SemiBold" Foreground="#FF9CA3AF" Margin="0,8,0,4"/>
                    <TextBlock x:Name="LibraryMemoryAnswer" Text="-" FontSize="11" Foreground="#FFD1D5DB" TextWrapping="Wrap"/>
                    <TextBlock Text="SOURCES" FontSize="10" FontWeight="SemiBold" Foreground="#FF9CA3AF" Margin="0,10,0,4"/>
                    <StackPanel x:Name="LibraryHitsStack"/>
                </StackPanel>
            </ScrollViewer>
            <TextBlock Grid.Row="3" Text="Copy ref puts @file#Lline on the clipboard for any client's prompt." FontSize="10" Foreground="#FF6B7280" Margin="0,8,0,0" TextWrapping="Wrap"/>
        </Grid>
    </Border>
</Window>
'@

$bubbleReader = New-Object System.Xml.XmlNodeReader ([xml]$bubbleXaml)
$bubbleWin = [Windows.Markup.XamlReader]::Load($bubbleReader)
$bubbleBorder = $bubbleWin.FindName('BubbleBorder')
$libraryBorder = $bubbleWin.FindName('LibraryBorder')
$badgeBorder  = $bubbleWin.FindName('BadgeBorder')
$badgeText    = $bubbleWin.FindName('BadgeText')

$panelReader = New-Object System.Xml.XmlNodeReader ([xml]$panelXaml)
$panelWin = [Windows.Markup.XamlReader]::Load($panelReader)
$statusDot          = $panelWin.FindName('StatusDot')
$modelLabel         = $panelWin.FindName('ModelLabel')
$closePanelBtn      = $panelWin.FindName('ClosePanelBtn')
$disconnectBanner   = $panelWin.FindName('DisconnectBanner')
$missionsStack      = $panelWin.FindName('MissionsStack')
$dodSummary         = $panelWin.FindName('DodSummary')
$dodStack           = $panelWin.FindName('DodStack')
$boardSummary       = $panelWin.FindName('BoardSummary')
$openBoardInlineBtn = $panelWin.FindName('OpenBoardInlineBtn')
$refreshBtn         = $panelWin.FindName('RefreshBtn')
$openMissionsBtn    = $panelWin.FindName('OpenMissionsBtn')
$openBoardBtn       = $panelWin.FindName('OpenBoardBtn')

$libraryReader          = New-Object System.Xml.XmlNodeReader ([xml]$libraryXaml)
$libraryWin             = [Windows.Markup.XamlReader]::Load($libraryReader)
$libraryStatusDot       = $libraryWin.FindName('LibraryStatusDot')
$closeLibraryBtn        = $libraryWin.FindName('CloseLibraryBtn')
$libraryQueryBox        = $libraryWin.FindName('LibraryQueryBox')
$librarySearchBtn       = $libraryWin.FindName('LibrarySearchBtn')
$libraryReasonBtn       = $libraryWin.FindName('LibraryReasonBtn')
$libraryAnswerLabel     = $libraryWin.FindName('LibraryAnswerLabel')
$libraryStatusText      = $libraryWin.FindName('LibraryStatusText')
$libraryMemoryAnswer    = $libraryWin.FindName('LibraryMemoryAnswer')
$libraryHitsStack       = $libraryWin.FindName('LibraryHitsStack')

$bubbleWin.Left = [double]$script:HudConfig.left
$bubbleWin.Top  = [double]$script:HudConfig.top

$script:BrushBlue  = (New-Object System.Windows.Media.BrushConverter).ConvertFromString('#FF3A82F6')
$script:BrushGrey  = (New-Object System.Windows.Media.BrushConverter).ConvertFromString('#FF6B7280')
$script:BrushGreen = (New-Object System.Windows.Media.BrushConverter).ConvertFromString('#FF22C55E')
$script:BrushRed   = (New-Object System.Windows.Media.BrushConverter).ConvertFromString('#FFEF4444')
$script:BrushText  = (New-Object System.Windows.Media.BrushConverter).ConvertFromString('#FFE5E7EB')
$script:BrushMuted = (New-Object System.Windows.Media.BrushConverter).ConvertFromString('#FF9CA3AF')
$script:BrushBtnBg = (New-Object System.Windows.Media.BrushConverter).ConvertFromString('#FF1F2937')
$script:BrushBtnBd = (New-Object System.Windows.Media.BrushConverter).ConvertFromString('#FF374151')

function Apply-NoActivate($Win) {
    $helper = New-Object System.Windows.Interop.WindowInteropHelper($Win)
    [Rdna2ArgusHud.Win32]::MakeNoActivateToolWindow($helper.Handle)
}

$bubbleWin.Add_SourceInitialized({ Apply-NoActivate $bubbleWin })
$panelWin.Add_SourceInitialized({ Apply-NoActivate $panelWin })

function Clamp-AndSavePosition {
    $vl = [System.Windows.SystemParameters]::VirtualScreenLeft
    $vt = [System.Windows.SystemParameters]::VirtualScreenTop
    $vw = [System.Windows.SystemParameters]::VirtualScreenWidth
    $vh = [System.Windows.SystemParameters]::VirtualScreenHeight
    $pos = Clamp-ArgusPosition $bubbleWin.Left $bubbleWin.Top 52 104 $vl $vt $vw $vh
    $bubbleWin.Left = $pos.Left
    $bubbleWin.Top  = $pos.Top
    $script:HudConfig.left = [double]$pos.Left
    $script:HudConfig.top  = [double]$pos.Top
    $script:HudConfig.panel_open = [bool]$script:PanelOpen
    Write-ArgusHudConfig $cfgPath $script:HudConfig
}

function Position-PanelNearBubble {
    $vl = [System.Windows.SystemParameters]::VirtualScreenLeft
    $vt = [System.Windows.SystemParameters]::VirtualScreenTop
    $vw = [System.Windows.SystemParameters]::VirtualScreenWidth
    $vh = [System.Windows.SystemParameters]::VirtualScreenHeight
    $targetLeft = $bubbleWin.Left - 320 + 52
    $targetTop  = $bubbleWin.Top - 420 - 8
    if ($targetTop -lt $vt) { $targetTop = $bubbleWin.Top + 108 }
    $pos = Clamp-ArgusPosition $targetLeft $targetTop 320 420 $vl $vt $vw $vh
    $panelWin.Left = $pos.Left
    $panelWin.Top  = $pos.Top
}

function Position-LibraryNearBubble {
    $vl = [System.Windows.SystemParameters]::VirtualScreenLeft
    $vt = [System.Windows.SystemParameters]::VirtualScreenTop
    $vw = [System.Windows.SystemParameters]::VirtualScreenWidth
    $vh = [System.Windows.SystemParameters]::VirtualScreenHeight
    $targetLeft = $bubbleWin.Left - 380 + 52
    $targetTop  = $bubbleWin.Top - 480 - 8
    if ($targetTop -lt $vt) { $targetTop = $bubbleWin.Top + 108 }
    $pos = Clamp-ArgusPosition $targetLeft $targetTop 380 480 $vl $vt $vw $vh
    $libraryWin.Left = $pos.Left
    $libraryWin.Top  = $pos.Top
}

function Open-WebUi([string]$Suffix = '#/') {
    try { Start-Process ($baseUrl + '/' + $Suffix.TrimStart('/')) } catch {}
}

function Update-BadgeUi {
    $txt = Get-ArgusBadgeText $script:ActiveMissions $script:DodOpen
    if ([string]::IsNullOrEmpty($txt)) {
        $badgeBorder.Visibility = [System.Windows.Visibility]::Collapsed
    } else {
        $badgeText.Text = $txt
        $badgeBorder.Visibility = [System.Windows.Visibility]::Visible
    }
}

function Update-ArgusTrayText {
    # Tray tooltip mirrors live state (state + model alias) independent of
    # bubble visibility. NotifyIcon.Text is capped at 63 characters.
    if ($null -eq $script:TrayIcon) { return }
    $alias = [string]$script:ModelAlias
    $text = if ($alias) { "Argus - {0} - {1}" -f $script:State, $alias } else { "Argus - {0}" -f $script:State }
    if ($text.Length -gt 63) { $text = $text.Substring(0, 60) + '...' }
    if ($script:TrayIcon.Text -cne $text) {
        $script:TrayIcon.Text = $text
        Write-ArgusHudLog $logPath ("tray_text={0}" -f $text)
    }
}

function Show-Bubble([string]$Reason) {
    if (!$script:BubbleVisible) {
        $script:BubbleVisible = $true
        $script:State = 'Active'
        if (!$Hidden -and !$SmokeMode) {
            $bubbleWin.Show()
            Apply-NoActivate $bubbleWin
        }
        Write-ArgusHudLog $logPath ("bubble=shown state=Active reason={0}" -f $Reason)
        Update-ArgusTrayText
    }
}

function Hide-Bubble([string]$Reason) {
    if ($script:BubbleVisible) {
        $script:BubbleVisible = $false
        $script:PanelOpen = $false
        $script:LibraryOpen = $false
        if (!$Hidden -and !$SmokeMode) {
            $panelWin.Hide()
            $libraryWin.Hide()
            $bubbleWin.Hide()
        }
        Write-ArgusHudLog $logPath ("bubble=hidden reason={0}" -f $Reason)
        Update-ArgusTrayText
    }
}

function Refresh-PanelData {
    $script:LastPanelRefresh = [DateTime]::UtcNow
    $argusRaw = Invoke-ArgusGet '/v1/runtime?op=argus' 4
    $dodRaw   = Invoke-ArgusGet '/v1/runtime?op=definition-of-done' 4
    $propsRaw = Invoke-ArgusGet '/props' 2
    Write-ArgusHudLog $logPath ("panel_refresh argus_ok={0} dod_ok={1}" -f ($null -ne $argusRaw), ($null -ne $dodRaw))

    if ($propsRaw) {
        try {
            $pObj = $propsRaw | ConvertFrom-Json
            if ($null -ne $pObj.PSObject.Properties['model_alias']) {
                $script:ModelAlias = [string]$pObj.model_alias
            }
        } catch {}
    }
    $modelLabel.Text = Get-ArgusTruncatedText $script:ModelAlias 26
    Update-ArgusTrayText

    $missionsStack.Children.Clear()
    $dodStack.Children.Clear()

    if ($argusRaw) {
        try {
            $aObj = $argusRaw | ConvertFrom-Json
            $missions = @()
            if ($null -ne $aObj.PSObject.Properties['missions'] -and $null -ne $aObj.missions) {
                $missions = @($aObj.missions)
            }
            if ($null -ne $aObj.PSObject.Properties['counts'] -and $null -ne $aObj.counts) {
                $script:ActiveMissions = [int]$aObj.counts.active_missions
            }
            if ($missions.Count -eq 0) {
                $tb = New-Object System.Windows.Controls.TextBlock
                $tb.Text = 'No active missions.'
                $tb.Foreground = $script:BrushMuted
                $tb.FontSize = 11
                [void]$missionsStack.Children.Add($tb)
            } else {
                foreach ($m in ($missions | Select-Object -First 6)) {
                    $card = New-Object System.Windows.Controls.Border
                    $card.BorderBrush = $script:BrushBtnBd
                    $card.BorderThickness = New-Object System.Windows.Thickness(1)
                    $card.CornerRadius = New-Object System.Windows.CornerRadius(6)
                    $card.Padding = New-Object System.Windows.Thickness(6)
                    $card.Margin = New-Object System.Windows.Thickness(0, 0, 0, 4)
                    $sp = New-Object System.Windows.Controls.StackPanel

                    $title = New-Object System.Windows.Controls.TextBlock
                    $goalText = if ($null -ne $m.PSObject.Properties['goal']) { [string]$m.goal } else { [string]$m.id }
                    $title.Text = Get-ArgusTruncatedText $goalText 46
                    $title.Foreground = $script:BrushText
                    $title.FontSize = 11
                    $title.FontWeight = [System.Windows.FontWeights]::SemiBold
                    [void]$sp.Children.Add($title)

                    $meta = New-Object System.Windows.Controls.TextBlock
                    $mState = if ($null -ne $m.PSObject.Properties['state']) { [string]$m.state } else { 'unknown' }
                    $mId = [string]$m.id
                    $meta.Text = "$mState - $mId"
                    $meta.Foreground = $script:BrushMuted
                    $meta.FontSize = 10
                    [void]$sp.Children.Add($meta)

                    $btnRow = New-Object System.Windows.Controls.StackPanel
                    $btnRow.Orientation = [System.Windows.Controls.Orientation]::Horizontal
                    $btnRow.Margin = New-Object System.Windows.Thickness(0, 4, 0, 0)

                    $runBtn = New-Object System.Windows.Controls.Button
                    $runBtn.Content = 'Run'
                    $runBtn.Tag = $mId
                    $runBtn.Padding = New-Object System.Windows.Thickness(6, 1, 6, 1)
                    $runBtn.Margin = New-Object System.Windows.Thickness(0, 0, 4, 0)
                    $runBtn.FontSize = 10
                    $runBtn.Background = $script:BrushBtnBg
                    $runBtn.Foreground = $script:BrushText
                    $runBtn.BorderBrush = $script:BrushBtnBd
                    $runBtn.Add_Click({
                        param($sender, $e)
                        $mid = [string]$sender.Tag
                        $null = Invoke-ArgusPostJson '/v1/runtime' @{ op = 'argus'; params = @{ op = 'run'; role = 'manager'; mission_id = $mid } }
                        Refresh-PanelData
                    })
                    [void]$btnRow.Children.Add($runBtn)

                    $stopBtn = New-Object System.Windows.Controls.Button
                    $stopBtn.Content = 'Stop'
                    $stopBtn.Tag = $mId
                    $stopBtn.Padding = New-Object System.Windows.Thickness(6, 1, 6, 1)
                    $stopBtn.Margin = New-Object System.Windows.Thickness(0, 0, 4, 0)
                    $stopBtn.FontSize = 10
                    $stopBtn.Background = $script:BrushBtnBg
                    $stopBtn.Foreground = $script:BrushText
                    $stopBtn.BorderBrush = $script:BrushBtnBd
                    $stopBtn.Add_Click({
                        param($sender, $e)
                        $mid = [string]$sender.Tag
                        $null = Invoke-ArgusPostJson '/v1/runtime' @{ op = 'argus'; params = @{ op = 'abort'; role = 'manager'; mission_id = $mid; reason = 'stopped from Argus HUD' } }
                        Refresh-PanelData
                    })
                    [void]$btnRow.Children.Add($stopBtn)

                    $openBtn = New-Object System.Windows.Controls.Button
                    $openBtn.Content = 'Open in web UI'
                    $openBtn.Padding = New-Object System.Windows.Thickness(6, 1, 6, 1)
                    $openBtn.FontSize = 10
                    $openBtn.Background = $script:BrushBtnBg
                    $openBtn.Foreground = $script:BrushText
                    $openBtn.BorderBrush = $script:BrushBtnBd
                    $openBtn.Add_Click({ Open-WebUi '#/' })
                    [void]$btnRow.Children.Add($openBtn)

                    $expandBtn = New-Object System.Windows.Controls.Button
                    $expandBtn.Content = 'Expand'
                    $firstMember = ''
                    if ($null -ne $m.PSObject.Properties['round_table'] -and $null -ne $m.round_table -and $null -ne $m.round_table.PSObject.Properties['models'] -and @($m.round_table.models).Count -gt 0) {
                        $firstMember = [string](@($m.round_table.models)[0])
                    }
                    $expandSuffix = '?argus_mission=' + [System.Uri]::EscapeDataString($mId)
                    if (![string]::IsNullOrWhiteSpace($firstMember)) {
                        $expandSuffix += '&argus_member=' + [System.Uri]::EscapeDataString($firstMember)
                    }
                    $expandBtn.Tag = $expandSuffix
                    $expandBtn.ToolTip = "Open mission $mId in the web UI at the expanded member tab"
                    $expandBtn.Padding = New-Object System.Windows.Thickness(6, 1, 6, 1)
                    $expandBtn.Margin = New-Object System.Windows.Thickness(0, 0, 4, 0)
                    $expandBtn.FontSize = 10
                    $expandBtn.Background = $script:BrushBtnBg
                    $expandBtn.Foreground = $script:BrushText
                    $expandBtn.BorderBrush = $script:BrushBtnBd
                    $expandBtn.Add_Click({
                        param($sender, $e)
                        Open-WebUi ([string]$sender.Tag)
                    })
                    [void]$btnRow.Children.Add($expandBtn)

                    [void]$sp.Children.Add($btnRow)

                    $taskRaw = Invoke-ArgusPostJson '/v1/runtime' @{ op = 'task_list'; params = @{ mission_id = $mId } } 2
                    if ($taskRaw) {
                        try {
                            $tObj = $taskRaw | ConvertFrom-Json
                            $taskList = @()
                            if ($null -ne $tObj.PSObject.Properties['tasks'] -and $null -ne $tObj.tasks) {
                                $taskList = @($tObj.tasks)
                            } elseif ($null -ne $tObj.PSObject.Properties['result'] -and $null -ne $tObj.result -and $null -ne $tObj.result.PSObject.Properties['tasks']) {
                                $taskList = @($tObj.result.tasks)
                            }
                            foreach ($bt in ($taskList | Select-Object -First 3)) {
                                $btId = if ($null -ne $bt.PSObject.Properties['task_id']) { [string]$bt.task_id } elseif ($null -ne $bt.PSObject.Properties['id']) { [string]$bt.id } else { '' }
                                if ([string]::IsNullOrWhiteSpace($btId)) { continue }
                                $btState = if ($null -ne $bt.PSObject.Properties['state']) { [string]$bt.state } elseif ($null -ne $bt.PSObject.Properties['status']) { [string]$bt.status } else { 'unknown' }
                                $btOwner = if ($null -ne $bt.PSObject.Properties['owner']) { [string]$bt.owner } else { '' }
                                $btRow = New-Object System.Windows.Controls.StackPanel
                                $btRow.Orientation = [System.Windows.Controls.Orientation]::Horizontal
                                $btRow.Margin = New-Object System.Windows.Thickness(0, 2, 0, 0)
                                $btLabel = New-Object System.Windows.Controls.TextBlock
                                $btLabel.Text = Get-ArgusTruncatedText "$btState $btId $btOwner" 34
                                $btLabel.Foreground = $script:BrushMuted
                                $btLabel.FontSize = 10
                                $btLabel.Margin = New-Object System.Windows.Thickness(0, 0, 4, 0)
                                [void]$btRow.Children.Add($btLabel)
                                $stopTaskBtn = New-Object System.Windows.Controls.Button
                                $stopTaskBtn.Content = 'Stop task'
                                $stopTaskBtn.Tag = $btId
                                $stopTaskBtn.Padding = New-Object System.Windows.Thickness(6, 1, 6, 1)
                                $stopTaskBtn.FontSize = 10
                                $stopTaskBtn.Background = $script:BrushBtnBg
                                $stopTaskBtn.Foreground = $script:BrushText
                                $stopTaskBtn.BorderBrush = $script:BrushBtnBd
                                $stopTaskBtn.Add_Click({
                                    param($sender, $e)
                                    $tid = [string]$sender.Tag
                                    $null = Invoke-ArgusPostJson '/v1/runtime' @{ op = 'task_cancel'; params = @{ task_id = $tid; reason = 'stopped from Argus HUD' } } 3
                                    Refresh-PanelData
                                })
                                [void]$btRow.Children.Add($stopTaskBtn)
                                [void]$sp.Children.Add($btRow)
                            }
                        } catch {}
                    }
                    $card.Child = $sp
                    [void]$missionsStack.Children.Add($card)
                }
            }
        } catch {}
    }

    if ($dodRaw) {
        try {
            $dObj = $dodRaw | ConvertFrom-Json
            $dodRoot = if ($null -ne $dObj.PSObject.Properties['definition_of_done']) { $dObj.definition_of_done } else { $dObj }
            $openCount = if ($null -ne $dodRoot.PSObject.Properties['open']) { [int]$dodRoot.open } else { 0 }
            $totalCount = if ($null -ne $dodRoot.PSObject.Properties['count']) { [int]$dodRoot.count } else { 0 }
            $script:DodOpen = $openCount
            $dodSummary.Text = "$openCount open / $totalCount total"
            $tasks = @()
            if ($null -ne $dodRoot.PSObject.Properties['tasks'] -and $null -ne $dodRoot.tasks) {
                $tasks = @($dodRoot.tasks)
            }
            foreach ($t in ($tasks | Select-Object -First 4)) {
                $row = New-Object System.Windows.Controls.DockPanel
                $row.Margin = New-Object System.Windows.Thickness(0, 0, 0, 2)
                $ovrBtn = New-Object System.Windows.Controls.Button
                $ovrBtn.Content = 'Override'
                $ovrBtn.FontSize = 10
                $ovrBtn.Padding = New-Object System.Windows.Thickness(5, 0, 5, 0)
                $ovrBtn.Background = $script:BrushBtnBg
                $ovrBtn.Foreground = $script:BrushText
                $ovrBtn.BorderBrush = $script:BrushBtnBd
                [System.Windows.Controls.DockPanel]::SetDock($ovrBtn, [System.Windows.Controls.Dock]::Right)
                $ovrBtn.Add_Click({ Open-WebUi '#/' })
                [void]$row.Children.Add($ovrBtn)
                $tb = New-Object System.Windows.Controls.TextBlock
                $tid = if ($null -ne $t.PSObject.Properties['task_id']) { [string]$t.task_id } else { 'task' }
                $tv  = if ($null -ne $t.PSObject.Properties['verdict']) { [string]$t.verdict } else { 'pending' }
                $tb.Text = (Get-ArgusTruncatedText "$tid ($tv)" 38)
                $tb.Foreground = $script:BrushText
                $tb.FontSize = 11
                $tb.VerticalAlignment = [System.Windows.VerticalAlignment]::Center
                [void]$row.Children.Add($tb)
                [void]$dodStack.Children.Add($row)
            }
        } catch {}
    }

    $boardRaw = Invoke-ArgusPostJson '/v1/runtime' @{ op = 'board'; params = @{ action = 'last' } } 2
    if ($boardRaw) {
        try {
            $bObj = $boardRaw | ConvertFrom-Json
            if ($null -ne $bObj.PSObject.Properties['selected_answer'] -and ![string]::IsNullOrWhiteSpace([string]$bObj.selected_answer)) {
                $boardSummary.Text = Get-ArgusTruncatedText ([string]$bObj.selected_answer) 110
            } else {
                $boardSummary.Text = 'No board verdict yet.'
            }
        } catch {}
    }
    Update-BadgeUi
}

function Toggle-Panel {
    if ($script:PanelOpen) {
        $script:PanelOpen = $false
        if (!$Hidden -and !$SmokeMode) { $panelWin.Hide() }
        Write-ArgusHudLog $logPath 'panel=closed'
    } else {
        Show-Bubble 'panel_toggle'
        if ($script:LibraryOpen) {
            $script:LibraryOpen = $false
            if (!$Hidden -and !$SmokeMode) { $libraryWin.Hide() }
            Write-ArgusHudLog $logPath 'library=closed'
        }
        $script:PanelOpen = $true
        if (!$Hidden -and !$SmokeMode) {
            Position-PanelNearBubble
            $panelWin.Show()
            Apply-NoActivate $panelWin
        }
        Write-ArgusHudLog $logPath 'panel=opened'
        Refresh-PanelData
    }
    $script:HudConfig.panel_open = [bool]$script:PanelOpen
    Write-ArgusHudConfig $cfgPath $script:HudConfig
}

function Toggle-LibraryPanel {
    if ($script:LibraryOpen) {
        $script:LibraryOpen = $false
        if (!$Hidden -and !$SmokeMode) { $libraryWin.Hide() }
        Write-ArgusHudLog $logPath 'library=closed'
        return
    }
    Show-Bubble 'library_toggle'
    if ($script:PanelOpen) {
        $script:PanelOpen = $false
        if (!$Hidden -and !$SmokeMode) { $panelWin.Hide() }
        Write-ArgusHudLog $logPath 'panel=closed'
    }
    $script:LibraryOpen = $true
    if (!$Hidden -and !$SmokeMode) {
        Position-LibraryNearBubble
        $libraryWin.Show()
    }
    Write-ArgusHudLog $logPath 'library=opened'
    $libraryQueryBox.Focus() | Out-Null
}

function Search-Library([switch]$Deliberate) {
    if ($script:LibraryBusy) { return }
    $q = [string]$libraryQueryBox.Text
    if ([string]::IsNullOrWhiteSpace($q)) { return }
    $script:LibraryBusy = $true
    $libraryStatusText.Text = 'Searching...'
    try {
        $params = @{ query = $q.Trim(); limit = 8 }
        if ($Deliberate) { $params.deliberate = $true }
        $raw = Invoke-ArgusPostJson '/v1/runtime' @{ op = 'index.search'; params = $params } 60
        if ($null -eq $raw) {
            $libraryStatusText.Text = 'Search failed: the runtime did not answer.'
            return
        }
        $parsed = ConvertFrom-LibrarySearchJson $raw
        $libraryMemoryAnswer.Text = if ([string]::IsNullOrWhiteSpace($parsed.MemoryAnswer)) { '-' } else { $parsed.MemoryAnswer }
        $libraryAnswerLabel.Text = if ($parsed.Path -eq 'deliberate') { 'MEMORY ANSWER - CPU helper synthesis' } elseif ($parsed.Path -eq 'fast') { 'MEMORY ANSWER - best source excerpt' } else { 'MEMORY ANSWER' }
        $libraryStatusText.Text = ('path={0} vectors={1} - {2} source(s)' -f $(if ($parsed.Path) { $parsed.Path } else { '-' }), $parsed.Vectors, @($parsed.Hits).Count)
        $libraryHitsStack.Children.Clear()
        foreach ($hit in $parsed.Hits) {
            $card = New-Object System.Windows.Controls.Border
            $card.BorderBrush = $script:BrushBtnBd
            $card.BorderThickness = New-Object System.Windows.Thickness(1)
            $card.CornerRadius = New-Object System.Windows.CornerRadius(6)
            $card.Padding = New-Object System.Windows.Thickness(6)
            $card.Margin = New-Object System.Windows.Thickness(0, 0, 0, 4)
            $sp = New-Object System.Windows.Controls.StackPanel

            $title = New-Object System.Windows.Controls.TextBlock
            $title.Text = Get-ArgusTruncatedText ($hit.FilePath + '#L' + $hit.StartLine) 56
            $title.Foreground = $script:BrushText
            $title.FontSize = 11
            $title.FontWeight = [System.Windows.FontWeights]::SemiBold
            [void]$sp.Children.Add($title)

            if (![string]::IsNullOrWhiteSpace($hit.Snippet)) {
                $snip = New-Object System.Windows.Controls.TextBlock
                $snip.Text = Get-ArgusTruncatedText $hit.Snippet 150
                $snip.Foreground = $script:BrushMuted
                $snip.FontSize = 10
                $snip.TextWrapping = [System.Windows.TextWrapping]::Wrap
                [void]$sp.Children.Add($snip)
            }

            $row = New-Object System.Windows.Controls.StackPanel
            $row.Orientation = [System.Windows.Controls.Orientation]::Horizontal
            $row.Margin = New-Object System.Windows.Thickness(0, 4, 0, 0)

            $copyBtn = New-Object System.Windows.Controls.Button
            $copyBtn.Content = 'Copy ref'
            $copyBtn.Tag = (Get-LibraryReference $hit.FilePath $hit.StartLine)
            $copyBtn.Padding = New-Object System.Windows.Thickness(6, 1, 6, 1)
            $copyBtn.Margin = New-Object System.Windows.Thickness(0, 0, 4, 0)
            $copyBtn.FontSize = 10
            $copyBtn.Background = $script:BrushBtnBg
            $copyBtn.Foreground = $script:BrushText
            $copyBtn.BorderBrush = $script:BrushBtnBd
            $copyBtn.Add_Click({
                param($sender, $e)
                try {
                    [System.Windows.Clipboard]::SetText([string]$sender.Tag)
                    $libraryStatusText.Text = 'Copied ' + [string]$sender.Tag
                } catch {
                    $libraryStatusText.Text = 'Clipboard unavailable.'
                }
            })
            [void]$row.Children.Add($copyBtn)

            $openBtn = New-Object System.Windows.Controls.Button
            $openBtn.Content = 'Open'
            $openBtn.Tag = (Resolve-LibraryPath $hit.FilePath)
            $openBtn.Padding = New-Object System.Windows.Thickness(6, 1, 6, 1)
            $openBtn.FontSize = 10
            $openBtn.Background = $script:BrushBtnBg
            $openBtn.Foreground = $script:BrushText
            $openBtn.BorderBrush = $script:BrushBtnBd
            $openBtn.Add_Click({
                param($sender, $e)
                try { Start-Process ([string]$sender.Tag) } catch {}
            })
            [void]$row.Children.Add($openBtn)

            [void]$sp.Children.Add($row)
            $card.Child = $sp
            [void]$libraryHitsStack.Children.Add($card)
        }
        Write-ArgusHudLog $logPath ("library_search hits={0} query_len={1}" -f @($parsed.Hits).Count, $q.Length)
    } finally {
        $script:LibraryBusy = $false
    }
}

# Wire panel buttons.
$closePanelBtn.Add_Click({
    $script:PanelOpen = $false
    if (!$Hidden -and !$SmokeMode) { $panelWin.Hide() }
    Write-ArgusHudLog $logPath 'panel=closed'
})
$refreshBtn.Add_Click({ Refresh-PanelData })
$openMissionsBtn.Add_Click({ Open-WebUi '#/' })
$openBoardBtn.Add_Click({ Open-WebUi '#/' })
$openBoardInlineBtn.Add_Click({ Open-WebUi '#/' })

# Wire library panel controls.
$closeLibraryBtn.Add_Click({
    $script:LibraryOpen = $false
    if (!$Hidden -and !$SmokeMode) { $libraryWin.Hide() }
    Write-ArgusHudLog $logPath 'library=closed'
})
$librarySearchBtn.Add_Click({ Search-Library })
$libraryReasonBtn.Add_Click({ Search-Library -Deliberate })
$libraryQueryBox.Add_KeyDown({
    param($sender, $e)
    if ($e.Key -eq [System.Windows.Input.Key]::Enter) { Search-Library }
})

# Bubble drag + click / double-click + right-click menu.
$script:DragStart = $null
$script:WasDragged = $false
$bubbleBorder.Add_MouseLeftButtonDown({
    param($sender, $e)
    if ($e.ClickCount -ge 2) {
        if (!$script:PanelOpen) { Toggle-Panel }
        return
    }
    $script:DragStart = $e.GetPosition($bubbleWin)
    $script:WasDragged = $false
    $bubbleBorder.CaptureMouse() | Out-Null
})
$bubbleBorder.Add_MouseMove({
    param($sender, $e)
    if ($null -ne $script:DragStart -and $e.LeftButton -eq [System.Windows.Input.MouseButtonState]::Pressed) {
        $cur = $e.GetPosition($bubbleWin)
        $dx = $cur.X - $script:DragStart.X
        $dy = $cur.Y - $script:DragStart.Y
        if ([math]::Abs($dx) -gt 3 -or [math]::Abs($dy) -gt 3) {
            $script:WasDragged = $true
            $bubbleWin.Left += $dx
            $bubbleWin.Top  += $dy
            if ($script:PanelOpen) { Position-PanelNearBubble }
        }
    }
})
$bubbleBorder.Add_MouseLeftButtonUp({
    param($sender, $e)
    $bubbleBorder.ReleaseMouseCapture()
    if ($script:WasDragged) {
        Clamp-AndSavePosition
    } else {
        Toggle-Panel
    }
    $script:DragStart = $null
})

# The library bubble shares the drag; its click toggles the library panel.
$libraryBorder.Add_MouseLeftButtonDown({
    param($sender, $e)
    if ($e.ClickCount -ge 2) {
        if (!$script:LibraryOpen) { Toggle-LibraryPanel }
        return
    }
    $script:DragStart = $e.GetPosition($bubbleWin)
    $script:WasDragged = $false
    $libraryBorder.CaptureMouse() | Out-Null
})
$libraryBorder.Add_MouseMove({
    param($sender, $e)
    if ($null -ne $script:DragStart -and $e.LeftButton -eq [System.Windows.Input.MouseButtonState]::Pressed) {
        $cur = $e.GetPosition($bubbleWin)
        $dx = $cur.X - $script:DragStart.X
        $dy = $cur.Y - $script:DragStart.Y
        if ([math]::Abs($dx) -gt 3 -or [math]::Abs($dy) -gt 3) {
            $script:WasDragged = $true
            $bubbleWin.Left += $dx
            $bubbleWin.Top  += $dy
            if ($script:PanelOpen) { Position-PanelNearBubble }
            if ($script:LibraryOpen) { Position-LibraryNearBubble }
        }
    }
})
$libraryBorder.Add_MouseLeftButtonUp({
    param($sender, $e)
    $libraryBorder.ReleaseMouseCapture()
    if ($script:WasDragged) {
        Clamp-AndSavePosition
    } else {
        Toggle-LibraryPanel
    }
    $script:DragStart = $null
})

# Context menu for bubble & tray.
$script:TrayIcon = $null
function Stop-ArgusSseReader {
    $script:SseStop = $true
    $script:SseStatus['stop'] = $true
    foreach ($k in @('reader', 'stream', 'client')) {
        $obj = $script:SseStatus[$k]
        $script:SseStatus[$k] = $null
        if ($null -ne $obj) {
            try { $obj.Dispose() } catch {}
        }
    }
}

$appQuit = {
    Stop-ArgusSseReader
    if ($null -ne $script:TrayIcon) {
        $script:TrayIcon.Visible = $false
        $script:TrayIcon.Dispose()
        $script:TrayIcon = $null
    }
    Write-ArgusHudLog $logPath 'state=Exiting'
    [System.Windows.Application]::Current.Shutdown()
}

if (!$SmokeMode -and !$NoTray) {
    $tray = New-Object System.Windows.Forms.NotifyIcon
    if (Test-Path -LiteralPath $iconPath -PathType Leaf) {
        $tray.Icon = New-Object System.Drawing.Icon($iconPath)
    } else {
        $tray.Icon = [System.Drawing.SystemIcons]::Application
    }
    $tray.Text = 'Argus - waiting for the first request'
    $tray.Visible = $true

    $menu = New-Object System.Windows.Forms.ContextMenuStrip
    $miToggle = $menu.Items.Add('Show/Hide bubble')
    $miToggle.Add_Click({
        if ($script:BubbleVisible) { Hide-Bubble 'tray' } else { Show-Bubble 'tray' }
    })
    $miMissions = $menu.Items.Add('Open missions')
    $miMissions.Add_Click({ Open-WebUi '#/' })
    $miLibrary = $menu.Items.Add('Open library')
    $miLibrary.Add_Click({ Toggle-LibraryPanel })
    $miBoard = $menu.Items.Add('Open board')
    $miBoard.Add_Click({ Open-WebUi '#/' })
    $null = $menu.Items.Add('-')
    $miQuit = $menu.Items.Add('Quit')
    $miQuit.Add_Click({ & $appQuit })
    $tray.ContextMenuStrip = $menu
    $tray.Add_DoubleClick({ Toggle-Panel })
    $script:TrayIcon = $tray
    Write-ArgusHudLog $logPath ("state=TrayVisible text={0} hidden={1}" -f $tray.Text, [bool]$Hidden)
}

# Handle display resolution changes.
$displayHandler = {
    $bubbleWin.Dispatcher.BeginInvoke([Action]{ Clamp-AndSavePosition }) | Out-Null
}
[Microsoft.Win32.SystemEvents]::add_DisplaySettingsChanged($displayHandler)

# Background SSE reader runspace (marshals lines into ConcurrentQueue).
$sseRunspace = [runspacefactory]::CreateRunspace()
$sseRunspace.Open()
$sseRunspace.SessionStateProxy.SetVariable('BaseUrl', $baseUrl)
$sseRunspace.SessionStateProxy.SetVariable('ApiKey', $ApiKey)
$sseRunspace.SessionStateProxy.SetVariable('SseQueue', $script:SseQueue)
$sseRunspace.SessionStateProxy.SetVariable('SseStatus', $script:SseStatus)
$ssePs = [powershell]::Create()
$ssePs.Runspace = $sseRunspace
$null = $ssePs.AddScript({
    Add-Type -AssemblyName System.Net.Http
    $handler = New-Object System.Net.Http.HttpClientHandler
    $client  = New-Object System.Net.Http.HttpClient($handler)
    $client.Timeout = [TimeSpan]::FromMilliseconds(-1)
    $SseStatus['client'] = $client
    $null = $client.DefaultRequestHeaders.TryAddWithoutValidation('X-Argus-Hud', '1')
    $key = $ApiKey
    if ([string]::IsNullOrWhiteSpace($key)) { $key = $env:LLAMA_API_KEY }
    if (![string]::IsNullOrWhiteSpace($key)) {
        $null = $client.DefaultRequestHeaders.TryAddWithoutValidation('Authorization', 'Bearer ' + $key.Trim())
    }
    $failures = 0
    while (!$SseStatus['stop']) {
        try {
            $stream = $client.GetStreamAsync($BaseUrl + '/v1/runtime?op=events').GetAwaiter().GetResult()
            $SseStatus['stream'] = $stream
            $reader = New-Object System.IO.StreamReader($stream, [Text.Encoding]::UTF8)
            $SseStatus['reader'] = $reader
            try {
                $SseStatus['connected'] = $true
                $SseStatus['failures'] = 0
                $failures = 0
                $curEvent = ''
                $curData  = New-Object System.Text.StringBuilder
                while (!$SseStatus['stop']) {
                    $line = $reader.ReadLine()
                    if ($null -eq $line) { break }
                    if ($line.StartsWith(':')) { continue }
                    if ($line.Length -eq 0) {
                        if ($curData.Length -gt 0) {
                            $SseQueue.Enqueue([pscustomobject]@{ Event = $curEvent; Data = $curData.ToString().TrimEnd() })
                            $curEvent = ''
                            $null = $curData.Clear()
                        }
                        continue
                    }
                    if ($line.StartsWith('event:')) {
                        $curEvent = $line.Substring(6).Trim()
                    } elseif ($line.StartsWith('data:')) {
                        $null = $curData.AppendLine($line.Substring(5).TrimStart())
                    }
                }
            } finally {
                $SseStatus['reader'] = $null
                $SseStatus['stream'] = $null
                try { $reader.Dispose() } catch {}
                try { $stream.Dispose() } catch {}
            }
            if (!$SseStatus['stop']) { Start-Sleep -Milliseconds 250 }
        } catch {
            if ($SseStatus['stop']) { break }
            $failures++
            $SseStatus['connected'] = $false
            $SseStatus['failures'] = $failures
            Start-Sleep -Milliseconds 1000
        }
    }
    $SseStatus['client'] = $null
    try { $client.Dispose() } catch {}
    try { $handler.Dispose() } catch {}
})
$script:SseStatus['stop'] = $false
$sseHandle = $ssePs.BeginInvoke()

# Apply initial state.
Write-ArgusHudLog $logPath 'state=Waiting'
if ($script:HudConfig.show_before_activity) {
    Show-Bubble 'show_before_activity'
}

# Main UI timer (250 ms tick drains SSE queue, runs poll fallback if needed, checks health & ParentPid).
$script:LastPoll = [DateTime]::MinValue
$script:LastHealthCheck = [DateTime]::MinValue
$timer = New-Object System.Windows.Threading.DispatcherTimer
$timer.Interval = [TimeSpan]::FromMilliseconds(250)
$timer.Add_Tick({
    $now = [DateTime]::UtcNow

    # Smoke timeout exit (for automated tests).
    if ($SmokeTimeoutSeconds -gt 0 -and ($now - $script:StartUtc).TotalSeconds -ge $SmokeTimeoutSeconds) {
        Write-ArgusHudLog $logPath 'smoke_timeout reached; exiting'
        & $appQuit
        return
    }

    # Exit immediately when launcher-managed parent exits.
    if ($ParentPid -gt 0) {
        $alive = $false
        try { $p = [Diagnostics.Process]::GetProcessById($ParentPid); $alive = !$p.HasExited; $p.Dispose() } catch { $alive = $false }
        if (!$alive) {
            Write-ArgusHudLog $logPath ("parent_pid={0} exited; stopping HUD" -f $ParentPid)
            & $appQuit
            return
        }
    }

    # Drain SSE events.
    $evItem = $null
    while ($script:SseQueue.TryDequeue([ref]$evItem)) {
        $parsed = Parse-ArgusSseEvent $evItem.Event $evItem.Data
        if (!$parsed.Valid -or $null -eq $parsed.Payload) { continue }
        if ($parsed.Type -eq 'snapshot' -or $parsed.Type -eq 'activity') {
            $nextActive = Get-ArgusActivityState $script:ActiveLatched $parsed.Payload
            if ($null -ne $parsed.Payload.PSObject.Properties['active_missions']) {
                $script:ActiveMissions = [int]$parsed.Payload.active_missions
            }
            if ($null -ne $parsed.Payload.PSObject.Properties['dod_open']) {
                $script:DodOpen = [int]$parsed.Payload.dod_open
            }
            Update-BadgeUi
            if ($nextActive -and !$script:ActiveLatched) {
                $script:ActiveLatched = $true
                Show-Bubble ('sse_' + $parsed.Type)
            }
        } elseif ($parsed.Type -eq 'mission') {
            if ($null -ne $parsed.Payload.PSObject.Properties['active']) {
                $script:ActiveMissions = [int]$parsed.Payload.active
                Update-BadgeUi
            }
            if ($script:PanelOpen) { Refresh-PanelData }
        } elseif ($parsed.Type -eq 'dod') {
            if ($null -ne $parsed.Payload.PSObject.Properties['open']) {
                $script:DodOpen = [int]$parsed.Payload.open
                Update-BadgeUi
            }
            if ($script:PanelOpen) { Refresh-PanelData }
        }
    }

    # Poll fallback when SSE fails twice (every 1 s).
    $sseFails = [int]$script:SseStatus['failures']
    $shouldPoll = Test-ArgusShouldFallbackToPoll $sseFails 2
    if ($shouldPoll -and ($now - $script:LastPoll).TotalMilliseconds -ge 1000) {
        $script:LastPoll = $now
        if (!$script:UsePollFallback) {
            $script:UsePollFallback = $true
            Write-ArgusHudLog $logPath ("sse_fallback=poll_1s failures={0}" -f $sseFails)
        }
        $raw = Invoke-ArgusGet '/v1/runtime?op=activity' 2
        if ($raw) {
            try {
                $obj = $raw | ConvertFrom-Json
                if ($null -ne $obj.PSObject.Properties['active_missions']) { $script:ActiveMissions = [int]$obj.active_missions }
                if ($null -ne $obj.PSObject.Properties['dod_open'])        { $script:DodOpen = [int]$obj.dod_open }
                Update-BadgeUi
                if ((Get-ArgusActivityState $script:ActiveLatched $obj) -and !$script:ActiveLatched) {
                    $script:ActiveLatched = $true
                    Show-Bubble 'poll_activity'
                }
            } catch {}
        }
    } elseif (!$shouldPoll -and $script:UsePollFallback) {
        $script:UsePollFallback = $false
        Write-ArgusHudLog $logPath 'sse_fallback=recovered'
    }

    # Health check every 5 s.
    if (($now - $script:LastHealthCheck).TotalSeconds -ge 5) {
        $script:LastHealthCheck = $now
        $hRaw = Invoke-ArgusGet '/health' 2
        if ($null -ne $hRaw) {
            $script:LastHealthOk = $now
            if (!$script:Healthy) {
                $script:Healthy = $true
                $bubbleBorder.BorderBrush = $script:BrushBlue
                $statusDot.Fill = $script:BrushGreen
                $disconnectBanner.Visibility = [System.Windows.Visibility]::Collapsed
                Write-ArgusHudLog $logPath 'health=ok'
                try {
                    $propsRaw = Invoke-ArgusGet '/props' 2
                    if ($propsRaw) {
                        $pObj = $propsRaw | ConvertFrom-Json
                        if ($null -ne $pObj.PSObject.Properties['model_alias']) { $script:ModelAlias = [string]$pObj.model_alias }
                    }
                } catch {}
                Update-ArgusTrayText
            }
        } else {
            $downSec = ($now - $script:LastHealthOk).TotalSeconds
            if ($downSec -gt 20 -and $script:Healthy) {
                $script:Healthy = $false
                $script:State = 'Disconnected'
                $bubbleBorder.BorderBrush = $script:BrushGrey
                $statusDot.Fill = $script:BrushRed
                $disconnectBanner.Visibility = [System.Windows.Visibility]::Visible
                Write-ArgusHudLog $logPath 'state=Disconnected health_down_s>20'
                Update-ArgusTrayText
            }
            if ($DisconnectExitMinutes -gt 0 -and $downSec -ge ($DisconnectExitMinutes * 60)) {
                Write-ArgusHudLog $logPath ("disconnect_exit_minutes={0} reached; exiting" -f $DisconnectExitMinutes)
                & $appQuit
                return
            }
        }
    }

    # Panel refresh every 5 s while open.
    if ($script:PanelOpen -and ($now - $script:LastPanelRefresh).TotalSeconds -ge 5) {
        Refresh-PanelData
    }
})
$timer.Start()

try {
    $app = [System.Windows.Application]::Current
    if ($null -eq $app) {
        $app = New-Object System.Windows.Application
        $app.ShutdownMode = [System.Windows.ShutdownMode]::OnExplicitShutdown
    }
    $null = $app.Run()
} finally {
    $timer.Stop()
    Stop-ArgusSseReader
    [Microsoft.Win32.SystemEvents]::remove_DisplaySettingsChanged($displayHandler)
    try { if ($null -ne $script:TrayIcon) { $script:TrayIcon.Visible = $false; $script:TrayIcon.Dispose() } } catch {}
    try { $null = $ssePs.BeginStop($null, $null) } catch {}
    try { $ssePs.Dispose() } catch {}
    try { $sseRunspace.Close(); $sseRunspace.Dispose() } catch {}
    try { $script:HttpClient.Dispose(); $script:HttpHandler.Dispose() } catch {}
    if ($null -ne $mutex -and $ownsMutex) {
        try { $mutex.ReleaseMutex() } catch {}
        $mutex.Dispose()
    }
}
