# SPDX-License-Identifier: MIT
param([string]$WorkDirectory)
$ErrorActionPreference='Stop';$root=Split-Path -Parent $PSScriptRoot
$self=[Diagnostics.Process]::GetCurrentProcess()
try{$allowed=[long]$self.ProcessorAffinity.ToInt64();$limited=$allowed -band 255;if($limited -ne 0){$self.ProcessorAffinity=[IntPtr]::new($limited)}}catch{}
try{$self.PriorityClass='BelowNormal'}catch{}
$self.Dispose()
if(!$WorkDirectory){throw 'Pass a writable temporary WorkDirectory outside the release archive.'}
$work=[IO.Path]::GetFullPath($WorkDirectory);New-Item -ItemType Directory -Force -Path $work|Out-Null
$env:TEMP=$work;$env:TMP=$work
. (Join-Path $root 'RDNA2.Launcher.ps1')
$script:checks=0
function Check($value,[string]$label){$script:checks++;if(!$value){throw "FAILED:$label"}}
function Reject([scriptblock]$action,[string]$label){$rejected=$false;try{&$action|Out-Null}catch{$rejected=$true};Check $rejected $label}
function Write-ModelFixture([string]$File,[bool]$NeedsTemplate) {
 if(!$NeedsTemplate){[IO.File]::WriteAllBytes($File,[Text.Encoding]::ASCII.GetBytes('GGUF'+('x'*20)));return}
 $stream=[IO.File]::Open($File,[IO.FileMode]::Create,[IO.FileAccess]::Write,[IO.FileShare]::None);$writer=New-Object IO.BinaryWriter($stream)
 try{
  $writer.Write([Text.Encoding]::ASCII.GetBytes('GGUF'));$writer.Write([uint32]3);$writer.Write([uint64]0);$writer.Write([uint64]1)
  $key=[Text.Encoding]::UTF8.GetBytes('tokenizer.chat_template');$writer.Write([uint64]$key.Length);$writer.Write($key);$writer.Write([uint32]8)
  $text=[Text.Encoding]::UTF8.GetBytes('synthetic fixture {%- if loop.index0 > ns.last_query_index %}');$writer.Write([uint64]$text.Length);$writer.Write($text)
  while($stream.Position%32){$writer.Write([byte]0)}
 }finally{$writer.Dispose()}
}
foreach($file in @('Start-RDNA2.ps1','RDNA2.Launcher.ps1','tests\Test-Launcher.ps1')){$tokens=$null;$errors=$null;[Management.Automation.Language.Parser]::ParseFile((Join-Path $root $file),[ref]$tokens,[ref]$errors)|Out-Null;Check ($errors.Count -eq 0) "syntax:$file"}
$newPolicyLimits=Resolve-Rdna2CachePolicyLimits $null 'model-a';Check ($newPolicyLimits.max_file_bytes -eq 0 -and $newPolicyLimits.max_model_bytes -eq 0 -and $newPolicyLimits.reserve_disk_bytes -eq 0) 'new generic policy has no universal file/model/free-space limits'
$priorPolicy=@{schema=4;entries=@(@{model_id='model-a';max_model_bytes=[long]1234});max_file_bytes=[long]2345;max_model_bytes=[long]3456;reserve_ram_bytes=[long]536870912}
$savedPolicyLimits=Resolve-Rdna2CachePolicyLimits $priorPolicy 'model-a';Check ($savedPolicyLimits.max_file_bytes -eq 2345 -and $savedPolicyLimits.entry_max_model_bytes -eq 1234 -and $savedPolicyLimits.max_model_bytes -eq 3456) 'refresh preserves explicit per-snapshot and per-model caps'
Check ($savedPolicyLimits.reserve_disk_bytes -eq 0) 'legacy policy refresh defaults missing free-disk reserve to zero (unlimited)'
$emptyPolicyLimits=Resolve-Rdna2CachePolicyLimits @{schema=4;entries=@()} 'model-a';Check ($emptyPolicyLimits.max_file_bytes -eq 0 -and $emptyPolicyLimits.max_model_bytes -eq 0 -and $emptyPolicyLimits.reserve_disk_bytes -eq 0) 'generic policy without caps refreshes without a disk reserve'
$zeroPolicyLimits=Resolve-Rdna2CachePolicyLimits $priorPolicy 'model-a' 0 0 0;Check ($zeroPolicyLimits.max_file_bytes -eq 0 -and $zeroPolicyLimits.max_model_bytes -eq 0 -and $zeroPolicyLimits.entry_max_model_bytes -eq 0 -and $zeroPolicyLimits.reserve_disk_bytes -eq 0) 'explicit zero policy overrides are accepted'
Reject {Resolve-Rdna2CachePolicyLimits $null 'model-a' -2} 'negative policy cap rejected'
$releaseFixture=Join-Path $work 'release-runtime-fixture';$releaseBin=Join-Path $releaseFixture 'bin';New-Item -ItemType Directory -Force -Path $releaseBin|Out-Null
$runtimeNames=@('llama-server.exe','llama-server-impl.dll','llama.dll','ggml-base.dll','ggml-hip.dll','rdna2-media-worker.exe','rdna2-audio-worker.exe','audiocpp.dll');$runtimeRows=@()
foreach($name in $runtimeNames){$path=Join-Path $releaseBin $name;$bytes=[Text.Encoding]::ASCII.GetBytes('fixture-'+$name);[IO.File]::WriteAllBytes($path,$bytes);$runtimeRows+=@{path='bin/'+$name;bytes=$bytes.Length;sha256=(Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()}}
$releaseCommit='a'*40
@{schema=1;release='v-test-launcher';packaging_source_commit=$releaseCommit;files=$runtimeRows}|ConvertTo-Json -Depth 6|Set-Content -LiteralPath (Join-Path $releaseFixture 'package-manifest.json') -Encoding UTF8
@{release='v-test-launcher';release_commit=$releaseCommit}|ConvertTo-Json -Depth 4|Set-Content -LiteralPath (Join-Path $releaseFixture 'build-provenance.json') -Encoding UTF8
$runtimeIdentity=Test-Rdna2PackageRuntime $releaseFixture;Check ($runtimeIdentity.verified -and $runtimeIdentity.release -eq 'v-test-launcher' -and $runtimeIdentity.native_file_count -eq 8) 'release launcher verifies its colocated runtime including the media worker'
[IO.File]::AppendAllText((Join-Path $releaseBin 'llama-server.exe'),'stale')
Reject {Test-Rdna2PackageRuntime $releaseFixture} 'release launcher refuses stale/mixed runtime binary'
Check (!(Test-Rdna2PackageRuntime $root).verified) 'development checkout without release manifests remains usable'
Add-Type -Path (Join-Path $root 'RDNA2.Job.cs');Check ($null -ne ('RDNA2Portable.OwnedJob' -as [type])) 'owned job helper compiles without creating a job'
$presets=@(Get-Rdna2Presets $root);Check ($presets.Count -eq (Get-Content -LiteralPath (Join-Path $root 'presets/models.json') -Raw|ConvertFrom-Json).model_count) 'all configured presets'
Check ((Get-Rdna2MemoryArchiveDirectory $work) -eq (Join-Path $work 'memory-archive')) 'persistent archive path is per package user-data directory'
$savedWorkspace=$env:LLAMA_RUNTIME_WORKSPACE
try{
 $env:LLAMA_RUNTIME_WORKSPACE=''
 $workspace=Get-Rdna2WorkspaceDirectory (Join-Path $work 'workspace-data')
 Check ($workspace -eq [IO.Path]::GetFullPath((Join-Path (Join-Path $work 'workspace-data') 'workspace'))) 'workspace defaults beside the persistent data directory'
 Check (Test-Path -LiteralPath (Join-Path $workspace '.agents\skills') -PathType Container) 'skills catalog is created when missing'
 $env:LLAMA_RUNTIME_WORKSPACE=(Join-Path $work 'explicit-workspace')
 $explicit=Get-Rdna2WorkspaceDirectory (Join-Path $work 'workspace-data')
 Check ($explicit -eq [IO.Path]::GetFullPath((Join-Path $work 'explicit-workspace'))) 'explicit workspace environment is honored'
 Check (Test-Path -LiteralPath (Join-Path $explicit '.agents\skills') -PathType Container) 'explicit workspace skills catalog is created'
}finally{$env:LLAMA_RUNTIME_WORKSPACE=$savedWorkspace}
Reject {Get-Rdna2WorkspaceDirectory ''} 'workspace requires a data directory'



Check (Test-Rdna2CacheModelId 'LocalModelExplorer-2026-12-05/01-Mellum-Q6_K/model-Q6_K.gguf') 'namespaced cache model ID'
foreach($id in @('../model.gguf','/model.gguf','sub//model.gguf','sub/../model.gguf','sub/./model.gguf','sub/model.gguf/','C:model.gguf',"bad`nname")){Check (!(Test-Rdna2CacheModelId $id)) 'unsafe cache model ID'}
$largeContextPreset=@{model_id='LocalModelExplorer-2026-12-05/04-Moon-Beam/model-Q8_0.gguf';ini=@{c=2350000;np=1;'cache-type-k'='q8_0';'cache-type-v'='q8_0';threads=8;'threads-batch'=8;'n-gpu-layers'=99;'flash-attn'='on';'load-mode'='dio'}}
Check ((Get-Rdna2CacheConfig $largeContextPreset).n_ctx -eq 2350000) 'cache identity supports verified context above one million'
$largeContextPreset.ini.c=4000001;Reject {Get-Rdna2CacheConfig $largeContextPreset} 'cache identity rejects context above envelope'
$auxRoot=Join-Path $work 'auxiliary-catalog';New-Item -ItemType Directory -Force (Join-Path $auxRoot 'presets')|Out-Null
$aux=$presets[0]|ConvertTo-Json -Depth 20|ConvertFrom-Json
$aux.model_id='Qwen4-test-Q4_K_XL.gguf';$aux.vision=$false;$aux.ini.PSObject.Properties.Remove('mmproj');$aux.ini.model='@MODEL_ROOT@/Qwen4-test-Q4_K_XL.gguf';$aux.ini.c='750000'
$aux|Add-Member native_context_length 1048576
$aux.ini|Add-Member ple '@MODEL_ROOT@/companion.gguf_file';$aux.ini|Add-Member 'lazy-mode' 'on'
function Save-AuxCatalog {[IO.File]::WriteAllBytes((Join-Path $auxRoot 'presets/models.json'),[Text.Encoding]::UTF8.GetBytes((@{schema=3;model_count=1;models=@($aux)}|ConvertTo-Json -Depth 20)))}
Save-AuxCatalog;Check (@(Get-Rdna2Presets $auxRoot).Count -eq 1) 'mixed weights and 750K with q8 KV'
$aux.ini.'cache-type-v'='f16';Save-AuxCatalog;Reject {Get-Rdna2Presets $auxRoot} 'mixed weights still require q8 KV';$aux.ini.'cache-type-v'='q8_0'
$aux.native_context_length=262144;Save-AuxCatalog;Reject {Get-Rdna2Presets $auxRoot} 'context cannot exceed recorded native limit';$aux.native_context_length=1048576
$aux.ini.'lazy-mode'='bogus';Save-AuxCatalog;Reject {Get-Rdna2Presets $auxRoot} 'invalid lazy mode rejected';$aux.ini.'lazy-mode'='on'
$aux.ini.ple='@MODEL_ROOT@/../escape.gguf_file';Save-AuxCatalog;Reject {Get-Rdna2Presets $auxRoot} 'unsafe PLE placeholder rejected';$aux.ini.ple='@MODEL_ROOT@/companion.gguf_file'
$auxPaths=@{model=(Join-Path $auxRoot $aux.model_id);ple=(Join-Path $auxRoot 'companion.gguf_file')};Write-ModelFixture $auxPaths.model $false;Write-ModelFixture $auxPaths.ple $false
$auxArgs=New-Rdna2Arguments $aux $auxPaths 8080 $work (Join-Path $work 'aux-ui.json')
$pleAt=[array]::IndexOf($auxArgs,'--ple');Check ($pleAt -ge 0 -and $auxArgs[$pleAt+1] -eq $auxPaths.ple -and ($auxArgs -notmatch '@MODEL_ROOT@').Count -eq $auxArgs.Count) 'PLE resolves to selected companion file'
Check ($auxArgs -notcontains '--tools' -and $auxArgs -notcontains '--no-agent') 'built-in tools rely on server default (no redundant --tools flag)'
Check (@($auxArgs | Where-Object { $_ -match 'extend' }).Count -eq 0) 'no extended-tools feature flag is passed (manifest is unconditional)'
Check ($auxArgs -notcontains '--allow-unauthenticated-tools') 'loopback tools need no unauthenticated acknowledgement'
Check ($auxArgs -notcontains '--jinja' -and $auxArgs -notcontains '--no-jinja' -and $auxArgs -notcontains '--webui' -and $auxArgs -notcontains '--no-webui' -and @($auxArgs | Where-Object { $_ -match 'extend' }).Count -eq 0) 'default-on server features need no flags'
$trustedArgs=New-Rdna2Arguments $aux $auxPaths 8080 $work (Join-Path $work 'aux-ui.json') $work '0.0.0.0' '' -AllowNoKey
Check ($trustedArgs -contains '--allow-unauthenticated-tools') 'trusted LAN without a key acknowledges unauthenticated tools'
$keyedArgs=New-Rdna2Arguments $aux $auxPaths 8080 $work (Join-Path $work 'aux-ui.json') $work '0.0.0.0' 'lan-key'
Check ($keyedArgs -notcontains '--allow-unauthenticated-tools') 'API-key LAN needs no unauthenticated acknowledgement'
$lanArgs=New-Rdna2Arguments $aux $auxPaths 8080 $work (Join-Path $work 'aux-ui.json') $work '0.0.0.0' '' -AllowNoKey
Check ($lanArgs -notcontains '--tools' -and @($lanArgs | Where-Object { $_ -match 'extend' }).Count -eq 0 -and $lanArgs -contains '--allow-unauthenticated-tools') 'LAN trusted args rely on default tools and keep network ack'
$auxPaths.ple=Join-Path $auxRoot 'missing.gguf_file';Reject {New-Rdna2Arguments $aux $auxPaths 8080 $work (Join-Path $work 'aux-ui.json')} 'missing PLE companion rejected'
$settings=New-Rdna2Settings;Check ($settings.schema -eq 2) 'version 2 settings';Check ($settings.limits.MaxSystemRamBytes -eq 0 -and $settings.limits.MinFreeRamMiB -eq 0) 'unlocked RAM defaults (0 = disabled)';Check (Test-Rdna2Limits $settings.limits) 'default limits'
Check ((Test-Rdna2Budget 500 32000 $settings.limits) -eq '') 'unlocked defaults allow >14 GB and <2 GiB free'
Check ((Test-Rdna2Budget ([double]::NaN) 0 $settings.limits) -ne '') 'telemetry failure'
Check ((Test-Rdna2Budget 6000 1000 $settings.limits 191) -ne '') 'commit reserve independent of resident RSS'
Check ((Test-Rdna2Budget 6000 1000 $settings.limits 192) -eq '') '192 MiB commit headroom boundary'
$capped=@{MaxSystemRamBytes=14000000000;MinFreeRamMiB=2048}
Check ((Test-Rdna2Budget 3000 5000 $capped) -eq '') 'opt-in safe budget'
Check ((Test-Rdna2Budget 2047 1000 $capped) -ne '') 'opt-in free RAM early stop'
Check ((Test-Rdna2Budget 2048 (14000000000/1MB) $capped) -eq '') 'opt-in exact 14 GB safe boundary'
Check ((Test-Rdna2Budget 6000 ((14000000000/1MB)+0.001) $capped) -ne '') 'opt-in aggregate stop'
Check (Test-Rdna2Limits @{MaxSystemRamBytes=64000000000;MinFreeRamMiB=512}) 'can configure larger RAM cap and smaller floor'
Reject {Test-Rdna2Limits @{MaxSystemRamBytes=-1;MinFreeRamMiB=0}} 'negative usage cap rejected'
Reject {Test-Rdna2Limits @{MaxSystemRamBytes=0;MinFreeRamMiB=-1}} 'negative free reserve rejected'
foreach($preset in $presets){
 $dir=Join-Path $work ([string][array]::IndexOf($presets,$preset));New-Item -ItemType Directory -Force -Path $dir|Out-Null
 $model=Join-Path $dir $preset.model_id;Write-ModelFixture $model ([bool](Get-Rdna2CacheValue $preset 'preserve_historical_reasoning' $false))
 $paths=@{model=$model;projector='';template='';ple=''}
 if($preset.ini.PSObject.Properties.Name -contains 'ple'){$paths.ple=Join-Path $dir ([string]$preset.ini.ple).Substring(13);Write-ModelFixture $paths.ple $false}
 if($preset.vision){$name=[IO.Path]::GetFileName(([string]$preset.ini.mmproj).Replace('/','\'));$paths.projector=Join-Path $dir $name;[IO.File]::WriteAllBytes($paths.projector,[Text.Encoding]::ASCII.GetBytes('GGUF'+('p'*20)))}
 if($preset.model_id -like 'glm-*'){$paths.template=Join-Path $dir 'glm4-openai-tools.jinja';[IO.File]::WriteAllText($paths.template,'{{ messages }}')}
 Check (Test-Rdna2ModelPaths $preset $paths) 'complete model requirements'
 $argumentsList=New-Rdna2Arguments $preset $paths 8080 'relative webui' 'relative ui.json' $dir
 foreach($pair in @(@('--ctx-size',[string]$preset.ini.c),@('--threads','8'),@('--threads-batch','8'),@('--n-predict','32768'),@('--cache-type-k','q8_0'),@('--cache-type-v','q8_0'),@('--temp','0.4'),@('--host','127.0.0.1'),@('--alias',$preset.model_id))){$at=[array]::IndexOf($argumentsList,$pair[0]);Check ($at -ge 0 -and $argumentsList[$at+1] -eq $pair[1]) "argument:$($pair[0])"}
 Check ($argumentsList -contains '--path') 'external UI path';Check ($argumentsList -notcontains '--jinja' -and $argumentsList -notcontains '--no-jinja') 'Jinja relies on server default';Check ($argumentsList -notcontains '--tools' -and $argumentsList -notcontains '--no-agent') 'tools rely on server default';Check ($argumentsList -notcontains '--webui' -and $argumentsList -notcontains '--no-webui') 'UI available by default'
 $ui=New-Rdna2UiConfig $preset;Check ($ui.max_tokens -eq 32768) 'UI max';Check (($ui.customJson|ConvertFrom-Json).parallel_tool_calls -eq $false) 'nonparallel request'
 if($preset.vision){$old=$paths.projector;$paths.projector='';Reject {Test-Rdna2ModelPaths $preset $paths} 'missing projector refused';$paths.projector=$old}
 if($preset.model_id -like 'glm-*'){$old=$paths.template;$paths.template='';Reject {Test-Rdna2ModelPaths $preset $paths} 'missing GLM template refused';$paths.template=$old}
 $settings.models[$preset.model_id]=$paths
}
$file=Join-Path $work 'settings.json';Write-Rdna2Settings $file $settings;$loaded=Read-Rdna2Settings $file;Check ($loaded.models.Count -eq $presets.Count) 'local path persistence';Check ($loaded.limits.MinFreeRamMiB -eq 0) 'limit persistence'
$legacyFile=Join-Path $work 'settings-v1.json';@{schema=1;lastPreset='';models=@{};limits=@{MaxSystemRamMiB=6144;MinFreeRamMiB=2048};GpuIndex='0';Port=8080}|ConvertTo-Json -Depth 8|Set-Content -LiteralPath $legacyFile -Encoding UTF8;$migrated=Read-Rdna2Settings $legacyFile;Check ($migrated.schema -eq 2 -and $migrated.limits.MaxSystemRamBytes -eq 14000000000) 'v1 default migrates to exact 14 GB';Check ((Get-Content $legacyFile -Raw|ConvertFrom-Json).schema -eq 2) 'versioned migration persists'
$customLegacy=Join-Path $work 'settings-v1-custom.json';@{schema=1;lastPreset='';models=@{};limits=@{MaxSystemRamMiB=4096;MinFreeRamMiB=2048};GpuIndex='0';Port=8080}|ConvertTo-Json -Depth 8|Set-Content -LiteralPath $customLegacy -Encoding UTF8;$migratedCustom=Read-Rdna2Settings $customLegacy;Check ($migratedCustom.limits.MaxSystemRamBytes -eq (4096*1MB)) 'custom v1 limit preserved'
Reject {ConvertTo-Rdna2Argument "bad`nargument"} 'argument control characters refused'
Check ((ConvertTo-Rdna2Argument 'plain') -eq 'plain') 'unquoted simple argument'
Check ((ConvertTo-Rdna2Argument 'folder with spaces\file.gguf') -eq '"folder with spaces\file.gguf"') 'paths with spaces'
# Argus HUD integration: -NoHud switch, start ordering after Ready:, stop in finally, no key on argv.
$startRuntimeCmd=Get-Command Start-Rdna2Runtime
Check ($startRuntimeCmd.Parameters.ContainsKey('NoHud')) 'Start-Rdna2Runtime exposes -NoHud'
$startScriptText=Get-Content -LiteralPath (Join-Path $root 'Start-RDNA2.ps1') -Raw
Check ($startScriptText -match '\[switch\]\$NoHud' -and $startScriptText -match '-NoHud:\$NoHud') 'Start-RDNA2.ps1 forwards -NoHud'
$launcherText=Get-Content -LiteralPath (Join-Path $root 'RDNA2.Launcher.ps1') -Raw
$readyIdx=$launcherText.IndexOf('Write-Host "Ready: $uri"')
$hudStartIdx=$launcherText.IndexOf('Start-Rdna2Hud -Root $Root')
$finallyIdx=$launcherText.IndexOf('}finally{Stop-Rdna2Hud $hudProcess;')
Check ($readyIdx -gt 0 -and $hudStartIdx -gt $readyIdx) 'HUD starts after Ready:'
Check ($finallyIdx -gt $hudStartIdx) 'HUD stops cleanly in finally with server'
$hudHelperMatch=[regex]::Match($launcherText,'function Start-Rdna2Hud[\s\S]*?\n\}')
Check ($hudHelperMatch.Success -and $hudHelperMatch.Value -match 'LLAMA_API_KEY' -and $hudHelperMatch.Value -notmatch "'-ApiKey'") 'HUD receives API key via LLAMA_API_KEY env var, not argv'
$hudHiddenIdx=$launcherText.IndexOf('-Hidden:$NoHud')
Check ($hudHiddenIdx -gt $hudStartIdx) 'HUD always starts; -NoHud forwards as bubble-hidden only'
Check ($launcherText.IndexOf('if(!$NoHud){$hudProcess=Start-Rdna2Hud') -lt 0) 'HUD spawn is no longer gated by -NoHud (tray always shown)'
$result=@{pass=$true;assertions=$script:checks;server_or_model_started=$false;job_created=$false;GPU_calls=$false;fixture_scope='tiny synthetic headers and Jinja text only';work_directory=$work}
$result|ConvertTo-Json|Set-Content -LiteralPath (Join-Path $work 'launcher-tests.json') -Encoding UTF8;$result|ConvertTo-Json
