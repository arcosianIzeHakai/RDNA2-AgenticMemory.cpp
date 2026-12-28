# SPDX-License-Identifier: MIT
# RDNA2 GUI launcher - a WinForms front end over RDNA2.Launcher.ps1.
# Every behavior lives in a function so the headless test can exercise it
# without showing a window; the form builder only wires controls to them.
# -SelfTest builds the form, asserts its controls, prints JSON and exits
# without ever showing the window.
param([switch]$SelfTest,[string]$ConfigFile,[string]$DataDirectory)
Set-StrictMode -Version 2
. (Join-Path $PSScriptRoot 'RDNA2.Launcher.ps1')

$script:Rdna2GuiUtf8 = [Text.UTF8Encoding]::new($false)
# Family badges: known families get a fixed color, anything else a stable one.
$script:Rdna2GuiFamilyColors = @{
 'Qwen'='#7C4DFF';'Qwythos'='#9C27B0';'DeepSeek'='#1565C0';'B1'='#00897B';'Mellum'='#EF6C00'
 'MiMo'='#D81B60';'Ornith'='#2E7D32';'Gliese'='#6D4C41';'Huihui'='#F9A825';'Moon'='#283593'
 'OpenSCAD'='#C62828';'OmniCoder'='#00695C';'Zoom'='#AD1457';'Llama'='#4527A0';'Empero'='#37474F'
 'Custom'='#546E7A'
}
$script:Rdna2GuiPalette = @('#1E88E5','#8E24AA','#43A047','#F4511E','#3949AB','#00897B','#C0CA33','#6D4C41','#D81B60','#546E7A')
$script:Rdna2GuiFamilyRules = @(
 @{Pattern='Qwythos';Family='Qwythos'},@{Pattern='DeepSeek';Family='DeepSeek'},@{Pattern='B1-';Family='B1'}
 @{Pattern='Mellum';Family='Mellum'},@{Pattern='MiMo';Family='MiMo'},@{Pattern='Ornith';Family='Ornith'}
 @{Pattern='Gliese';Family='Gliese'},@{Pattern='Moon-Beam';Family='Moon'},@{Pattern='OpenSCAD';Family='OpenSCAD'}
 @{Pattern='omnicoder';Family='OmniCoder'},@{Pattern='ZoomGain';Family='Zoom'},@{Pattern='llama';Family='Llama'}
 @{Pattern='Qwen';Family='Qwen'},@{Pattern='Huihui';Family='Huihui'},@{Pattern='empero';Family='Empero'}
)

# --- model rows and family badges -------------------------------------------

function Get-Rdna2GuiModelFamily($Preset) {
 if([bool](Get-Rdna2CacheValue $Preset 'custom' $false)){
  $architecture=[string](Get-Rdna2CacheValue $Preset 'gguf_architecture' '')
  if($architecture){return $architecture}
  return 'Custom'
 }
 $id=[string](Get-Rdna2CacheValue $Preset 'model_id' '')
 foreach($rule in $script:Rdna2GuiFamilyRules){if($id -match [regex]::Escape($rule.Pattern)){return [string]$rule.Family}}
 return 'Model'
}
function Get-Rdna2GuiFamilyColor([string]$Family) {
 if($script:Rdna2GuiFamilyColors.ContainsKey($Family)){return $script:Rdna2GuiFamilyColors[$Family]}
 $hash=0
 foreach($character in $Family.ToCharArray()){$hash=(($hash*31)+[int]$character) -band 0x7FFFFFFF}
 return $script:Rdna2GuiPalette[$hash % $script:Rdna2GuiPalette.Count]
}
function Test-Rdna2GuiModelFileFound($Preset,$Settings,$DataDirectory) {
 # Same known-path search as Resolve-Rdna2KnownPaths: a saved path that is a
 # real file wins, then the preset's catalog filename under the model roots
 # (LLAMA_RUNTIME_MODELS_DIR, then D:\models). Never prompts.
 $saved=Get-Rdna2PresetPaths $Settings $Preset $DataDirectory
 if($null -ne $saved){
  $savedModel=[string](Get-Rdna2CacheValue $saved 'model' '')
  if($savedModel -and (Test-Path -LiteralPath $savedModel -PathType Leaf)){return $true}
 }
 $fileName=[string](Get-Rdna2CacheValue $Preset 'model_id' '')
 if(!$fileName){return $false}
 $roots=@($env:LLAMA_RUNTIME_MODELS_DIR,'D:\models')|Where-Object{$_}
 foreach($dir in $roots){if(Test-Path -LiteralPath (Join-Path $dir $fileName) -PathType Leaf){return $true}}
 return $false
}
function Get-Rdna2GuiModelRows($Presets,$CatalogIds=@(),$Settings=$null,[string]$DataDirectory='') {
 $rows=New-Object Collections.Generic.List[object]
 $catalogIdSet=@{}
 foreach($catalogId in @($CatalogIds)){$catalogIdSet[([string]$catalogId).ToLowerInvariant()]=$true}
 $index=0
 foreach($preset in @($Presets)){
  if($null -eq $preset){continue}
  $family=Get-Rdna2GuiModelFamily $preset
  $modelId=[string](Get-Rdna2CacheValue $preset 'model_id' '')
  $isCustom=[bool](Get-Rdna2CacheValue $preset 'custom' $false)
  $isOverride=$isCustom -and $catalogIdSet.ContainsKey($modelId.ToLowerInvariant())
  $missing=!(Test-Rdna2GuiModelFileFound $preset $Settings $DataDirectory)
  $label=Get-Rdna2DisplayName $preset
  if($missing){$label="$label (not on this PC)"}
  $rows.Add([pscustomobject]@{Index=$index;ModelId=$modelId;Label=$label;Missing=$missing;Family=$family;Color=(Get-Rdna2GuiFamilyColor $family);Custom=$isCustom;Override=$isOverride})
  $index++
 }
 return $rows.ToArray()
}
function Get-Rdna2GuiCatalogIds([string]$Root) {
 return @((Get-Rdna2Presets $Root)|ForEach-Object{[string]$_.model_id})
}
function New-Rdna2GuiBadge([string]$Color,[string]$Family) {
 Add-Type -AssemblyName System.Drawing
 $bitmap=New-Object Drawing.Bitmap(16,16)
 $graphics=[Drawing.Graphics]::FromImage($bitmap)
 try{
  $graphics.SmoothingMode=[Drawing.Drawing2D.SmoothingMode]::AntiAlias
  $brush=New-Object Drawing.SolidBrush([Drawing.ColorTranslator]::FromHtml($Color))
  try{$graphics.FillRectangle($brush,0,0,16,16)}finally{$brush.Dispose()}
  $letter=if([string]::IsNullOrEmpty($Family)){'?'}else{$Family.Substring(0,1).ToUpperInvariant()}
  $font=New-Object Drawing.Font('Segoe UI',8,[Drawing.FontStyle]::Bold,[Drawing.GraphicsUnit]::Pixel)
  try{
   $format=New-Object Drawing.StringFormat
   try{
    $format.Alignment=[Drawing.StringAlignment]::Center;$format.LineAlignment=[Drawing.StringAlignment]::Center
    $graphics.DrawString($letter,$font,[Drawing.Brushes]::White,(New-Object Drawing.RectangleF(0,0,16,16)),$format)
   }finally{$format.Dispose()}
  }finally{$font.Dispose()}
 }finally{$graphics.Dispose()}
 return $bitmap
}

# --- state ------------------------------------------------------------------

function Get-Rdna2GuiPreselectIndex($State) {
 # Preselect the preset the user ran last (settings.lastPreset); fall back
 # to the first row so the list always opens with a selection.
 if($State.Rows.Count -eq 0){return -1}
 $lastPreset=''
 try{$lastPreset=[string]$State.Settings.lastPreset}catch{$lastPreset=''}
 if(![string]::IsNullOrWhiteSpace($lastPreset)){
  for($i=0;$i -lt $State.Rows.Count;$i++){if([string]$State.Rows[$i].ModelId -ceq $lastPreset){return $i}}
 }
 return 0
}
function Get-Rdna2GuiRunnerPidFile($State) {
 return (Join-Path (Get-Rdna2GuiDataDirectory $State) 'gui-runner.pid')
}
function Get-Rdna2GuiDetachedRunnerProcess($State) {
 # A previous GUI window may have been closed while its hidden runner (and
 # the server it owns) kept running. The runner records its pid in the data
 # directory when it takes the package mutex; adopt it so Stop/Open UI keep
 # working after a reopen. A stale pid file is cleaned up, never trusted.
 $pidFile=Get-Rdna2GuiRunnerPidFile $State
 if(!(Test-Path -LiteralPath $pidFile -PathType Leaf)){return $null}
 $runnerPid=0
 try{$runnerPid=[int]((Get-Content -LiteralPath $pidFile -Raw).Trim())}catch{$runnerPid=0}
 if($runnerPid -le 0){try{Remove-Item -LiteralPath $pidFile -Force -ErrorAction SilentlyContinue}catch{};return $null}
 try{return (Get-Process -Id $runnerPid -ErrorAction Stop)}catch{try{Remove-Item -LiteralPath $pidFile -Force -ErrorAction SilentlyContinue}catch{};return $null}
}
function New-Rdna2GuiState([string]$Root,[string]$ConfigFile,[string]$DataDirectory) {
 $state=@{Root=[IO.Path]::GetFullPath($Root);DataDirectory=$DataDirectory;ConfigFile='';Settings=$null;Presets=@();Rows=@();SelectedIndex=0;BindAddress='127.0.0.1';ApiKey='';NoKeyTrusted=$false;HudEnabled=$true;Process=$null;Running=$false;ReadyUri='';LoadingPresetId='';Status='Click a model to load it.';LogText='';LogOffset=[long]0;ErrorOffset=[long]0;LogFile='';ErrorLogFile='';RunnerPath='';LaunchConfigPath=''}
 if([string]::IsNullOrWhiteSpace($ConfigFile)){$ConfigFile=Join-Path (Get-Rdna2GuiDataDirectory $state) 'settings.json'}
 $state.ConfigFile=[IO.Path]::GetFullPath($ConfigFile)
 $state.Settings=Read-Rdna2Settings $state.ConfigFile
 $state.Presets=@(Get-Rdna2PresetList $state.Root $state.Settings (Get-Rdna2GuiDataDirectory $state))
 $state.Rows=@(Get-Rdna2GuiModelRows $state.Presets (Get-Rdna2GuiCatalogIds $state.Root) $state.Settings (Get-Rdna2GuiDataDirectory $state))
 $state.SelectedIndex=Get-Rdna2GuiPreselectIndex $state
 $detachedRunner=Get-Rdna2GuiDetachedRunnerProcess $state
 if($null -ne $detachedRunner){
  $state.Process=$detachedRunner;$state.Running=$true
  try{$launchArgs=Get-Content -LiteralPath (Join-Path (Get-Rdna2GuiDataDirectory $state) 'last-launch-arguments.json') -Raw|ConvertFrom-Json;$apiBase=[string]$launchArgs.apiBase;if($apiBase){$state.ReadyUri=($apiBase -replace 'v1$','')}}catch{}
 }
 return $state
}
function Get-Rdna2GuiDataDirectory($State) {
 if([string]::IsNullOrWhiteSpace([string]$State.DataDirectory)){$State.DataDirectory=Get-Rdna2DataDirectory $State.Root}
 return [string]$State.DataDirectory
}
function Set-Rdna2GuiSelection($State,[int]$Index) {
 if($Index -lt 0 -or $Index -ge $State.Rows.Count){throw "Model selection is out of range: $Index"}
 $State.SelectedIndex=$Index
 return $State.Rows[$Index]
}
function Get-Rdna2GuiSelectedPreset($State) {
 if($State.SelectedIndex -lt 0 -or $State.SelectedIndex -ge $State.Presets.Count){throw 'Select a model from the list first.'}
 return $State.Presets[$State.SelectedIndex]
}
function Set-Rdna2GuiStatus($State,[string]$Text) {$State.Status=[string]$Text;return $State.Status}
function Get-Rdna2GuiSavedPaths($State,$Preset) {
 $id=[string]$Preset.model_id
 if($State.Settings.models.ContainsKey($id)){return $State.Settings.models[$id]}
 return $null
}
function Resolve-Rdna2GuiModelPaths($State,$Preset) {
 # The runtime already knows catalog preset filenames and where model
 # folders are searched, so loading never opens a file picker. The picker
 # stays available only as the editor's explicit Browse button.
 $paths=Resolve-Rdna2KnownPaths $Preset $State.Settings (Get-Rdna2GuiDataDirectory $State)
 if($null -eq $paths){throw ('No model file was found for {0}. It has no saved path and its files are not in the model folders (LLAMA_RUNTIME_MODELS_DIR or D:\models). Open Edit preset and choose its GGUF file.' -f [string]$Preset.model_id)}
 $State.Settings.models[[string]$Preset.model_id]=$paths
 $State.Settings.lastPreset=[string]$Preset.model_id
 Write-Rdna2Settings $State.ConfigFile $State.Settings
 return $paths
}

# --- visual preset editor ---------------------------------------------------
# Drafts are plain ordered maps (field key -> string/bool) so the form, the
# converter and headless tests share one representation. Field definitions
# below mirror the catalog ini/request union; ranges are enforced by
# Test-Rdna2CustomPreset (launcher) - the same validator the server mirrors.

function Get-Rdna2GuiPresetFieldDefinitions {
 return @(
  @{Key='model';Label='Model file (GGUF)';Group='Files';Kind='path';Hint='The model weights file. Its name becomes the preset ID.'}
  @{Key='projector';Label='Vision projector (mmproj)';Group='Files';Kind='path';Hint='Optional matching vision projector (mmproj GGUF). Leave blank for text-only or embedded-vision models.'}
  @{Key='vision';Label='Vision model';Group='Files';Kind='check';Hint='Uses image input. Needs a projector above, unless the GGUF embeds vision.'}
  @{Key='ple';Label='PLE companion file';Group='Files';Kind='path';Hint='Optional PLE tensor companion (requires lazy mode on, below).'}
  @{Key='template';Label='Chat template file';Group='Template';Kind='path';Hint='Optional Jinja chat template. Blank uses the template embedded in the GGUF.'}
  @{Key='preserve_historical_reasoning';Label='Preserve historical reasoning';Group='Template';Kind='check';Hint='Keeps earlier reasoning blocks in the prompt history (reviewed templates only).'}
  @{Key='temperature';Label='Temperature';Group='Sampling';Kind='text';Hint='Randomness, 0 (deterministic) to 2. Folder default 0.4.'}
  @{Key='top_p';Label='Top P (nucleus)';Group='Sampling';Kind='text';Hint='Only sample from tokens whose cumulative probability is within this share (0-1).'}
  @{Key='top_k';Label='Top K';Group='Sampling';Kind='text';Hint='Only sample from the K most likely tokens (0 = off).'}
  @{Key='min_p';Label='Min P';Group='Sampling';Kind='text';Hint='Drop tokens below this share of the best token probability (0-1).'}
  @{Key='repeat_penalty';Label='Repeat penalty';Group='Sampling';Kind='text';Hint='Discourages repeated text. 1 = off, 0-2.'}
  @{Key='presence_penalty';Label='Presence penalty';Group='Sampling';Kind='text';Hint='Penalises tokens already present (-2 to 2).'}
  @{Key='frequency_penalty';Label='Frequency penalty';Group='Sampling';Kind='text';Hint='Penalises tokens by how often they appeared (-2 to 2).'}
  @{Key='max_tokens';Label='Max output tokens';Group='Sampling';Kind='text';Hint='Largest reply length (0 = no preset limit).'}
  @{Key='parallel_tool_calls';Label='Allow parallel tool calls';Group='Sampling';Kind='check';Hint='Let the model run several tools in one step.'}
  @{Key='tool_choice';Label='Tool choice';Group='Sampling';Kind='combo';Items=@('auto','none','required');Hint='Whether tool use is automatic, forbidden, or required.'}
  @{Key='reasoning_effort';Label='Reasoning effort';Group='Sampling';Kind='text';Hint='Optional server hint such as low/medium/high/xhigh. Blank = omit.'}
  @{Key='chat_template_kwargs';Label='Chat template kwargs (JSON)';Group='Template';Kind='text';Hint='Optional JSON object passed to the chat template, e.g. {"enable_thinking":true}. Blank = omit.'}
  @{Key='c';Label='Context length (tokens)';Group='Context & cache';Kind='text';Hint='Prompt + reply window. Cannot exceed the model native context.'}
  @{Key='cache-type-k';Label='KV cache type K';Group='Context & cache';Kind='combo';Items=@('q8_0','f16','bf16','f32','q4_0','q4_1','q5_0','q5_1','q6_0','q6_1','q3_0','q3_1','q2_0','q2_1','f8_e4m3','iq4_nl','kvarn2','kvarn3','kvarn4','kvarn5','kvarn6','kvarn8');Hint='Quantisation of the K cache. q8_0 is the release default.'}
  @{Key='cache-type-v';Label='KV cache type V';Group='Context & cache';Kind='combo';Items=@('q8_0','f16','bf16','f32','q4_0','q4_1','q5_0','q5_1','q6_0','q6_1','q3_0','q3_1','q2_0','q2_1','f8_e4m3','iq4_nl','kvarn2','kvarn3','kvarn4','kvarn5','kvarn6','kvarn8');Hint='Quantisation of the V cache. q8_0 is the release default.'}
  @{Key='kv-unified';Label='Unified KV cache';Group='Context & cache';Kind='combo';Items=@('false','true');Hint='Share one KV cache across slots.'}
  @{Key='kv-tail-tokens';Label='Exact KV tail tokens';Group='Context & cache';Kind='text';Hint='Optional number of newest tokens kept exact. Blank = server default.'}
  @{Key='flash-attn';Label='Flash attention';Group='Context & cache';Kind='combo';Items=@('on','off','auto');Hint='Faster attention math when the GPU supports it.'}
  @{Key='load-mode';Label='Load mode';Group='Context & cache';Kind='combo';Items=@('dio','mmap','auto','none','mlock','mmap+mlock');Hint='How weights stream from disk. dio avoids page-cache pressure.'}
  @{Key='device';Label='Device';Group='Context & cache';Kind='text';Hint='Optional GPU device name locked to this preset, e.g. ROCm0. Blank = any.'}
  @{Key='rope-freq-base';Label='RoPE freq base';Group='Context & cache';Kind='text';Hint='Optional rotary embedding base override. Blank = model default.'}
  @{Key='rope-freq-scale';Label='RoPE freq scale';Group='Context & cache';Kind='text';Hint='Optional rotary embedding scale override. Blank = model default.'}
  @{Key='threads';Label='CPU threads';Group='Performance';Kind='text';Hint='Threads for prompt processing.'}
  @{Key='threads-batch';Label='CPU threads (batch)';Group='Performance';Kind='text';Hint='Threads while generating token batches.'}
  @{Key='b';Label='Batch size';Group='Performance';Kind='text';Hint='Tokens processed per batch.'}
  @{Key='ub';Label='Micro-batch size';Group='Performance';Kind='text';Hint='Tokens per micro-batch (lower uses less memory).'}
  @{Key='n-gpu-layers';Label='GPU layers';Group='Performance';Kind='text';Hint='Layers offloaded to the GPU. 99 = all, 0 = CPU only.'}
  @{Key='image-max-tokens';Label='Image tokens (max)';Group='Performance';Kind='text';Hint='Optional cap on image tokens for vision models. Blank = default.'}
  @{Key='np';Label='Parallel slots';Group='Performance';Kind='text';Hint='Number of parallel slots (1 = single slot, the default). More slots use more memory.'}
  @{Key='spec-type';Label='Speculative type';Group='Speculative';Kind='combo';Items=@('none','draft-simple','draft-eagle3','draft-mtp','draft-dflash','draft-dspark','draft-dflash2','draft-lilicorr','ngram-simple','ngram-map-k','ngram-map-k4v','ngram-mod','ngram-cache','grammar-forced','archive-suffix','replay-memo','sssd','bitplane','jacobi','goose','knapspec');Hint='Draft-token speculation. none keeps generation simple and predictable.'}
  @{Key='spec-draft-model';Label='Draft model file';Group='Speculative';Kind='path';Hint='Draft GGUF for draft-* types. Shown when the type needs one.'}
  @{Key='spec-draft-n-max';Label='Draft tokens per step';Group='Speculative';Kind='text';Hint='Optional max draft tokens per step (0+). Blank = server default.'}
  @{Key='spec-draft-n-min';Label='Draft tokens min';Group='Speculative';Kind='text';Hint='Optional minimum draft tokens per step. Blank = server default.'}
  @{Key='spec-draft-n-ubatch';Label='Draft micro-batch';Group='Speculative';Kind='text';Hint='Optional draft micro-batch size (0 = inherit target). Blank = server default.'}
  @{Key='spec-draft-ngl';Label='Draft GPU layers';Group='Speculative';Kind='text';Hint='Optional: auto, all, or a layer count for the draft model. Blank = server default.'}
  @{Key='spec-draft-threads';Label='Draft CPU threads';Group='Speculative';Kind='text';Hint='Optional draft generation threads (0 or blank = server default).'}
  @{Key='spec-draft-threads-batch';Label='Draft batch threads';Group='Speculative';Kind='text';Hint='Optional draft batch threads. Blank = server default.'}
  @{Key='spec-draft-type-k';Label='Draft KV cache type K';Group='Speculative';Kind='combo';Items=@('','f32','f16','bf16','f8_e4m3','q8_0','q4_0','q4_1','iq4_nl','q5_0','q5_1','q6_0','q6_1','q3_0','q3_1','q2_0','q2_1','kvarn2','kvarn3','kvarn4','kvarn5','kvarn6','kvarn8');Hint='Draft model K cache type. Blank = server default.'}
  @{Key='spec-draft-type-v';Label='Draft KV cache type V';Group='Speculative';Kind='combo';Items=@('','f32','f16','bf16','f8_e4m3','q8_0','q4_0','q4_1','iq4_nl','q5_0','q5_1','q6_0','q6_1','q3_0','q3_1','q2_0','q2_1','kvarn2','kvarn3','kvarn4','kvarn5','kvarn6','kvarn8');Hint='Draft model V cache type. Blank = server default.'}
  @{Key='spec-draft-p-min';Label='Draft min probability';Group='Speculative';Kind='text';Hint='Optional greedy draft acceptance threshold. Blank = server default.'}
  @{Key='spec-draft-p-split';Label='Draft split probability';Group='Speculative';Kind='text';Hint='Optional speculative split probability. Blank = server default.'}
  @{Key='spec-draft-sampling';Label='Draft sampling';Group='Speculative';Kind='combo';Items=@('','greedy','probabilistic');Hint='How the draft model samples. Blank = server default.'}
  @{Key='spec-draft-backend-sampling';Label='Draft backend sampling';Group='Speculative';Kind='combo';Items=@('','true','false');Hint='Offload draft sampling to the backend. Blank = server default.'}
  @{Key='spec-draft-device';Label='Draft device';Group='Speculative';Kind='text';Hint='Optional draft device list, e.g. ROCm0 or none. Blank = follows main device.'}
  @{Key='spec-ngram-mod-n-min';Label='Ngram min tokens';Group='Speculative';Kind='text';Hint='Optional ngram-mod minimum tokens (0-1024). Blank = server default.'}
  @{Key='spec-ngram-mod-n-max';Label='Ngram max tokens';Group='Speculative';Kind='text';Hint='Optional ngram-mod maximum tokens (0-1024). Blank = server default.'}
  @{Key='spec-ngram-mod-n-match';Label='Ngram match length';Group='Speculative';Kind='text';Hint='Optional ngram-mod lookup length (1-1024). Blank = server default.'}
  @{Key='spec-grammar-forced-n-max';Label='Grammar-forced max';Group='Speculative';Kind='text';Hint='Optional grammar-forced max tokens (1-1024). Blank = server default.'}
  @{Key='ctx-checkpoints';Label='Context checkpoints';Group='Checkpointing';Kind='text';Hint='Saved KV checkpoints kept for rewinding within a conversation.'}
  @{Key='checkpoint-min-step';Label='Checkpoint min step';Group='Checkpointing';Kind='text';Hint='Minimum tokens between checkpoints.'}
  @{Key='n-predict';Label='Predict tokens';Group='Checkpointing';Kind='text';Hint='Generation length cap (-1 = until stop or context end).'}
  @{Key='lazy-mode';Label='Lazy mode';Group='Checkpointing';Kind='combo';Items=@('','on','auto','off');Hint='Defers loading parts of the model. Required on for PLE companions.'}
 )
}
function New-Rdna2GuiPresetDraft($Preset,$Paths) {
 $draft=[ordered]@{}
 $ini=if($null -ne $Preset){Get-Rdna2CacheValue $Preset 'ini' $null}else{$null}
 $request=if($null -ne $Preset){Get-Rdna2CacheValue $Preset 'request' $null}else{$null}
 $iniText={param($name,$default) $value=Get-Rdna2CacheValue $ini $name $null;if($null -eq $value -or [string]$value -eq ''){return $default};return [string]$value}
 $reqText={param($name,$default) $value=Get-Rdna2CacheValue $request $name $null;if($null -eq $value){return $default};if($value -is [double] -or $value -is [float] -or $value -is [decimal]){return [Convert]::ToString($value,[Globalization.CultureInfo]::InvariantCulture)};return [string]$value}
 $draft.model=if($null -ne $Paths){[string](Get-Rdna2CacheValue $Paths 'model' '')}else{''}
 $draft.projector=if($null -ne $Paths){[string](Get-Rdna2CacheValue $Paths 'projector' '')}else{''}
 $draft.vision=if($null -ne $Preset){[bool]$Preset.vision}else{$false}
 $draft.ple=if($null -ne $Paths){[string](Get-Rdna2CacheValue $Paths 'ple' '')}else{''}
 $draft.template=if($null -ne $Paths){[string](Get-Rdna2CacheValue $Paths 'template' '')}else{''}
 $draft.preserve_historical_reasoning=if($null -ne $Preset -and (Test-Rdna2PresetValue $Preset 'preserve_historical_reasoning')){[bool]$Preset.preserve_historical_reasoning}else{$false}
 $draft.temperature=& $reqText 'temperature' (& $iniText 'temp' '0.4')
 $draft.top_p=& $reqText 'top_p' '0.95';$draft.top_k=& $reqText 'top_k' '20';$draft.min_p=& $reqText 'min_p' '0'
 $draft.repeat_penalty=& $reqText 'repeat_penalty' '1';$draft.presence_penalty=& $reqText 'presence_penalty' '0';$draft.frequency_penalty=& $reqText 'frequency_penalty' '0'
 $draft.max_tokens=& $reqText 'max_tokens' '32768'
 $draft.parallel_tool_calls=if($null -ne $request){[bool](Get-Rdna2CacheValue $request 'parallel_tool_calls' $false)}else{$false}
 $draft.tool_choice=& $reqText 'tool_choice' 'auto'
 $draft.reasoning_effort=if($null -ne $request -and (Test-Rdna2PresetValue $request 'reasoning_effort')){[string]$request.reasoning_effort}else{''}
 $draft.chat_template_kwargs=if($null -ne $request -and (Test-Rdna2PresetValue $request 'chat_template_kwargs')){($request.chat_template_kwargs|ConvertTo-Json -Compress -Depth 8)}else{''}
 $draft.c=& $iniText 'c' '262144'
 $draft.'cache-type-k'=& $iniText 'cache-type-k' 'q8_0';$draft.'cache-type-v'=& $iniText 'cache-type-v' 'q8_0'
 $draft.'kv-unified'=& $iniText 'kv-unified' 'false'
 $draft.'kv-tail-tokens'=& $iniText 'kv-tail-tokens' ''
 $draft.'flash-attn'=& $iniText 'flash-attn' 'on'
 $draft.'load-mode'=& $iniText 'load-mode' 'dio'
 $draft.device=& $iniText 'device' ''
 $draft.'rope-freq-base'=& $iniText 'rope-freq-base' ''
 $draft.'rope-freq-scale'=& $iniText 'rope-freq-scale' ''
 $draft.threads=& $iniText 'threads' '8';$draft.'threads-batch'=& $iniText 'threads-batch' '8'
 $draft.b=& $iniText 'b' '512';$draft.ub=& $iniText 'ub' '512'
 $draft.'n-gpu-layers'=& $iniText 'n-gpu-layers' '99'
 $draft.'image-max-tokens'=& $iniText 'image-max-tokens' ''
 $draft.np=& $iniText 'np' '1'
 $draft.'spec-type'=& $iniText 'spec-type' 'none'
 $draft.'spec-draft-model'=if($null -ne $Paths){[string](Get-Rdna2CacheValue $Paths 'draft' '')}else{''}
 $draft.'spec-draft-n-max'=& $iniText 'spec-draft-n-max' ''
 $draft.'spec-draft-n-min'=& $iniText 'spec-draft-n-min' ''
 $draft.'spec-draft-n-ubatch'=& $iniText 'spec-draft-n-ubatch' ''
 $draft.'spec-draft-ngl'=& $iniText 'spec-draft-ngl' ''
 $draft.'spec-draft-threads'=& $iniText 'spec-draft-threads' ''
 $draft.'spec-draft-threads-batch'=& $iniText 'spec-draft-threads-batch' ''
 $draft.'spec-draft-type-k'=& $iniText 'spec-draft-type-k' ''
 $draft.'spec-draft-type-v'=& $iniText 'spec-draft-type-v' ''
 $draft.'spec-draft-p-min'=& $iniText 'spec-draft-p-min' ''
 $draft.'spec-draft-p-split'=& $iniText 'spec-draft-p-split' ''
 $draft.'spec-draft-sampling'=& $iniText 'spec-draft-sampling' ''
 $draft.'spec-draft-backend-sampling'=& $iniText 'spec-draft-backend-sampling' ''
 $draft.'spec-draft-device'=& $iniText 'spec-draft-device' ''
 $draft.'spec-ngram-mod-n-min'=& $iniText 'spec-ngram-mod-n-min' ''
 $draft.'spec-ngram-mod-n-max'=& $iniText 'spec-ngram-mod-n-max' ''
 $draft.'spec-ngram-mod-n-match'=& $iniText 'spec-ngram-mod-n-match' ''
 $draft.'spec-grammar-forced-n-max'=& $iniText 'spec-grammar-forced-n-max' ''
 $draft.'ctx-checkpoints'=& $iniText 'ctx-checkpoints' '32'
 $draft.'checkpoint-min-step'=& $iniText 'checkpoint-min-step' '8192'
 $draft.'n-predict'=& $iniText 'n-predict' '-1'
 $draft.'lazy-mode'=& $iniText 'lazy-mode' ''
 return $draft
}
function ConvertFrom-Rdna2GuiPresetDraft($Draft,$Metadata=$null) {
 $modelPath=[string]$Draft.model
 if([string]::IsNullOrWhiteSpace($modelPath)){throw 'Choose a model GGUF file first.'}
 if($null -eq $Metadata){
  if(!(Test-Path -LiteralPath $modelPath -PathType Leaf)){throw "Model file does not exist: $modelPath"}
  $Metadata=Get-Rdna2GgufMetadata $modelPath
 }
 $fileName=[IO.Path]::GetFileName($modelPath)
 $nativeContext=[long](Get-Rdna2CacheValue $Metadata 'context_length' 0)
 if($nativeContext -lt 1){throw "The GGUF does not declare a native context length: $modelPath"}
 $contextText=[string]$Draft.c;$context=0L
 if(![long]::TryParse($contextText,[ref]$context) -or $context -lt 1 -or $context -gt $nativeContext){throw "Context length '$contextText' must be between 1 and the model native context ($nativeContext)."}
 $ini=[ordered]@{'spec-type'=[string]$Draft.'spec-type';model='@MODEL_ROOT@/'+$fileName;c=$contextText;b=[string]$Draft.b;ub=[string]$Draft.ub;'cache-type-k'=[string]$Draft.'cache-type-k';'cache-type-v'=[string]$Draft.'cache-type-v';'ctx-checkpoints'=[string]$Draft.'ctx-checkpoints';'flash-attn'=[string]$Draft.'flash-attn';'load-mode'=[string]$Draft.'load-mode';'n-gpu-layers'=[string]$Draft.'n-gpu-layers';np=[string]$Draft.np;temp=[string]$Draft.temperature;threads=[string]$Draft.threads;'threads-batch'=[string]$Draft.'threads-batch';'checkpoint-min-step'=[string]$Draft.'checkpoint-min-step';jinja='true';'kv-unified'=[string]$Draft.'kv-unified';'n-predict'=[string]$Draft.'n-predict'}
 foreach($optional in @('kv-tail-tokens','image-max-tokens','device','rope-freq-base','rope-freq-scale','spec-draft-n-max','spec-draft-n-min','spec-draft-n-ubatch','spec-draft-ngl','spec-draft-threads','spec-draft-threads-batch','spec-draft-type-k','spec-draft-type-v','spec-draft-p-min','spec-draft-p-split','spec-draft-sampling','spec-draft-backend-sampling','spec-draft-device','spec-ngram-mod-n-min','spec-ngram-mod-n-max','spec-ngram-mod-n-match','spec-grammar-forced-n-max')){
  $value=[string]$Draft[$optional]
  if($value.Trim()){$ini[$optional]=$value.Trim()}
 }
 $lazyMode=[string]$Draft.'lazy-mode'
 if($lazyMode.Trim()){$ini['lazy-mode']=$lazyMode.Trim()}
 $projectorPath=[string]$Draft.projector
 $vision=[bool]$Draft.vision -or [bool]$Metadata.vision
 if($projectorPath.Trim()){
  $ini.mmproj='@PROJECTOR_ROOT@/'+[IO.Path]::GetFileName($projectorPath);$vision=$true
 }
 $plePath=[string]$Draft.ple
 if($plePath.Trim()){$ini.ple='@MODEL_ROOT@/'+[IO.Path]::GetFileName($plePath)}
 $draftPath=[string]$Draft.'spec-draft-model'
 if($draftPath.Trim()){$ini.'spec-draft-model'='@DRAFT_ROOT@/'+[IO.Path]::GetFileName($draftPath)}
 $templatePath=[string]$Draft.template
 if($templatePath.Trim()){$ini.'chat-template-file'='@TEMPLATE_ROOT@/'+[IO.Path]::GetFileName($templatePath)}
 $toDouble={param($name,$text) $parsed=0.0;if(![double]::TryParse([string]$text,[Globalization.NumberStyles]::Float,[Globalization.CultureInfo]::InvariantCulture,[ref]$parsed)){throw "Field '$name' must be a number: $text"};return $parsed}
 $toLong={param($name,$text) $parsed=0L;if(![long]::TryParse([string]$text,[ref]$parsed)){throw "Field '$name' must be a whole number: $text"};return $parsed}
 $request=[ordered]@{max_tokens=(& $toLong 'max_tokens' $Draft.max_tokens);temperature=(& $toDouble 'temperature' $Draft.temperature);top_p=(& $toDouble 'top_p' $Draft.top_p);top_k=(& $toLong 'top_k' $Draft.top_k);min_p=(& $toDouble 'min_p' $Draft.min_p);repeat_penalty=(& $toDouble 'repeat_penalty' $Draft.repeat_penalty);presence_penalty=(& $toDouble 'presence_penalty' $Draft.presence_penalty);frequency_penalty=(& $toDouble 'frequency_penalty' $Draft.frequency_penalty);parallel_tool_calls=[bool]$Draft.parallel_tool_calls;tool_choice=[string]$Draft.tool_choice}
 $effort=[string]$Draft.reasoning_effort
 if($effort.Trim()){$request.reasoning_effort=$effort.Trim()}
 $kwargsText=[string]$Draft.chat_template_kwargs
 if($kwargsText.Trim()){
  try{$kwargs=$kwargsText.Trim()|ConvertFrom-Json}catch{throw "Chat template kwargs must be a JSON object: $($_.Exception.Message)"}
  if($null -eq $kwargs -or $kwargs -is [string] -or $kwargs -is [array]){throw 'Chat template kwargs must be a JSON object.'}
  $request.chat_template_kwargs=$kwargs
 }
 $preset=[pscustomobject]@{model_id=$fileName;alias=$fileName;request=[pscustomobject]$request;ini=[pscustomobject]$ini;vision=$vision;custom=$true;native_context_length=$nativeContext;context_capped=($context -lt $nativeContext);gguf_architecture=[string](Get-Rdna2CacheValue $Metadata 'architecture' '');gguf_name=[string](Get-Rdna2CacheValue $Metadata 'name' '');has_chat_template=[bool](Get-Rdna2CacheValue $Metadata 'has_chat_template' $false);embedded_vision=[bool]$Metadata.vision}
 if([bool]$Draft.preserve_historical_reasoning){$preset|Add-Member -NotePropertyName preserve_historical_reasoning -NotePropertyValue $true}
 Test-Rdna2CustomPreset $preset|Out-Null
 $paths=@{model=$modelPath;projector=$projectorPath;template=$templatePath;ple=$plePath;draft=$draftPath}
 return [pscustomobject]@{Preset=$preset;Paths=$paths}
}
function Update-Rdna2GuiPresetState($State) {
 $dataDirectory=Get-Rdna2GuiDataDirectory $State
 $State.Presets=@(Get-Rdna2PresetList $State.Root $State.Settings $dataDirectory)
 $State.Rows=@(Get-Rdna2GuiModelRows $State.Presets (Get-Rdna2GuiCatalogIds $State.Root) $State.Settings $dataDirectory)
 if($State.Rows.Count -eq 0){$State.SelectedIndex=-1;return}
 if($State.SelectedIndex -lt 0 -or $State.SelectedIndex -ge $State.Rows.Count){$State.SelectedIndex=Get-Rdna2GuiPreselectIndex $State}
}
function Save-Rdna2GuiCustomPreset($State,$Preset,$Paths) {
 $dataDirectory=Get-Rdna2GuiDataDirectory $State
 [void](Save-Rdna2StoreCustomPreset $dataDirectory $Preset $Paths)
 $id=[string]$Preset.model_id
 $State.Settings.models[$id]=@{model=[string](Get-Rdna2CacheValue $Paths 'model' '');projector=[string](Get-Rdna2CacheValue $Paths 'projector' '');template=[string](Get-Rdna2CacheValue $Paths 'template' '');ple=[string](Get-Rdna2CacheValue $Paths 'ple' '');draft=[string](Get-Rdna2CacheValue $Paths 'draft' '')}
 Write-Rdna2Settings $State.ConfigFile $State.Settings
 Update-Rdna2GuiPresetState $State
 for($i=0;$i -lt $State.Rows.Count;$i++){if([string]$State.Rows[$i].ModelId -ceq $id){$State.SelectedIndex=$i;break}}
 return $Preset
}
function Remove-Rdna2GuiCustomPreset($State,[string]$PresetId) {
 $preset=@($State.Presets|Where-Object{[string]$_.model_id -ceq $PresetId})|Select-Object -First 1
 if($null -eq $preset){throw "Preset not found: $PresetId"}
 if(!(Get-Rdna2CacheValue $preset 'custom' $false)){throw 'Built-in presets are read-only. Only custom presets can be deleted.'}
 $dataDirectory=Get-Rdna2GuiDataDirectory $State
 [void](Remove-Rdna2StoreCustomPreset $dataDirectory $PresetId)
 if($State.Settings.models.ContainsKey($PresetId)){$State.Settings.models.Remove($PresetId)}
 Write-Rdna2Settings $State.ConfigFile $State.Settings
 Update-Rdna2GuiPresetState $State
 return $true
}
function Reset-Rdna2GuiModelList($ListView,$State) {
 $images=New-Object Windows.Forms.ImageList
 $images.ImageSize=New-Object Drawing.Size(16,16)
 $images.ColorDepth=[Windows.Forms.ColorDepth]::Depth32Bit
 $imageKeys=@{}
 foreach($row in @($State.Rows)){
  if(!$imageKeys.ContainsKey($row.Family)){$imageKeys[$row.Family]=$imageKeys.Count;[void]$images.Images.Add([string]$row.Family,(New-Rdna2GuiBadge $row.Color $row.Family))}
 }
 $oldImages=$ListView.SmallImageList
 $ListView.SmallImageList=$images
 $ListView.Items.Clear()
 foreach($row in @($State.Rows)){
  $item=New-Object Windows.Forms.ListViewItem($row.Label)
  [void]$item.SubItems.Add($row.Family)
  $sourceText=if($row.Override){'custom override'}elseif($row.Custom){'custom'}else{'catalog'}
  [void]$item.SubItems.Add($sourceText)
  $item.ImageIndex=[int]$imageKeys[$row.Family]
  $item.Tag=[int]$row.Index
  $item.ToolTipText=[string]$row.ModelId+$(if($row.Override){' — custom override of built-in profile'}else{''})
  [void]$ListView.Items.Add($item)
 }
 if($State.SelectedIndex -ge 0 -and $ListView.Items.Count -gt $State.SelectedIndex){$ListView.Items[$State.SelectedIndex].Selected=$true}
 if($null -ne $oldImages){try{$oldImages.Dispose()}catch{}}
}
function New-Rdna2GuiPresetEditorForm($State,$Draft,[string]$OverrideModelId='') {
 Add-Type -AssemblyName System.Windows.Forms
 Add-Type -AssemblyName System.Drawing
 $form=New-Object Windows.Forms.Form
 $form.Name='PresetEditorForm'
 $form.Text=if([string]$Draft.model){'Edit custom preset'}else{'New custom preset'}
 $form.ClientSize=New-Object Drawing.Size(760,660)
 $form.MinimumSize=New-Object Drawing.Size(640,480)
 $form.StartPosition=[Windows.Forms.FormStartPosition]::CenterParent
 $form.Font=New-Object Drawing.Font('Segoe UI',9)
 $scroll=New-Object Windows.Forms.Panel
 $scroll.Name='EditorScroll';$scroll.Dock=[Windows.Forms.DockStyle]::Fill;$scroll.AutoScroll=$true
 $stack=New-Object Windows.Forms.FlowLayoutPanel
 $stack.Name='EditorStack';$stack.FlowDirection=[Windows.Forms.FlowDirection]::TopDown;$stack.WrapContents=$false;$stack.AutoSize=$true;$stack.Padding=New-Object Windows.Forms.Padding(10,10,10,10)
 $toolTip=New-Object Windows.Forms.ToolTip
 if($OverrideModelId){
  $overrideNote=New-Object Windows.Forms.Label
  $overrideNote.Name='EditorOverrideNote'
  $overrideNote.Text='This custom preset overrides the built-in profile with the same file name. Restoring brings back the built-in preset.'
  $overrideNote.AutoSize=$true;$overrideNote.MaximumSize=New-Object Drawing.Size(700,0)
  [void]$stack.Controls.Add($overrideNote)
 }
 $groups=[ordered]@{}
 foreach($field in @(Get-Rdna2GuiPresetFieldDefinitions)){$existing=@($groups[$field.Group]|Where-Object{$null -ne $_});$groups[$field.Group]=@($existing)+$field}
 foreach($groupName in @($groups.Keys)){
  $box=New-Object Windows.Forms.GroupBox
  $box.Name=('Group_'+($groupName -replace '\s',''));$box.Text=$groupName;$box.AutoSize=$true;$box.Padding=New-Object Windows.Forms.Padding(8,8,8,8)
  $grid=New-Object Windows.Forms.TableLayoutPanel
  $grid.Dock=[Windows.Forms.DockStyle]::Fill;$grid.ColumnCount=3;$grid.AutoSize=$true
  [void]$grid.ColumnStyles.Add((New-Object Windows.Forms.ColumnStyle([Windows.Forms.SizeType]::Absolute,230)))
  [void]$grid.ColumnStyles.Add((New-Object Windows.Forms.ColumnStyle([Windows.Forms.SizeType]::Percent,100)))
  [void]$grid.ColumnStyles.Add((New-Object Windows.Forms.ColumnStyle([Windows.Forms.SizeType]::Absolute,78)))
  $rowIndex=0
  foreach($field in @($groups[$groupName])){
   $label=New-Object Windows.Forms.Label
   $label.Text=[string]$field.Label;$label.AutoSize=$true;$label.Anchor='Left'
   [void]$grid.Controls.Add($label,0,$rowIndex)
   $control=$null
   if([string]$field.Kind -eq 'path'){
    $control=New-Object Windows.Forms.TextBox
    $control.Name=('Field_'+$field.Key);$control.Text=[string]$Draft[$field.Key];$control.Anchor='Left,Right';$control.Width=340
    $browse=New-Object Windows.Forms.Button
    $browse.Name=('Browse_'+$field.Key);$browse.Text='Browse…';$browse.Width=72;$browse.Anchor='Left'
    $browse.Tag=[string]$field.Key
    [void]$grid.Controls.Add($browse,2,$rowIndex)
   }elseif([string]$field.Kind -eq 'combo'){
    $control=New-Object Windows.Forms.ComboBox
    $control.Name=('Field_'+$field.Key);$control.DropDownStyle=[Windows.Forms.ComboBoxStyle]::DropDownList;$control.Anchor='Left';$control.Width=340
    foreach($item in @($field.Items)){[void]$control.Items.Add([string]$item)}
    $current=[string]$Draft[$field.Key]
    if(@($field.Items|ForEach-Object{[string]$_}) -contains $current){$control.SelectedItem=$current}elseif($control.Items.Count -gt 0){$control.SelectedIndex=0}
   }elseif([string]$field.Kind -eq 'check'){
    $control=New-Object Windows.Forms.CheckBox
    $control.Name=('Field_'+$field.Key);$control.Text='';$control.Checked=[bool]$Draft[$field.Key];$control.AutoSize=$true;$control.Anchor='Left'
   }elseif([string]$field.Kind -eq 'locked'){
    $control=New-Object Windows.Forms.TextBox
    $control.Name=('Field_'+$field.Key);$control.Text=[string]$Draft[$field.Key];$control.ReadOnly=$true;$control.Enabled=$false;$control.Width=340;$control.Anchor='Left'
   }else{
    $control=New-Object Windows.Forms.TextBox
    $control.Name=('Field_'+$field.Key);$control.Text=[string]$Draft[$field.Key];$control.Width=340;$control.Anchor='Left'
   }
   [void]$grid.Controls.Add($control,1,$rowIndex)
   if($field.Hint){$toolTip.SetToolTip($control,[string]$field.Hint);$toolTip.SetToolTip($label,[string]$field.Hint)}
   $rowIndex++
  }
  [void]$grid.RowStyles.Add((New-Object Windows.Forms.RowStyle([Windows.Forms.SizeType]::Absolute,24)))
  $box.Controls.Add($grid)
  $stack.Controls.Add($box)
 }
 [void]$scroll.Controls.Add($stack)
 [void]$form.Controls.Add($scroll)
 $errorLabel=New-Object Windows.Forms.Label
 $errorLabel.Name='EditorError';$errorLabel.Text='';$errorLabel.ForeColor=[Drawing.Color]::FromArgb(255,180,60,60);$errorLabel.Dock=[Windows.Forms.DockStyle]::Bottom;$errorLabel.Height=42;$errorLabel.AutoSize=$false
 [void]$form.Controls.Add($errorLabel)
 $buttonPanel=New-Object Windows.Forms.FlowLayoutPanel
 $buttonPanel.Name='EditorButtons';$buttonPanel.Dock=[Windows.Forms.DockStyle]::Bottom;$buttonPanel.Height=40;$buttonPanel.FlowDirection='LeftToRight';$buttonPanel.Padding=New-Object Windows.Forms.Padding(10,6,10,6)
 $saveButton=New-Object Windows.Forms.Button;$saveButton.Name='EditorSaveButton';$saveButton.Text='Save preset';$saveButton.Width=110;$saveButton.Height=28
 $cancelButton=New-Object Windows.Forms.Button;$cancelButton.Name='EditorCancelButton';$cancelButton.Text='Cancel';$cancelButton.Width=90;$cancelButton.Height=28;$cancelButton.DialogResult=[Windows.Forms.DialogResult]::Cancel
 if($OverrideModelId){
  $restoreButton=New-Object Windows.Forms.Button;$restoreButton.Name='EditorRestoreButton';$restoreButton.Text='Restore built-in';$restoreButton.Width=110;$restoreButton.Height=28
  [void]$buttonPanel.Controls.Add($restoreButton)
 }
 [void]$buttonPanel.Controls.Add($saveButton);[void]$buttonPanel.Controls.Add($cancelButton)
 [void]$form.Controls.Add($buttonPanel)
 $form.AcceptButton=$saveButton
 $form.CancelButton=$cancelButton
 return $form
}
function Get-Rdna2GuiPresetDraftFromForm($Form) {
 $draft=[ordered]@{}
 foreach($field in @(Get-Rdna2GuiPresetFieldDefinitions)){
  $control=$Form.Controls.Find(('Field_'+$field.Key),$true)
  if($control.Count -ne 1){throw "Editor field '$($field.Key)' is missing."}
  $draft[$field.Key]=if($control[0] -is [Windows.Forms.CheckBox]){[bool]$control[0].Checked}elseif($control[0] -is [Windows.Forms.ComboBox]){[string]$control[0].SelectedItem}else{[string]$control[0].Text}
 }
 return $draft
}
function Connect-Rdna2GuiPresetEditorForm($State,$Form,[string]$OverrideModelId='') {
 # Handlers resolve controls through the script context at click time:
 # PowerShell scriptblocks do not capture locals the way C# closures do.
 $script:Rdna2GuiEditorContext=@{State=$State;Form=$Form;Result=$null;OverrideModelId=$OverrideModelId;Restored=$false}
 if($OverrideModelId){
  $restoreButtons=$Form.Controls.Find('EditorRestoreButton',$true)
  if($restoreButtons.Count -eq 1){
   $restoreButtons[0].Add_Click({
    $editorContext=$script:Rdna2GuiEditorContext
    $formScope=$editorContext.Form
    $errorLabel=(Get-Rdna2GuiControl $formScope 'EditorError')
    try{
     [void](Remove-Rdna2GuiCustomPreset $editorContext.State ([string]$editorContext.OverrideModelId))
     $editorContext.Restored=$true
     $formScope.DialogResult=[Windows.Forms.DialogResult]::OK
     $formScope.Close()
    }catch{$errorLabel.Text=$_.Exception.Message}
   })
  }
 }
 foreach($field in @(Get-Rdna2GuiPresetFieldDefinitions|Where-Object{$_.Kind -eq 'path'})){
  $browse=$Form.Controls.Find(('Browse_'+$field.Key),$true)[0]
  $browse.Add_Click({param($sender,$eventArgs)
   $key=[string]$sender.Tag
   $box=$script:Rdna2GuiEditorContext.Form.Controls.Find(('Field_'+$key),$true)[0]
   $expected=if($box.Text){[IO.Path]::GetFileName($box.Text)}else{'model.gguf'}
   $isTemplate=($key -eq 'template')
   if($isTemplate){$expected='template.jinja'}
   $chosen=Select-Rdna2File ('Choose '+$key) $expected -Template:$isTemplate
   if($chosen){$box.Text=$chosen}
  })
 }
 $applySpecVisibility={
  $formScope=$script:Rdna2GuiEditorContext.Form
  $combo=$formScope.Controls.Find('Field_spec-type',$true)[0]
  $needsDraft=[string]$combo.SelectedItem -in @('draft-simple','draft-eagle3','draft-mtp','draft-dflash','draft-dspark','draft-dflash2','draft-lilicorr')
  $formScope.Controls.Find('Field_spec-draft-model',$true)[0].Enabled=$needsDraft
  $formScope.Controls.Find('Browse_spec-draft-model',$true)[0].Enabled=$needsDraft
 }
 $specCombo=$Form.Controls.Find('Field_spec-type',$true)[0]
 $specCombo.Add_SelectedIndexChanged($applySpecVisibility)
 & $applySpecVisibility
 (Get-Rdna2GuiControl $Form 'EditorSaveButton').Add_Click({
  $formScope=$script:Rdna2GuiEditorContext.Form
  $errorLabel=(Get-Rdna2GuiControl $formScope 'EditorError')
  try{
   $draft=Get-Rdna2GuiPresetDraftFromForm $formScope
   $converted=ConvertFrom-Rdna2GuiPresetDraft $draft
   Test-Rdna2ModelPaths $converted.Preset $converted.Paths|Out-Null
   $script:Rdna2GuiEditorContext.Result=$converted
   $formScope.DialogResult=[Windows.Forms.DialogResult]::OK
   $formScope.Close()
  }catch{
   $errorLabel.Text=$_.Exception.Message
  }
 })
}

# --- bind address / API key -------------------------------------------------

function New-Rdna2GuiApiKey() {
 # Eight characters in two groups, from an alphabet without look-alikes
 # (no 0/O, 1/I/L, U): easy to read and thumb-type on a phone.
 $alphabet='23456789ABCDEFGHJKLMNPQRSTVWXYZ'
 $pick={param($n) -join (1..$n | ForEach-Object { $alphabet[(Get-Random -Maximum $alphabet.Length)] })}
 return ((& $pick 4)+'-'+(& $pick 4))
}
function Set-Rdna2GuiPhoneMode($State,$Controls,[bool]$Enabled,[bool]$NoKey=$false) {
 # One switch for the only decision a user has to make: use it from another
 # device or not. The bind address and the key follow from it.
 if($Enabled){
  $Controls.BindAddressBox.Text='0.0.0.0'
  if($NoKey){$Controls.ApiKeyBox.Text=''}
  elseif([string]::IsNullOrWhiteSpace([string]$Controls.ApiKeyBox.Text)){$Controls.ApiKeyBox.Text=New-Rdna2GuiApiKey}
 }else{
  $Controls.BindAddressBox.Text='127.0.0.1'
  $Controls.ApiKeyBox.Text=''
  $NoKey=$false
 }
 if($Controls.ContainsKey('NoKeyCheckBox')){$Controls.NoKeyCheckBox.Visible=$Enabled;$Controls.NoKeyCheckBox.Checked=$NoKey}
 $Controls.BindAddressBox.Visible=$Enabled
 $Controls.ApiKeyBox.Visible=($Enabled -and -not $NoKey)
 foreach($name in 'BindAddressLabel','ApiKeyLabel'){if($Controls.ContainsKey($name)){$Controls[$name].Visible=($Enabled -and -not $NoKey)}}
 if($Controls.ContainsKey('HintLabel')){
  $Controls.HintLabel.Text=$(if(!$Enabled){'This PC only. Tick the box above to use it from your phone or another device.'}
   elseif($NoKey){'No key: any device on this network can use the runtime and read the archive. Only do this on a network you trust.'}
   else{'On your phone (same wifi): open the address below and type the key in Settings. Away from home: use a VPN first.'})
 }
}
function ConvertTo-Rdna2GuiBindAddress([string]$BindAddress) {
 if([string]::IsNullOrWhiteSpace($BindAddress)){return '127.0.0.1'}
 $value=$BindAddress.Trim()
 $candidate=$value
 if($value -match '^\[(.+)\]$'){$candidate=$Matches[1]}
 [Net.IPAddress]$address=$null
 if([Net.IPAddress]::TryParse($candidate,[ref]$address)){return $address.ToString()}
 if($value -match '^[0-9A-Za-z][0-9A-Za-z\.\-]*$'){return $value}
 throw "Invalid bind address: $BindAddress"
}
function Test-Rdna2GuiLoopback([string]$BindAddress) {
 $value=ConvertTo-Rdna2GuiBindAddress $BindAddress
 return ($value -in @('127.0.0.1','localhost','::1','[::1]'))
}
function Assert-Rdna2GuiBindInput([string]$BindAddress,[string]$ApiKey,[switch]$AllowNoKey) {
 $bind=ConvertTo-Rdna2GuiBindAddress $BindAddress
 if(!(Test-Rdna2GuiLoopback $bind) -and [string]::IsNullOrWhiteSpace($ApiKey) -and !$AllowNoKey){throw 'An API key is required when the server is reachable beyond localhost (or tick "No key - I trust this network").'}
 return $bind
}
function Get-Rdna2GuiServerUri([string]$BindAddress,[int]$Port) {
 if($Port -lt 1 -or $Port -gt 65535){throw 'Invalid port'}
 $bind=ConvertTo-Rdna2GuiBindAddress $BindAddress
 $hostName=$bind
 if($bind -in @('0.0.0.0','::','[::]')){$hostName='127.0.0.1'}elseif($bind -match ':'){$hostName='['+($bind -replace '[\[\]]','')+']'}
 return "http://${hostName}:$Port/"
}
function Test-Rdna2GuiServerReady([string]$Uri,[int]$TimeoutSec=1) {
 if([string]::IsNullOrWhiteSpace($Uri)){return $false}
 try{$response=Invoke-WebRequest -Uri ($Uri.TrimEnd('/')+'/health') -UseBasicParsing -TimeoutSec $TimeoutSec;return ([int]$response.StatusCode -eq 200)}catch{return $false}
}
function Find-Rdna2GuiReadyUrl([string]$Text) {
 if([string]::IsNullOrEmpty($Text)){return ''}
 $match=[regex]::Match($Text,'(?m)^\s*Ready:\s*(http://[^\s]+)\s*$')
 if(!$match.Success){return ''}
 return $match.Groups[1].Value
}

# --- launch configuration and child process ---------------------------------

function Get-Rdna2GuiHostPath {
 $process=[Diagnostics.Process]::GetCurrentProcess()
 try{return $process.MainModule.FileName}finally{$process.Dispose()}
}
function New-Rdna2GuiLaunchConfig($State,$Preset,$Paths) {
 if($null -eq $Preset){throw 'A model preset is required.'}
 if($null -eq $Paths){throw 'Saved model paths are required.'}
 $bind=Assert-Rdna2GuiBindInput ([string]$State.BindAddress) ([string]$State.ApiKey) -AllowNoKey:([bool]$State.NoKeyTrusted)
 return [pscustomobject]@{Root=[IO.Path]::GetFullPath([string]$State.Root);ConfigFile=[IO.Path]::GetFullPath([string]$State.ConfigFile);PresetId=[string]$Preset.model_id;BindAddress=$bind;ApiKey=[string]$State.ApiKey;HudEnabled=[bool]$State.HudEnabled;HudTrayOff=$true}
}
function New-Rdna2GuiRunnerText {
 # Runs in a separate hidden host: it re-reads settings, holds the package
 # mutex and blocks inside Start-Rdna2Runtime (the console loop owner).
 return @'
param([string]$ConfigFile)
$ErrorActionPreference = 'Stop'
$config = Get-Content -LiteralPath $ConfigFile -Raw | ConvertFrom-Json
Remove-Item -LiteralPath $ConfigFile -Force -ErrorAction SilentlyContinue
$root = [string]$config.Root
Write-Host ('RDNA2 GUI runtime: ' + $root)
. (Join-Path $root 'RDNA2.Launcher.ps1')
$settings = Read-Rdna2Settings ([string]$config.ConfigFile)
$preset = $null
foreach ($candidate in @(Get-Rdna2PresetList $root $settings (Get-Rdna2DataDirectory $root))) { if ([string]$candidate.model_id -ceq [string]$config.PresetId) { $preset = $candidate; break } }
if ($null -eq $preset) { throw ('The selected preset is no longer configured: ' + [string]$config.PresetId) }
$paths = Get-Rdna2PresetPaths $settings $preset (Get-Rdna2DataDirectory $root)
if ($null -eq $paths) { throw 'The selected preset has no saved model paths.' }
$self = [Diagnostics.Process]::GetCurrentProcess()
try { $allowed = [long]$self.ProcessorAffinity.ToInt64(); $limited = $allowed -band 255; if ($limited -ne 0) { $self.ProcessorAffinity = [IntPtr]::new($limited) } } catch {}
try { $self.PriorityClass = 'BelowNormal' } catch {}
$self.Dispose()
$sha = [Security.Cryptography.SHA256]::Create()
try { $identity = ([BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($root.ToLowerInvariant())))).Replace('-', '').Substring(0, 24) } finally { $sha.Dispose() }
$mutex = New-Object Threading.Mutex($false, ('Local\RDNA2Portable-' + $identity))
$held = $false
$pidFile = Join-Path (Get-Rdna2DataDirectory $root) 'gui-runner.pid'
try {
 try { $held = $mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $held = $true }
 if (-not $held) { Write-Host 'This package is already running. Use its open launcher window to select or stop a model.'; exit 0 }
 try { [IO.File]::WriteAllText($pidFile, [string]$PID) } catch {}
 $allowNoKey = [string]::IsNullOrWhiteSpace([string]$config.ApiKey)
 $hudEnabled = if ($config.PSObject.Properties.Name -contains 'HudEnabled') { [bool]$config.HudEnabled } else { $true }
 $hudTrayOff = if ($config.PSObject.Properties.Name -contains 'HudTrayOff') { [bool]$config.HudTrayOff } else { $true }
 Start-Rdna2Runtime $root $preset $paths $settings -NoBrowser -BindAddress ([string]$config.BindAddress) -ApiKey ([string]$config.ApiKey) -AllowNoKey:$allowNoKey -NoHud:(-not $hudEnabled) -HudTrayOff:$hudTrayOff
} finally { if ($held) { try { if ([IO.File]::ReadAllText($pidFile).Trim() -eq [string]$PID) { [IO.File]::Delete($pidFile) } } catch {}; $mutex.ReleaseMutex() }; $mutex.Dispose() }
'@
}
function New-Rdna2GuiLaunchSpec($State,$Config,[string]$HostPath) {
 if([string]::IsNullOrWhiteSpace($HostPath)){$HostPath=Get-Rdna2GuiHostPath}
 $dataDirectory=Get-Rdna2GuiDataDirectory $State
 $tmpDirectory=Join-Path $dataDirectory 'tmp';New-Item -ItemType Directory -Force -Path $tmpDirectory|Out-Null
 $logDirectory=Join-Path $dataDirectory 'logs';New-Item -ItemType Directory -Force -Path $logDirectory|Out-Null
 $identity=[Guid]::NewGuid().ToString('N')
 $runnerPath=Join-Path $tmpDirectory "gui-run-$identity.ps1"
 $configPath=Join-Path $tmpDirectory "gui-run-$identity.json"
 [IO.File]::WriteAllText($runnerPath,(New-Rdna2GuiRunnerText),$script:Rdna2GuiUtf8)
 [IO.File]::WriteAllText($configPath,($Config|ConvertTo-Json -Depth 6),$script:Rdna2GuiUtf8)
 $stamp=[DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')+'-'+$identity.Substring(0,6)
 $logFile=Join-Path $logDirectory "$stamp-gui-runtime.out.log"
 $errorLogFile=Join-Path $logDirectory "$stamp-gui-runtime.err.log"
 $arguments=@('-NoLogo','-NoProfile','-ExecutionPolicy','Bypass','-File',$runnerPath,'-ConfigFile',$configPath)
 return [pscustomobject]@{FilePath=$HostPath;Arguments=$arguments;WorkingDirectory=[string]$State.Root;LogFile=$logFile;ErrorLogFile=$errorLogFile;RunnerPath=$runnerPath;ConfigPath=$configPath;CommandLine=(($arguments|ForEach-Object{ConvertTo-Rdna2Argument ([string]$_)}) -join ' ')}
}
function Start-Rdna2GuiProcess($State,$Spec) {
 if(Test-Rdna2GuiProcessRunning $State){throw 'The runtime is already running.'}
 foreach($file in @([string]$Spec.LogFile,[string]$Spec.ErrorLogFile)){New-Item -ItemType Directory -Force -Path (Split-Path -Parent $file)|Out-Null}
 $arguments=$Spec.Arguments
 if($arguments -is [array]){$arguments=(($arguments|ForEach-Object{ConvertTo-Rdna2Argument ([string]$_)}) -join ' ')}else{$arguments=[string]$arguments}
 try{
  $process=Start-Process -FilePath ([string]$Spec.FilePath) -ArgumentList $arguments -WorkingDirectory ([string]$Spec.WorkingDirectory) -WindowStyle Hidden -PassThru -RedirectStandardOutput ([string]$Spec.LogFile) -RedirectStandardError ([string]$Spec.ErrorLogFile)
 }catch{
  # The transient launch config can carry an API key; never leave it behind.
  $configPath=[string](Get-Rdna2CacheValue $Spec 'ConfigPath' '')
  if($configPath -and (Test-Path -LiteralPath $configPath)){Remove-Item -LiteralPath $configPath -Force -ErrorAction SilentlyContinue}
  throw
 }
 $State.Process=$process;$State.Running=$true;$State.ReadyUri='';$State.LogText='';$State.LogOffset=[long]0;$State.ErrorOffset=[long]0
 $State.LogFile=[string]$Spec.LogFile;$State.ErrorLogFile=[string]$Spec.ErrorLogFile
 $State.RunnerPath=[string](Get-Rdna2CacheValue $Spec 'RunnerPath' '')
 $State.LaunchConfigPath=[string](Get-Rdna2CacheValue $Spec 'ConfigPath' '')
 return $process
}
function Test-Rdna2GuiProcessRunning($State) {
 $process=$State.Process
 if($null -eq $process){return $false}
 try{return !$process.HasExited}catch{return $false}
}
function Update-Rdna2GuiProcessState($State) {
 $process=$State.Process
 if($null -eq $process){$State.Running=$false;return $false}
 if($process.HasExited){$State.Process=$null;$State.Running=$false;return $false}
 $State.Running=$true
 return $true
}
function Stop-Rdna2GuiProcess($State,[int]$TimeoutMs=10000) {
 $process=$State.Process
 if($null -eq $process){
  # Not owned by this window: a detached runner from a closed GUI window
  # may still own the runtime (gui-runner.pid) - stopping stays explicit.
  $process=Get-Rdna2GuiDetachedRunnerProcess $State
  if($null -eq $process){$State.Running=$false;return $false}
 }
 try{
  if(!$process.HasExited){
   & taskkill.exe /PID $process.Id /T /F 2>$null | Out-Null
   [void]$process.WaitForExit($TimeoutMs)
   if(!$process.HasExited){$process.Kill();[void]$process.WaitForExit(5000)}
  }
 }finally{
  try{$pidFile=Get-Rdna2GuiRunnerPidFile $State;if(Test-Path -LiteralPath $pidFile){Remove-Item -LiteralPath $pidFile -Force -ErrorAction SilentlyContinue}}catch{}
  try{$process.Dispose()}catch{}
  $State.Process=$null;$State.Running=$false;$State.ReadyUri=''
 }
 return $true
}

# --- log streaming ----------------------------------------------------------

function Get-Rdna2GuiFileDelta([string]$File,[ref]$Offset) {
 if([string]::IsNullOrWhiteSpace($File) -or !(Test-Path -LiteralPath $File -PathType Leaf)){return ''}
 $stream=[IO.File]::Open($File,[IO.FileMode]::Open,[IO.FileAccess]::Read,[IO.FileShare]::ReadWrite)
 try{
  $position=[long]$Offset.Value
  if($position -gt $stream.Length){$position=0}
  $stream.Position=$position
  $length=[int]($stream.Length-$position)
  if($length -le 0){$Offset.Value=$position;return ''}
  $buffer=New-Object byte[] $length
  $read=$stream.Read($buffer,0,$length)
  $Offset.Value=$position+$read
  return [Text.Encoding]::UTF8.GetString($buffer,0,$read)
 }finally{$stream.Dispose()}
}
function Add-Rdna2GuiLogText($State,[string]$Text) {
 if([string]::IsNullOrEmpty($Text)){return ''}
 $State.LogText=[string]$State.LogText+$Text
 if($State.LogText.Length -gt 262144){$State.LogText=$State.LogText.Substring($State.LogText.Length-196608)}
 return $Text
}
function Read-Rdna2GuiLogDelta($State) {
 $offset=[long]$State.LogOffset
 $output=Get-Rdna2GuiFileDelta ([string]$State.LogFile) ([ref]$offset)
 $State.LogOffset=$offset
 $errorOffset=[long]$State.ErrorOffset
 $errors=Get-Rdna2GuiFileDelta ([string]$State.ErrorLogFile) ([ref]$errorOffset)
 $State.ErrorOffset=$errorOffset
 $text=$output
 if(![string]::IsNullOrEmpty($errors)){if(![string]::IsNullOrEmpty($text) -and !$text.EndsWith("`n")){$text+="`n"};$text+=$errors}
 Add-Rdna2GuiLogText $State $text | Out-Null
 return $text
}
function Append-Rdna2GuiLogBox($LogBox,[string]$Text) {
 if($null -eq $LogBox -or [string]::IsNullOrEmpty($Text)){return}
 $LogBox.AppendText($Text)
 if($LogBox.TextLength -gt 262144){$saved=$LogBox.TextLength;$LogBox.Text=$LogBox.Text.Substring($saved-196608)}
 $LogBox.SelectionStart=$LogBox.TextLength
 $LogBox.ScrollToCaret()
}

# --- UI state transitions ---------------------------------------------------

function Update-Rdna2GuiControls($State,$Controls) {
 if($null -eq $Controls){return}
 $Controls.StartButton.Enabled=(-not [bool]$State.Running)
 $Controls.StopButton.Enabled=[bool]$State.Running
 $Controls.OpenUiButton.Enabled=(-not [string]::IsNullOrWhiteSpace([string]$State.ReadyUri))
}
function Invoke-Rdna2GuiStart($State,$Controls) {
 try{
  if($null -ne $Controls){$State.BindAddress=$Controls.BindAddressBox.Text;$State.ApiKey=$Controls.ApiKeyBox.Text;$State.NoKeyTrusted=$(if($Controls.ContainsKey('NoKeyCheckBox')){[bool]$Controls.NoKeyCheckBox.Checked}else{$false});$State.HudEnabled=$(if($Controls.ContainsKey('HudCheckBox')){[bool]$Controls.HudCheckBox.Checked}else{$true})}
  $preset=Get-Rdna2GuiSelectedPreset $State
  $paths=Resolve-Rdna2GuiModelPaths $State $preset
  $State.Settings.lastPreset=[string]$preset.model_id
  Write-Rdna2Settings $State.ConfigFile $State.Settings
  $config=New-Rdna2GuiLaunchConfig $State $preset $paths
  $spec=New-Rdna2GuiLaunchSpec $State $config
  Start-Rdna2GuiProcess $State $spec | Out-Null
  $State.LoadingPresetId=[string]$preset.model_id
  if($null -ne $Controls -and $null -ne $Controls.LogBox){$Controls.LogBox.Clear()}
  Set-Rdna2GuiStatus $State ('Running {0} ...' -f $preset.model_id) | Out-Null
 }catch{Set-Rdna2GuiStatus $State $_.Exception.Message | Out-Null}
 Update-Rdna2GuiControls $State $Controls
 if($null -ne $Controls){$Controls.StatusLabel.Text=[string]$State.Status}
 return $State.Status
}
function Invoke-Rdna2GuiStop($State,$Controls) {
 $stopped=Stop-Rdna2GuiProcess $State
 if($stopped){$State.LoadingPresetId=''}
 Set-Rdna2GuiStatus $State $(if($stopped){'Stopped.'}else{'No running runtime found.'}) | Out-Null
 Update-Rdna2GuiControls $State $Controls
 if($null -ne $Controls){$Controls.StatusLabel.Text=[string]$State.Status}
 return $State.Status
}
function Invoke-Rdna2GuiDetach($State) {
 # Closing the window detaches: the hidden runner (and the server it owns)
 # keeps running. Stopping stays explicit - reopen this GUI (it re-adopts
 # the runner via gui-runner.pid) and press Stop.
 $wasRunning=([bool]$State.Running) -or (Test-Rdna2GuiProcessRunning $State)
 if($wasRunning){
  $pidText=$(if($null -ne $State.Process){[string]$State.Process.Id}else{''})
  $note='Window closed - the runtime keeps running'+$(if($pidText){' (pid '+$pidText+')'}else{''})+'. Reopen this GUI and press Stop to stop it.'
  Set-Rdna2GuiStatus $State $note | Out-Null
  Add-Rdna2GuiLogText $State ('[gui] '+$note+"`n") | Out-Null
 }
 return $wasRunning
}
function Get-Rdna2GuiInstanceIdentity([string]$Root) {
 $sha=[Security.Cryptography.SHA256]::Create()
 try{return (([BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes(([IO.Path]::GetFullPath($Root)).ToLowerInvariant())))).Replace('-','').Substring(0,24))}finally{$sha.Dispose()}
}
function Update-Rdna2GuiTrayText($State,$TrayIcon) {
 if($null -eq $TrayIcon){return}
 $alias=''
 try{if($State.SelectedIndex -ge 0 -and $null -ne $State.Presets[$State.SelectedIndex]){$alias=[string]$State.Presets[$State.SelectedIndex].model_id}}catch{}
 $text=if($State.ReadyUri){if($alias){"Ready - $alias"}else{'Ready'}}elseif($State.Running){if($alias){"Loading $alias"}else{'Loading...'}}else{'Not running'}
 if($text.Length -gt 63){$text=$text.Substring(0,60)+'...'}
 if($TrayIcon.Text -cne $text){$TrayIcon.Text=$text}
 $trayContext=$script:Rdna2GuiTrayContext
 if($null -ne $trayContext){
  if($null -ne $trayContext.OpenUiItem){$trayContext.OpenUiItem.Enabled=(-not [string]::IsNullOrWhiteSpace([string]$State.ReadyUri))}
  if($null -ne $trayContext.StartItem){$trayContext.StartItem.Enabled=(-not [bool]$State.Running)}
 }
}
function Invoke-Rdna2GuiShowWindow($Form) {
 if($null -eq $Form){return}
 $Form.Show()
 $Form.Activate()
}
function Invoke-Rdna2GuiQuit($State,$Form,$TrayIcon) {
 # Tray Quit is the only path that stops the runtime and exits the GUI.
 $script:Rdna2GuiQuitRequested=$true
 try{[void](Stop-Rdna2GuiProcess $State)}catch{}
 $State.LoadingPresetId=''
 try{if($null -ne $TrayIcon){$TrayIcon.Visible=$false;$TrayIcon.Dispose()}}catch{}
 if($null -ne $Form){$Form.Close()}
}
# Lane G - persistent tray lifecycle log (user-data/logs/gui-tray.log):
# creation/hide receipts survive the in-memory log ring for diagnosis.
function Write-Rdna2GuiTrayLog($State,[string]$Event) {
 try{
  $dir=Join-Path ([string]$State.DataDirectory) 'logs'
  [void](New-Item -ItemType Directory -Force -Path $dir)
  $line="{0:o} {1} text={2}`n" -f [DateTime]::UtcNow,$Event,([string]$State.Status)
  [IO.File]::AppendAllText((Join-Path $dir 'gui-tray.log'),$line,(New-Object Text.UTF8Encoding($false)))
 }catch{}
}
function Invoke-Rdna2GuiFormClosing($State,$Form,$TrayIcon,$EventArgs) {
 # Tray-resident close: cancel the close, hide the window, keep the runtime
 # alive. Quit (Invoke-Rdna2GuiQuit) sets the flag that lets the close pass.
 if($script:Rdna2GuiQuitRequested){return}
 if($null -ne $EventArgs){$EventArgs.Cancel=$true}
 [void](Invoke-Rdna2GuiDetach $State)
 if($null -ne $Form){$Form.Hide()}
 Write-Rdna2GuiTrayLog $State 'GuiTrayHidden'
 if($null -ne $TrayIcon -and !$script:Rdna2GuiTrayTipShown){
  $script:Rdna2GuiTrayTipShown=$true
  try{$TrayIcon.ShowBalloonTip(3000,'RDNA2 is in the tray','RDNA2 is running in the tray - double-click to reopen.',[System.Windows.Forms.ToolTipIcon]::Info)}catch{}
 }
}
function New-Rdna2GuiTray($State,$Form,$Controls) {
 $iconPath=Join-Path $PSScriptRoot 'RDNA2.ico'
 $tray=New-Object System.Windows.Forms.NotifyIcon
 if(Test-Path -LiteralPath $iconPath -PathType Leaf){try{$tray.Icon=New-Object System.Drawing.Icon($iconPath)}catch{$tray.Icon=[System.Drawing.SystemIcons]::Application}}else{$tray.Icon=[System.Drawing.SystemIcons]::Application}
 $tray.Text='Not running'
 $menu=New-Object System.Windows.Forms.ContextMenuStrip
 $miOpen=$menu.Items.Add('Open RDNA2')
 $miOpen.Add_Click({Invoke-Rdna2GuiShowWindow $script:Rdna2GuiTrayContext.Form})
 $miOpenUi=$menu.Items.Add('Open UI');$miOpenUi.Enabled=$false
 $miOpenUi.Add_Click({$ctx=$script:Rdna2GuiTrayContext;try{Invoke-Rdna2GuiOpenUi $ctx.State|Out-Null}catch{Set-Rdna2GuiStatus $ctx.State $_.Exception.Message|Out-Null;if($null -ne $ctx.Controls){$ctx.Controls.StatusLabel.Text=[string]$ctx.State.Status}}})
 $miStart=$menu.Items.Add('Start')
 $miStart.Add_Click({$ctx=$script:Rdna2GuiTrayContext;Invoke-Rdna2GuiStart $ctx.State $ctx.Controls|Out-Null})
 $miStop=$menu.Items.Add('Stop')
 $miStop.Add_Click({$ctx=$script:Rdna2GuiTrayContext;Invoke-Rdna2GuiStop $ctx.State $ctx.Controls|Out-Null})
 $null=$menu.Items.Add('-')
 $miQuit=$menu.Items.Add('Quit')
 $miQuit.Add_Click({$ctx=$script:Rdna2GuiTrayContext;Invoke-Rdna2GuiQuit $ctx.State $ctx.Form $ctx.Tray})
 $tray.ContextMenuStrip=$menu
 $tray.Add_DoubleClick({Invoke-Rdna2GuiShowWindow $script:Rdna2GuiTrayContext.Form})
 $tray.Visible=$true
 Write-Rdna2GuiTrayLog $State 'GuiTrayVisible'
 $script:Rdna2GuiTrayContext=@{State=$State;Form=$Form;Controls=$Controls;Tray=$tray;OpenUiItem=$miOpenUi;StartItem=$miStart}
 Update-Rdna2GuiTrayText $State $tray
 Add-Rdna2GuiLogText $State ("[gui] state=GuiTrayVisible text={0}`n" -f $tray.Text) | Out-Null
 Write-Host ("[gui] state=GuiTrayVisible text={0}" -f $tray.Text)
 return $tray
}
function Invoke-Rdna2GuiOpenUi($State) {
 if([string]::IsNullOrWhiteSpace([string]$State.ReadyUri)){throw 'The server is not ready yet.'}
 Start-Process ([string]$State.ReadyUri)
 return [string]$State.ReadyUri
}
function Invoke-Rdna2GuiTick($State,$Controls) {
 $wasRunning=[bool]$State.Running
 $running=Update-Rdna2GuiProcessState $State
 $delta=Read-Rdna2GuiLogDelta $State
 if($null -ne $Controls){Append-Rdna2GuiLogBox $Controls.LogBox $delta}
 $url=Find-Rdna2GuiReadyUrl ([string]$State.LogText)
 if($url -and $url -cne [string]$State.ReadyUri){$State.ReadyUri=$url;Set-Rdna2GuiStatus $State ('Ready: '+$url) | Out-Null}
 elseif([string]$State.LogText -match 'This package is already running'){Set-Rdna2GuiStatus $State 'Already running: a detached runtime from a previous GUI window owns this package. Press Stop to stop it, or use it as-is.' | Out-Null}
 elseif($wasRunning -and !$running){$State.LoadingPresetId='';Set-Rdna2GuiStatus $State 'The runtime process exited. See the log.' | Out-Null}
 Update-Rdna2GuiControls $State $Controls
 if($null -ne $Controls){$Controls.StatusLabel.Text=[string]$State.Status}
 return $delta
}

# --- form construction (thin) -----------------------------------------------

function Get-Rdna2GuiControl($Form,[string]$Name) {
 $found=$Form.Controls.Find($Name,$true)
 if($found.Count -ne 1){throw "GUI control '$Name' is missing or duplicated."}
 return $found[0]
}
function New-Rdna2GuiForm($State) {
 Add-Type -AssemblyName System.Windows.Forms
 Add-Type -AssemblyName System.Drawing
 $form=New-Object Windows.Forms.Form
 $form.Name='Rdna2GuiForm'
 $form.Text='RDNA2 16 GB Runtime'
 $form.ClientSize=New-Object Drawing.Size(960,640)
 $form.MinimumSize=New-Object Drawing.Size(820,560)
 $form.StartPosition=[Windows.Forms.FormStartPosition]::CenterScreen
 $form.Font=New-Object Drawing.Font('Segoe UI',9)
 $iconPath=Join-Path $PSScriptRoot 'RDNA2.ico'
 if(Test-Path -LiteralPath $iconPath -PathType Leaf){try{$form.Icon=New-Object Drawing.Icon($iconPath)}catch{}}
 $layout=New-Object Windows.Forms.TableLayoutPanel
 $layout.Dock=[Windows.Forms.DockStyle]::Fill
 $layout.ColumnCount=2;$layout.RowCount=2
 [void]$layout.ColumnStyles.Add((New-Object Windows.Forms.ColumnStyle([Windows.Forms.SizeType]::Percent,58)))
 [void]$layout.ColumnStyles.Add((New-Object Windows.Forms.ColumnStyle([Windows.Forms.SizeType]::Percent,42)))
 [void]$layout.RowStyles.Add((New-Object Windows.Forms.RowStyle([Windows.Forms.SizeType]::Percent,64)))
 [void]$layout.RowStyles.Add((New-Object Windows.Forms.RowStyle([Windows.Forms.SizeType]::Percent,36)))
 $layout.Padding=New-Object Windows.Forms.Padding(8,8,8,0)

 $list=New-Object Windows.Forms.ListView
 $list.Name='ModelList';$list.Dock=[Windows.Forms.DockStyle]::Fill;$list.View=[Windows.Forms.View]::Details
 $list.FullRowSelect=$true;$list.MultiSelect=$false;$list.HideSelection=$false;$list.ShowItemToolTips=$true
 [void]$list.Columns.Add('Model',420)
 [void]$list.Columns.Add('Family',120)
 [void]$list.Columns.Add('Source',80)
 $listCell=New-Object Windows.Forms.TableLayoutPanel
 $listCell.Name='ModelListCell';$listCell.Dock=[Windows.Forms.DockStyle]::Fill;$listCell.ColumnCount=1;$listCell.RowCount=2
 [void]$listCell.RowStyles.Add((New-Object Windows.Forms.RowStyle([Windows.Forms.SizeType]::Percent,100)))
 [void]$listCell.RowStyles.Add((New-Object Windows.Forms.RowStyle([Windows.Forms.SizeType]::Absolute,36)))
 $listCell.Padding=New-Object Windows.Forms.Padding(0,0,0,4)
 [void]$listCell.Controls.Add($list,0,0)
 $presetButtons=New-Object Windows.Forms.FlowLayoutPanel
 $presetButtons.Name='PresetButtons';$presetButtons.Dock=[Windows.Forms.DockStyle]::Fill;$presetButtons.FlowDirection='LeftToRight';$presetButtons.WrapContents=$false
 $newPresetButton=New-Object Windows.Forms.Button;$newPresetButton.Name='NewPresetButton';$newPresetButton.Text='New preset…';$newPresetButton.Width=92;$newPresetButton.Height=26
 $editPresetButton=New-Object Windows.Forms.Button;$editPresetButton.Name='EditPresetButton';$editPresetButton.Text='Edit preset…';$editPresetButton.Width=92;$editPresetButton.Height=26
 $deletePresetButton=New-Object Windows.Forms.Button;$deletePresetButton.Name='DeletePresetButton';$deletePresetButton.Text='Delete preset';$deletePresetButton.Width=98;$deletePresetButton.Height=26
 [void]$presetButtons.Controls.Add($newPresetButton);[void]$presetButtons.Controls.Add($editPresetButton);[void]$presetButtons.Controls.Add($deletePresetButton)
 [void]$listCell.Controls.Add($presetButtons,0,1)
 Reset-Rdna2GuiModelList $list $State
 [void]$layout.Controls.Add($listCell,0,0)

 $options=New-Object Windows.Forms.GroupBox
 $options.Name='OptionsGroup';$options.Text='Launch options';$options.Dock=[Windows.Forms.DockStyle]::Fill
 $grid=New-Object Windows.Forms.TableLayoutPanel
 $grid.Dock=[Windows.Forms.DockStyle]::Fill;$grid.ColumnCount=2;$grid.RowCount=8
 $grid.Padding=New-Object Windows.Forms.Padding(8)
 [void]$grid.ColumnStyles.Add((New-Object Windows.Forms.ColumnStyle([Windows.Forms.SizeType]::Absolute,110)))
 [void]$grid.ColumnStyles.Add((New-Object Windows.Forms.ColumnStyle([Windows.Forms.SizeType]::Percent,100)))
 foreach($rowHeight in @(26,26,26,30,30,28,44)){[void]$grid.RowStyles.Add((New-Object Windows.Forms.RowStyle([Windows.Forms.SizeType]::Absolute,$rowHeight)))}
 [void]$grid.RowStyles.Add((New-Object Windows.Forms.RowStyle([Windows.Forms.SizeType]::AutoSize)))
 $phoneCheck=New-Object Windows.Forms.CheckBox
 $phoneCheck.Name='PhoneCheckBox';$phoneCheck.Text='Use from my phone (or another device on my network)';$phoneCheck.AutoSize=$true;$phoneCheck.Anchor='Left'
 $noKeyCheck=New-Object Windows.Forms.CheckBox
 $noKeyCheck.Name='NoKeyCheckBox';$noKeyCheck.Text='No key - I trust this network';$noKeyCheck.AutoSize=$true;$noKeyCheck.Anchor='Left';$noKeyCheck.Visible=$false
 $hudCheck=New-Object Windows.Forms.CheckBox
 $hudCheck.Name='HudCheckBox';$hudCheck.Text='Show Argus HUD bubble (tray icon always shown)';$hudCheck.AutoSize=$true;$hudCheck.Anchor='Left';$hudCheck.Checked=$true
 $bindLabel=New-Object Windows.Forms.Label;$bindLabel.Name='BindAddressLabel';$bindLabel.Text='Bind address';$bindLabel.AutoSize=$true;$bindLabel.Anchor='Left';$bindLabel.Visible=$false
 $bindBox=New-Object Windows.Forms.TextBox;$bindBox.Name='BindAddressBox';$bindBox.Text=[string]$State.BindAddress;$bindBox.Width=150;$bindBox.Anchor='Left';$bindBox.Visible=$false
 $keyLabel=New-Object Windows.Forms.Label;$keyLabel.Name='ApiKeyLabel';$keyLabel.Text='Key for your phone';$keyLabel.AutoSize=$true;$keyLabel.Anchor='Left';$keyLabel.Visible=$false
 $keyBox=New-Object Windows.Forms.TextBox;$keyBox.Name='ApiKeyBox';$keyBox.UseSystemPasswordChar=$false;$keyBox.Width=220;$keyBox.Anchor='Left';$keyBox.Visible=$false
 $portLabel=New-Object Windows.Forms.Label;$portLabel.Name='PortLabel';$portLabel.Text=('Port: {0} (first free port is used at launch)' -f [int]$State.Settings.Port);$portLabel.AutoSize=$true
 $buttonPanel=New-Object Windows.Forms.FlowLayoutPanel
 $buttonPanel.Dock=[Windows.Forms.DockStyle]::Fill;$buttonPanel.FlowDirection='LeftToRight';$buttonPanel.WrapContents=$false;$buttonPanel.Padding=New-Object Windows.Forms.Padding(0,6,0,0)
 $startButton=New-Object Windows.Forms.Button;$startButton.Name='StartButton';$startButton.Text='Start';$startButton.Width=88;$startButton.Height=28
 $stopButton=New-Object Windows.Forms.Button;$stopButton.Name='StopButton';$stopButton.Text='Stop';$stopButton.Width=88;$stopButton.Height=28;$stopButton.Enabled=$false
 $openButton=New-Object Windows.Forms.Button;$openButton.Name='OpenUiButton';$openButton.Text='Open UI';$openButton.Width=88;$openButton.Height=28;$openButton.Enabled=$false
 [void]$buttonPanel.Controls.Add($startButton);[void]$buttonPanel.Controls.Add($stopButton);[void]$buttonPanel.Controls.Add($openButton)
 $hintLabel=New-Object Windows.Forms.Label
 $hintLabel.Name='HintLabel'
 $hintLabel.Text='This PC only. Tick the box above to use it from your phone or another device.'
 $hintLabel.AutoSize=$true;$hintLabel.Anchor='Left'
 [void]$grid.Controls.Add($phoneCheck,0,0);$grid.SetColumnSpan($phoneCheck,2)
 [void]$grid.Controls.Add($noKeyCheck,0,1);$grid.SetColumnSpan($noKeyCheck,2)
 [void]$grid.Controls.Add($hudCheck,0,2);$grid.SetColumnSpan($hudCheck,2)
 [void]$grid.Controls.Add($bindLabel,0,3);[void]$grid.Controls.Add($bindBox,1,3)
 [void]$grid.Controls.Add($keyLabel,0,4);[void]$grid.Controls.Add($keyBox,1,4)
 [void]$grid.Controls.Add($portLabel,0,5);$grid.SetColumnSpan($portLabel,2)
 [void]$grid.Controls.Add($buttonPanel,0,6);$grid.SetColumnSpan($buttonPanel,2)
 [void]$grid.Controls.Add($hintLabel,0,7);$grid.SetColumnSpan($hintLabel,2)
 [void]$options.Controls.Add($grid)
 [void]$layout.Controls.Add($options,1,0)

 $bottom=New-Object Windows.Forms.Panel
 $bottom.Dock=[Windows.Forms.DockStyle]::Fill
 $logBox=New-Object Windows.Forms.TextBox
 $logBox.Name='LogBox';$logBox.Multiline=$true;$logBox.ReadOnly=$true;$logBox.ScrollBars='Vertical';$logBox.Dock=[Windows.Forms.DockStyle]::Fill
 $logBox.BackColor=[Drawing.Color]::FromArgb(255,18,24,32);$logBox.ForeColor=[Drawing.Color]::FromArgb(255,214,222,230)
 $logBox.Font=New-Object Drawing.Font('Consolas',9)
 $statusLabel=New-Object Windows.Forms.Label
 $statusLabel.Name='StatusLabel';$statusLabel.Text=[string]$State.Status;$statusLabel.Dock=[Windows.Forms.DockStyle]::Top;$statusLabel.Height=24
 [void]$bottom.Controls.Add($logBox)
 [void]$bottom.Controls.Add($statusLabel)
 [void]$layout.Controls.Add($bottom,0,1)
 $layout.SetColumnSpan($bottom,2)
 [void]$form.Controls.Add($layout)
 return $form
}

# --- self test and entry points ---------------------------------------------

function Invoke-Rdna2GuiSelfTest([string]$Root,[string]$ConfigFile,[string]$DataDirectory) {
 $state=New-Rdna2GuiState -Root $Root -ConfigFile $ConfigFile -DataDirectory $DataDirectory
 $form=New-Rdna2GuiForm $state
 try{
  $names=@('ModelList','PhoneCheckBox','NoKeyCheckBox','HudCheckBox','BindAddressBox','ApiKeyBox','HintLabel','PortLabel','StartButton','StopButton','OpenUiButton','StatusLabel','LogBox','NewPresetButton','EditPresetButton','DeletePresetButton')
  foreach($name in $names){Get-Rdna2GuiControl $form $name | Out-Null}
  $list=Get-Rdna2GuiControl $form 'ModelList'
  if($list.Items.Count -ne $state.Rows.Count){throw 'The model list does not match the preset rows.'}
  if($list.Columns.Count -lt 2){throw 'The model list is missing the family column.'}
  if($null -eq $list.SmallImageList -or $list.SmallImageList.Images.Count -lt 1){throw 'The model list has no family badges.'}
  $start=Get-Rdna2GuiControl $form 'StartButton';$stop=Get-Rdna2GuiControl $form 'StopButton';$open=Get-Rdna2GuiControl $form 'OpenUiButton'
  if(!$start.Enabled -or $stop.Enabled -or $open.Enabled){throw 'Initial button state is wrong.'}
  if(!('LoadingPresetId' -in @($state.Keys))){throw 'GUI state must track the loading preset for single-click auto-load.'}
  $hudDefault=Get-Rdna2GuiControl $form 'HudCheckBox'
  if(!$hudDefault.Checked){throw 'Argus HUD must be enabled by default.'}
  if($hudDefault.Text -notmatch 'bubble'){throw 'HUD checkbox label must describe the bubble (the tray icon is always shown).'}
  # Preselect: settings.lastPreset wins, anything else falls back to row 0.
  $preselectProbe=[pscustomobject]@{Rows=$state.Rows;Settings=@{lastPreset=''}}
  if((Get-Rdna2GuiPreselectIndex $preselectProbe) -ne 0){throw 'Preselect fallback must be row 0.'}
  if($state.Rows.Count -gt 2){
   $preselectProbe.Settings.lastPreset=[string]$state.Rows[2].ModelId
   if((Get-Rdna2GuiPreselectIndex $preselectProbe) -ne 2){throw 'Preselect must honour settings.lastPreset.'}
   $preselectProbe.Settings.lastPreset='no-such-model.gguf'
   if((Get-Rdna2GuiPreselectIndex $preselectProbe) -ne 0){throw 'Preselect with an unknown lastPreset must fall back to row 0.'}
  }
  [void]$list.Handle
  $selectedItems=@($list.SelectedItems)
  if($selectedItems.Count -ne 1){throw 'The model list must open with a preselected row.'}
  if([int]$selectedItems[0].Tag -ne [int](Get-Rdna2GuiPreselectIndex $state)){throw 'The preselected list row does not match settings.lastPreset.'}
  # Detach is a no-op when nothing runs (closing never stops a runtime).
  $idleState=@{Running=$false;Process=$null;Status='';LogText=''}
  if(Invoke-Rdna2GuiDetach $idleState){throw 'Detach must report false when nothing is running.'}
  if($idleState.Status){throw 'Detach on an idle state must not change the status.'}
  # Preset editor form builds with its field controls (construction smoke).
  $editorDraft=New-Rdna2GuiPresetDraft $null $null
  $editorForm=New-Rdna2GuiPresetEditorForm $state $editorDraft
  try{
   foreach($fieldName in @('Field_model','Field_temperature','Field_cache-type-k','Field_spec-type','Field_ctx-checkpoints','EditorError','EditorSaveButton','EditorCancelButton')){Get-Rdna2GuiControl $editorForm $fieldName|Out-Null}
   $cacheCombo=Get-Rdna2GuiControl $editorForm 'Field_cache-type-k'
   if($cacheCombo.Items.Count -lt 20){throw 'The KV cache type combo is missing server values.'}
  }finally{$editorForm.Dispose()}
  # Shared-store round-trip through the GUI save/remove functions.
  $storePreset=New-Rdna2CustomPreset 'D:\virtual\selftest-preset.gguf' @{architecture='qwen2';context_length=[long]4096;vision=$false;name='Selftest';has_chat_template=$true}
  $storePreset.model_id='selftest-preset.gguf'
  $storePaths=@{model='D:\virtual\selftest-preset.gguf';projector='';template='';ple='';draft=''}
  [void](Save-Rdna2GuiCustomPreset $state $storePreset $storePaths)
  if(@($state.Presets|Where-Object{$_.model_id -ceq 'selftest-preset.gguf'}).Count -ne 1){throw 'A saved custom preset does not appear in the GUI list.'}
  [void](Remove-Rdna2GuiCustomPreset $state 'selftest-preset.gguf')
  if(@($state.Presets|Where-Object{$_.model_id -ceq 'selftest-preset.gguf'}).Count -ne 0){throw 'A deleted custom preset still appears in the GUI list.'}
  # Tray smoke (offscreen): create/dispose the NotifyIcon and assert menu.
  $traySmoke=New-Rdna2GuiTray $state $form @{}
  try{
   if($traySmoke.ContextMenuStrip.Items.Count -lt 5){throw 'The GUI tray menu is incomplete.'}
   $trayItemTexts=@($traySmoke.ContextMenuStrip.Items|ForEach-Object{[string]$_.Text})
   foreach($expectedItem in @('Open RDNA2','Open UI','Start','Stop','Quit')){if($trayItemTexts -notcontains $expectedItem){throw "Tray menu is missing '$expectedItem'."}}
   if($state.LogText -notmatch 'state=GuiTrayVisible'){throw 'Tray creation did not emit the GuiTrayVisible log line.'}
   $trayLogPath=Join-Path ([string]$state.DataDirectory) 'logs\gui-tray.log'
   if(!(Test-Path -LiteralPath $trayLogPath) -or (Get-Content -LiteralPath $trayLogPath -Raw) -notmatch 'GuiTrayVisible'){throw 'Tray creation did not append the persistent gui-tray.log line.'}
  }finally{$traySmoke.Visible=$false;$traySmoke.Dispose()}
  # Single-instance smoke: named mutex is held + show event signals.
  $smokeIdentity=Get-Rdna2GuiInstanceIdentity 'D:\virtual\gui-selftest-root'
  $smokeMutex=New-Object Threading.Mutex($false,('Local\RDNA2Gui-'+$smokeIdentity))
  $smokeHeld=$false
  try{
   $smokeHeld=$smokeMutex.WaitOne(0)
   if(!$smokeHeld){throw 'SelfTest GUI mutex acquire failed.'}
   $existingHandle=$null
   if(![Threading.Mutex]::TryOpenExisting(('Local\RDNA2Gui-'+$smokeIdentity),[ref]$existingHandle)){throw 'Second GUI instance would not detect the running mutex.'}
   $existingHandle.Dispose()
   $smokeEvent=New-Object Threading.EventWaitHandle($false,[Threading.EventResetMode]::AutoReset,('Local\RDNA2GuiShow-'+$smokeIdentity))
   try{[void]$smokeEvent.Set();if(!$smokeEvent.WaitOne(1000)){throw 'GUI show event did not signal.'}}finally{$smokeEvent.Dispose()}
  }finally{if($smokeHeld){try{$smokeMutex.ReleaseMutex()}catch{}}$smokeMutex.Dispose()}
  # Override editor smoke: note + restore button only for shadowing presets.
  $overrideDraft=New-Rdna2GuiPresetDraft $null $null
  $overrideForm=New-Rdna2GuiPresetEditorForm $state $overrideDraft 'selftest-preset.gguf'
  try{
   Get-Rdna2GuiControl $overrideForm 'EditorOverrideNote'|Out-Null
   Get-Rdna2GuiControl $overrideForm 'EditorRestoreButton'|Out-Null
  }finally{$overrideForm.Dispose()}
  # Mojibake gate: no control text on either form carries ae/euro markers.
  $controlTexts=New-Object Collections.Generic.List[string]
  $controlStack=New-Object Collections.Generic.Stack[object]
  $controlStack.Push($form)
  if($null -ne $editorForm){$controlStack.Push($editorForm)}
  while($controlStack.Count -gt 0){
   $currentControl=$controlStack.Pop()
   if($currentControl -is [Windows.Forms.Control]){
    $controlTexts.Add([string]$currentControl.Text)
    foreach($childControl in $currentControl.Controls){$controlStack.Push($childControl)}
   }
  }
  $mojibakePattern=[string]::Concat([char]0x00E6,'|',[char]0x20AC)
  if(@($controlTexts|Where-Object{$_ -match $mojibakePattern}).Count -gt 0){throw 'GUI control text contains mojibake markers.'}
  if($form.Visible){throw 'The self-test form must not be visible.'}
  $hostPath=Get-Rdna2GuiHostPath
  return [pscustomobject]@{pass=$true;script='RDNA2.Gui.ps1';host=[IO.Path]::GetFileName($hostPath);ps_version=$PSVersionTable.PSVersion.ToString();apartment=[string][Threading.Thread]::CurrentThread.GetApartmentState();controls=$names;model_rows=$state.Rows.Count;families=@($state.Rows|ForEach-Object{$_.Family}|Select-Object -Unique);bind_default=$state.BindAddress;hud_default=$hudDefault.Checked;preselect_index=(Get-Rdna2GuiPreselectIndex $state);config_file=$state.ConfigFile}
 }finally{$form.Dispose()}
}
function Invoke-Rdna2GuiMain([string]$Root,[string]$ConfigFile,[string]$DataDirectory) {
 Add-Type -AssemblyName System.Windows.Forms
 $apartment=[Threading.Thread]::CurrentThread.GetApartmentState()
 if($apartment -ne [Threading.ApartmentState]::STA){
  # WinForms dialogs need STA; relaunch hidden in an STA host instead. The
  # marker prevents an endless relaunch if the host cannot provide STA.
  if($env:RDNA2_GUI_STA_RELAUNCH -eq '1'){throw 'The RDNA2 GUI requires an STA host. Run powershell.exe -STA -File RDNA2.Gui.ps1.'}
  $hostPath=Get-Rdna2GuiHostPath
  $arguments=@('-NoLogo','-NoProfile','-STA','-ExecutionPolicy','Bypass','-File',(ConvertTo-Rdna2Argument $PSCommandPath))
  if($ConfigFile){$arguments+=@('-ConfigFile',(ConvertTo-Rdna2Argument $ConfigFile))}
  if($DataDirectory){$arguments+=@('-DataDirectory',(ConvertTo-Rdna2Argument $DataDirectory))}
  $env:RDNA2_GUI_STA_RELAUNCH='1'
  try{Start-Process -FilePath $hostPath -ArgumentList (($arguments|ForEach-Object{[string]$_}) -join ' ') -WindowStyle Hidden}finally{Remove-Item Env:\RDNA2_GUI_STA_RELAUNCH -ErrorAction SilentlyContinue}
  return
 }
 # Single instance: a second launch signals the running GUI to show its
 # window (named event) and exits 0; the running instance's tick polls it.
 $identity=Get-Rdna2GuiInstanceIdentity $Root
 $guiMutex=New-Object Threading.Mutex($false,('Local\RDNA2Gui-'+$identity))
 $guiMutexHeld=$false
 try{$guiMutexHeld=$guiMutex.WaitOne(0)}catch [Threading.AbandonedMutexException]{$guiMutexHeld=$true}
 if(!$guiMutexHeld){
  try{$signal=New-Object Threading.EventWaitHandle($false,[Threading.EventResetMode]::AutoReset,('Local\RDNA2GuiShow-'+$identity));[void]$signal.Set();$signal.Dispose()}catch{}
  try{$guiMutex.Dispose()}catch{}
  return
 }
 $showEvent=New-Object Threading.EventWaitHandle($false,[Threading.EventResetMode]::AutoReset,('Local\RDNA2GuiShow-'+$identity))
 $script:Rdna2GuiQuitRequested=$false
 $script:Rdna2GuiTrayTipShown=$false
 [Windows.Forms.Application]::EnableVisualStyles()
 $state=New-Rdna2GuiState -Root $Root -ConfigFile $ConfigFile -DataDirectory $DataDirectory
 $form=New-Rdna2GuiForm $state
 $controls=@{}
 foreach($name in @('ModelList','PhoneCheckBox','NoKeyCheckBox','HudCheckBox','BindAddressBox','ApiKeyBox','HintLabel','PortLabel','StartButton','StopButton','OpenUiButton','StatusLabel','LogBox','NewPresetButton','EditPresetButton','DeletePresetButton')){$controls[$name]=Get-Rdna2GuiControl $form $name}
 $script:Rdna2GuiApplyPhoneMode={Set-Rdna2GuiPhoneMode $script:Rdna2GuiContext.State $script:Rdna2GuiContext.Controls ([bool]$script:Rdna2GuiContext.Controls.PhoneCheckBox.Checked) ([bool]$script:Rdna2GuiContext.Controls.NoKeyCheckBox.Checked)|Out-Null}
 $controls.PhoneCheckBox.Add_CheckedChanged({& $script:Rdna2GuiApplyPhoneMode})
 $controls.NoKeyCheckBox.Add_CheckedChanged({& $script:Rdna2GuiApplyPhoneMode})
 $timer=New-Object Windows.Forms.Timer
 $timer.Interval=500
 $script:Rdna2GuiContext=@{State=$state;Controls=$controls;Form=$form;Timer=$timer;AutoLoadGuard=$false;ShowEvent=$showEvent;TrayIcon=$null}
 $trayIcon=New-Rdna2GuiTray $state $form $controls
 $script:Rdna2GuiContext.TrayIcon=$trayIcon
 $controls.StartButton.Add_Click({Invoke-Rdna2GuiStart $script:Rdna2GuiContext.State $script:Rdna2GuiContext.Controls|Out-Null})
 $controls.StopButton.Add_Click({Invoke-Rdna2GuiStop $script:Rdna2GuiContext.State $script:Rdna2GuiContext.Controls|Out-Null})
 $controls.OpenUiButton.Add_Click({try{Invoke-Rdna2GuiOpenUi $script:Rdna2GuiContext.State|Out-Null}catch{Set-Rdna2GuiStatus $script:Rdna2GuiContext.State $_.Exception.Message|Out-Null;$script:Rdna2GuiContext.Controls.StatusLabel.Text=[string]$script:Rdna2GuiContext.State.Status}})
 $controls.NewPresetButton.Add_Click({
  $ctx=$script:Rdna2GuiContext
  try{
   $draft=New-Rdna2GuiPresetDraft $null $null
   $editor=New-Rdna2GuiPresetEditorForm $ctx.State $draft
   Connect-Rdna2GuiPresetEditorForm $ctx.State $editor
   if($editor.ShowDialog($ctx.Form) -eq [Windows.Forms.DialogResult]::OK){
    if($null -eq $script:Rdna2GuiEditorContext.Result){throw 'No preset was produced by the editor.'}
    [void](Save-Rdna2GuiCustomPreset $ctx.State $script:Rdna2GuiEditorContext.Result.Preset $script:Rdna2GuiEditorContext.Result.Paths)
    $ctx.AutoLoadGuard=$true;try{Reset-Rdna2GuiModelList $ctx.Controls.ModelList $ctx.State}finally{$ctx.AutoLoadGuard=$false}
    Set-Rdna2GuiStatus $ctx.State ('Saved custom preset '+[string]$script:Rdna2GuiEditorContext.Result.Preset.model_id+'. Click it to load.')|Out-Null
   }
   $editor.Dispose()
  }catch{Set-Rdna2GuiStatus $ctx.State $_.Exception.Message|Out-Null}
  $ctx.Controls.StatusLabel.Text=[string]$ctx.State.Status
 })
 $controls.EditPresetButton.Add_Click({
  $ctx=$script:Rdna2GuiContext
  try{
   $preset=Get-Rdna2GuiSelectedPreset $ctx.State
   if(!(Get-Rdna2CacheValue $preset 'custom' $false)){throw 'Built-in presets are read-only. Use New preset to create a custom variant.'}
   $paths=Get-Rdna2PresetPaths $ctx.State.Settings $preset (Get-Rdna2GuiDataDirectory $ctx.State)
   $draft=New-Rdna2GuiPresetDraft $preset $paths
   $overrideId=''
   try{if([bool]$ctx.State.Rows[$ctx.State.SelectedIndex].Override){$overrideId=[string]$preset.model_id}}catch{}
   $editor=New-Rdna2GuiPresetEditorForm $ctx.State $draft $overrideId
   Connect-Rdna2GuiPresetEditorForm $ctx.State $editor $overrideId
   if($editor.ShowDialog($ctx.Form) -eq [Windows.Forms.DialogResult]::OK){
    if($script:Rdna2GuiEditorContext.Restored){
     $ctx.AutoLoadGuard=$true;try{Reset-Rdna2GuiModelList $ctx.Controls.ModelList $ctx.State}finally{$ctx.AutoLoadGuard=$false}
     Set-Rdna2GuiStatus $ctx.State ('Restored built-in preset '+[string]$preset.model_id+'.')|Out-Null
    }else{
     if($null -eq $script:Rdna2GuiEditorContext.Result){throw 'No preset was produced by the editor.'}
     $oldId=[string]$preset.model_id
     $newId=[string]$script:Rdna2GuiEditorContext.Result.Preset.model_id
     [void](Save-Rdna2GuiCustomPreset $ctx.State $script:Rdna2GuiEditorContext.Result.Preset $script:Rdna2GuiEditorContext.Result.Paths)
     if($newId -cne $oldId){try{[void](Remove-Rdna2GuiCustomPreset $ctx.State $oldId)}catch{}}
     $ctx.AutoLoadGuard=$true;try{Reset-Rdna2GuiModelList $ctx.Controls.ModelList $ctx.State}finally{$ctx.AutoLoadGuard=$false}
     Set-Rdna2GuiStatus $ctx.State ('Saved custom preset '+$newId+'. Click it to load.')|Out-Null
    }
   }
   $editor.Dispose()
  }catch{Set-Rdna2GuiStatus $ctx.State $_.Exception.Message|Out-Null}
  $ctx.Controls.StatusLabel.Text=[string]$ctx.State.Status
 })
 $controls.DeletePresetButton.Add_Click({
  $ctx=$script:Rdna2GuiContext
  try{
   $preset=Get-Rdna2GuiSelectedPreset $ctx.State
   if(!(Get-Rdna2CacheValue $preset 'custom' $false)){throw 'Built-in presets are read-only and cannot be deleted.'}
   $answer=[Windows.Forms.MessageBox]::Show($ctx.Form,('Delete custom preset '+[string]$preset.model_id+'?'),'Delete preset',[Windows.Forms.MessageBoxButtons]::YesNo,[Windows.Forms.MessageBoxIcon]::Question)
   if($answer -eq [Windows.Forms.DialogResult]::Yes){
    [void](Remove-Rdna2GuiCustomPreset $ctx.State ([string]$preset.model_id))
    $ctx.AutoLoadGuard=$true;try{Reset-Rdna2GuiModelList $ctx.Controls.ModelList $ctx.State}finally{$ctx.AutoLoadGuard=$false}
    Set-Rdna2GuiStatus $ctx.State ('Deleted custom preset '+[string]$preset.model_id+'.')|Out-Null
   }
  }catch{Set-Rdna2GuiStatus $ctx.State $_.Exception.Message|Out-Null}
  $ctx.Controls.StatusLabel.Text=[string]$ctx.State.Status
 })
 $controls.ModelList.Add_SelectedIndexChanged({
  $ctx=$script:Rdna2GuiContext
  if($ctx.Controls.ModelList.SelectedIndices.Count -gt 0){Set-Rdna2GuiSelection $ctx.State $ctx.Controls.ModelList.SelectedIndices[0]|Out-Null}
  if($ctx.AutoLoadGuard){return}
  try{
   $preset=Get-Rdna2GuiSelectedPreset $ctx.State
   if([string]$preset.model_id -ceq [string]$ctx.State.LoadingPresetId){return}
   if(Test-Rdna2GuiProcessRunning $ctx.State){Stop-Rdna2GuiProcess $ctx.State|Out-Null;$ctx.State.ReadyUri=''}
   Invoke-Rdna2GuiStart $ctx.State $ctx.Controls|Out-Null
  }catch{Set-Rdna2GuiStatus $ctx.State $_.Exception.Message|Out-Null;$ctx.Controls.StatusLabel.Text=[string]$ctx.State.Status}
 })
 $timer.Add_Tick({$ctx=$script:Rdna2GuiContext;Invoke-Rdna2GuiTick $ctx.State $ctx.Controls|Out-Null;if($null -ne $ctx.ShowEvent -and $ctx.ShowEvent.WaitOne(0)){$ctx.Form.Show();$ctx.Form.Activate()};Update-Rdna2GuiTrayText $ctx.State $ctx.TrayIcon})
 $form.Add_FormClosing({param($sender,$eventArgs)Invoke-Rdna2GuiFormClosing $script:Rdna2GuiContext.State $script:Rdna2GuiContext.Form $script:Rdna2GuiContext.TrayIcon $eventArgs})
 if($state.Running){Set-Rdna2GuiStatus $state 'Runtime already running (detached from a previous window). Press Stop to stop it.'|Out-Null}else{Set-Rdna2GuiStatus $state 'Click a model to load it.'|Out-Null}
 $controls.StatusLabel.Text=[string]$state.Status
 Update-Rdna2GuiControls $state $controls
 $timer.Start()
 try{[void][Windows.Forms.Application]::Run($form)}finally{$timer.Dispose();try{if($null -ne $script:Rdna2GuiContext.TrayIcon){$script:Rdna2GuiContext.TrayIcon.Visible=$false;$script:Rdna2GuiContext.TrayIcon.Dispose()}}catch{};$form.Dispose();try{if($guiMutexHeld){$guiMutex.ReleaseMutex()}}catch{};try{$guiMutex.Dispose()}catch{};try{$showEvent.Dispose()}catch{}}
}

$rdna2GuiDotSourced=$MyInvocation.InvocationName -eq '.'
if($SelfTest){
 $effectiveData=$DataDirectory
 if([string]::IsNullOrWhiteSpace($effectiveData)){$effectiveData=Join-Path ([IO.Path]::GetTempPath()) ('rdna2-gui-selftest-'+$PID)}
 $result=$null
 try{$result=Invoke-Rdna2GuiSelfTest -Root $PSScriptRoot -ConfigFile $ConfigFile -DataDirectory $effectiveData}catch{$result=[pscustomobject]@{pass=$false;script='RDNA2.Gui.ps1';error=$_.Exception.Message}}
 if($rdna2GuiDotSourced){return $result}
 $result|ConvertTo-Json -Depth 6
 if([bool]$result.pass){exit 0}else{exit 1}
}
if($rdna2GuiDotSourced){return}
Invoke-Rdna2GuiMain -Root $PSScriptRoot -ConfigFile $ConfigFile -DataDirectory $DataDirectory
