# SPDX-License-Identifier: MIT
param([string]$WorkDirectory,[string]$ModelDirectory='D:\models')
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
function Write-Fixture([string]$Name,[scriptblock]$Body){
 $file=Join-Path $work $Name;$stream=[IO.File]::Open($file,[IO.FileMode]::Create,[IO.FileAccess]::Write,[IO.FileShare]::None);$writer=New-Object IO.BinaryWriter($stream)
 try{& $Body $writer}finally{$writer.Dispose()}
 return $file
}
function Write-Header($Writer,[uint64]$KvCount,[uint64]$TensorCount=0,[uint32]$Version=3){$Writer.Write([Text.Encoding]::ASCII.GetBytes('GGUF'));$Writer.Write([uint32]$Version);$Writer.Write([uint64]$TensorCount);$Writer.Write([uint64]$KvCount)}
function Write-Key($Writer,[string]$Key,[uint32]$Type){$bytes=[Text.Encoding]::UTF8.GetBytes($Key);$Writer.Write([uint64]$bytes.Length);$Writer.Write($bytes);$Writer.Write([uint32]$Type)}
function Write-Text($Writer,[string]$Text){$bytes=[Text.Encoding]::UTF8.GetBytes($Text);$Writer.Write([uint64]$bytes.Length);$Writer.Write($bytes)}

foreach($file in @('Start-RDNA2.ps1','RDNA2.Launcher.ps1','tests\Test-CustomModel.ps1')){$tokens=$null;$errors=$null;[Management.Automation.Language.Parser]::ParseFile((Join-Path $root $file),[ref]$tokens,[ref]$errors)|Out-Null;Check ($errors.Count -eq 0) "syntax:$file"}

# Synthetic GGUF header fixtures: no model, server or GPU is started.
$valid=Write-Fixture 'valid-synthetic.gguf' {param($w)
 Write-Header $w 4
 Write-Key $w 'general.architecture' 8;Write-Text $w 'qwen2'
 Write-Key $w 'qwen2.context_length' 4;$w.Write([uint32]4096)
 Write-Key $w 'tokenizer.ggml.tokens' 9;$w.Write([uint32]8);$w.Write([uint64]3);foreach($token in @('a','bc','def')){Write-Text $w $token}
 Write-Key $w 'tokenizer.chat_template' 8;Write-Text $w '{{ messages }}'
}
$synthetic=Get-Rdna2GgufMetadata $valid
Check ($synthetic.architecture -eq 'qwen2' -and $synthetic.context_length -eq 4096 -and $synthetic.has_chat_template -and !$synthetic.vision) 'synthetic GGUF metadata extraction'
Reject {Get-Rdna2GgufMetadata (Join-Path $work 'missing.gguf')} 'missing GGUF file rejected'
$empty=Write-Fixture 'empty.gguf' {}
Reject {Get-Rdna2GgufMetadata $empty} 'empty file rejected'
$badMagic=Write-Fixture 'bad-magic.gguf' {param($w) $w.Write([Text.Encoding]::ASCII.GetBytes('GGUX'));$w.Write([uint32]3);$w.Write([uint64]0);$w.Write([uint64]0)}
Reject {Get-Rdna2GgufMetadata $badMagic} 'non-GGUF magic rejected'
$badVersion=Write-Fixture 'bad-version.gguf' {param($w) Write-Header $w 0 0 4}
Reject {Get-Rdna2GgufMetadata $badVersion} 'unsupported GGUF version rejected'
$truncated=Write-Fixture 'truncated.gguf' {param($w) Write-Header $w 1}
Reject {Get-Rdna2GgufMetadata $truncated} 'truncated metadata rejected'
$hugeKey=Write-Fixture 'huge-key.gguf' {param($w) Write-Header $w 1;$w.Write([uint64][uint64]::MaxValue)}
Reject {Get-Rdna2GgufMetadata $hugeKey} 'oversized metadata key rejected'
$unknownType=Write-Fixture 'unknown-type.gguf' {param($w) Write-Header $w 1;Write-Key $w 'general.architecture' 99}
Reject {Get-Rdna2GgufMetadata $unknownType} 'unknown metadata type rejected'
$hugeArray=Write-Fixture 'huge-array.gguf' {param($w) Write-Header $w 1;Write-Key $w 'tokenizer.test' 9;$w.Write([uint32]8);$w.Write([uint64]20000000)}
Reject {Get-Rdna2GgufMetadata $hugeArray} 'oversized metadata array rejected'
$oversizedString=Write-Fixture 'oversized-string.gguf' {param($w) Write-Header $w 1;Write-Key $w 'tokenizer.ggml.tokens' 9;$w.Write([uint32]8);$w.Write([uint64]1);$w.Write([uint64]50000000)}
Reject {Get-Rdna2GgufMetadata $oversizedString} 'array string beyond the header limit rejected'
$badCount=Write-Fixture 'bad-count.gguf' {param($w) Write-Header $w 2000000}
Reject {Get-Rdna2GgufMetadata $badCount} 'invalid metadata count rejected'
$textFile=Join-Path $work 'not-a-gguf.txt';[IO.File]::WriteAllText($textFile,'plain text, not a model')
Reject {Get-Rdna2GgufMetadata $textFile} 'non-GGUF file rejected'

# Read-only real GGUF headers from the model directory; expected values were
# cross-checked against gguf-py's independent reader.
$realModels=@(
 @{file='qwen2.5-0.5b-instruct-q4_k_m.gguf';architecture='qwen2';context=32768;blocks=24;embedding=896;heads=14;headkv=2;template=$true},
 @{file='bge-small-en-v1.5-q4_k_m.gguf';architecture='bert';context=512;blocks=12;embedding=384;heads=12;headkv=0;template=$false},
 @{file='jina-reranker-v1-tiny-en-Q4_K_M.gguf';architecture='jina-bert-v2';context=8192;blocks=4;embedding=384;heads=12;headkv=0;template=$false}
)
$realCount=0;$samplePath='';$sampleMetadata=$null;$nonVisionPath='';$qwenPath='';$qwenMetadata=$null
foreach($case in $realModels){
 $file=Join-Path $ModelDirectory $case.file
 if(!(Test-Path -LiteralPath $file -PathType Leaf)){continue}
 $realCount++;$metadata=Get-Rdna2GgufMetadata $file
 Check ($metadata.architecture -eq $case.architecture) "architecture:$($case.file)"
 Check ($metadata.context_length -eq $case.context) "context:$($case.file)"
 Check ($metadata.block_count -eq $case.blocks) "block count:$($case.file)"
 Check ($metadata.embedding_length -eq $case.embedding) "embedding length:$($case.file)"
 Check ($metadata.head_count -eq $case.heads) "head count:$($case.file)"
 Check ($metadata.head_count_kv -eq $case.headkv) "head count kv:$($case.file)"
 Check ($metadata.has_chat_template -eq $case.template) "chat template:$($case.file)"
 Check (!$metadata.vision) "text model is not a projector:$($case.file)"
 if(!$sampleMetadata){$samplePath=$file;$sampleMetadata=$metadata}
 if($case.file -like 'qwen2.5-0.5b*'){$qwenPath=$file;$qwenMetadata=$metadata}
 if($case.file -like 'bge-small*'){$nonVisionPath=$file}
}
Check ($realCount -gt 0) "at least one real GGUF model was available under $ModelDirectory"
$projectorPath=Join-Path $ModelDirectory 'B1-9B.mmproj-Q8_0.gguf';$projectorMetadata=$null
if(Test-Path -LiteralPath $projectorPath -PathType Leaf){$projectorMetadata=Get-Rdna2GgufMetadata $projectorPath;Check ($projectorMetadata.vision -and $projectorMetadata.architecture -eq 'clip' -and $projectorMetadata.context_length -eq 0) 'vision projector metadata detected'}

if($qwenMetadata){
 $preset=New-Rdna2CustomPreset $qwenPath $qwenMetadata
 Check ($preset.model_id -match '^custom/[0-9a-f]{12}/qwen2\.5-0\.5b-instruct-q4_k_m\.gguf$') 'custom model ID is namespaced and stable'
 Check ($preset.alias -eq 'qwen2.5-0.5b-instruct-q4_k_m.gguf') 'custom alias is the GGUF file name'
 Check ($preset.ini.c -eq '32768' -and $preset.ini.b -eq '512' -and $preset.ini.ub -eq '512') 'custom context and batch settings'
 Check ($preset.ini.'cache-type-k' -eq 'q8_0' -and $preset.ini.'cache-type-v' -eq 'q8_0') 'custom KV cache types'
 Check ($preset.ini.'n-gpu-layers' -eq '99' -and $preset.ini.threads -eq '8' -and $preset.ini.'threads-batch' -eq '8') 'custom placement and CPU threads'
 Check ($preset.ini.'spec-type' -eq 'none' -and $preset.ini.'ctx-checkpoints' -eq '32' -and $preset.ini.'checkpoint-min-step' -eq '8192') 'custom speculative and checkpoint settings'
 Check ($preset.ini.'n-predict' -eq '32768' -and $preset.ini.'kv-unified' -eq 'false' -and $preset.ini.'load-mode' -eq 'dio' -and $preset.ini.jinja -eq 'true' -and $preset.ini.temp -eq '0.4') 'custom output, KV, load and Jinja settings'
 Check ($preset.ini.'flash-attn' -eq 'on') 'custom flash attention setting'
 Check ($preset.request.max_tokens -eq 32768 -and $preset.request.temperature -eq 0.4 -and $preset.request.top_p -eq 0.95 -and $preset.request.top_k -eq 20) 'custom request sampling settings'
 Check ($preset.request.min_p -eq 0 -and $preset.request.repeat_penalty -eq 1 -and $preset.request.parallel_tool_calls -eq $false -and $preset.request.tool_choice -eq 'auto') 'custom request tool settings'
 Check (!$preset.vision -and !$preset.embedded_vision -and $preset.native_context_length -eq 32768 -and !$preset.context_capped) 'custom text model capability fields'
 $paths=@{model=$qwenPath;projector='';template='';ple=''}
 Check (Test-Rdna2ModelPaths $preset $paths) 'custom model paths validate'
 $cacheConfig=Get-Rdna2CacheConfig $preset
 Check ($cacheConfig.n_ctx -eq 32768 -and $cacheConfig.n_parallel -eq 1 -and $cacheConfig.n_threads -eq 8) 'custom preset satisfies the cache policy shape'
 Check (Test-Rdna2Limits (New-Rdna2Settings).limits) 'default RAM limits validate for a custom model'
 $argumentsList=New-Rdna2Arguments $preset $paths 8080 $work (Join-Path $work 'ui.json')
 Check (@($argumentsList|Where-Object{$_ -eq '--spec-type'}).Count -eq 1) 'exactly one speculative type argument'
 $specAt=[array]::IndexOf($argumentsList,'--spec-type');Check ($argumentsList[$specAt+1] -eq 'none') 'default none speculative type argument'
 $sssdPreset=$preset|ConvertTo-Json -Depth 16|ConvertFrom-Json;$sssdPreset.ini.'spec-type'='sssd';Check (Test-Rdna2CustomPreset $sssdPreset) 'opt-in sssd custom preset accepted'
 $badSpec=$preset|ConvertTo-Json -Depth 16|ConvertFrom-Json;$badSpec.ini.'spec-type'='bogus';Reject {Test-Rdna2CustomPreset $badSpec} 'unsupported spec-type rejected'
 Check ($argumentsList -contains '--jinja' -and $argumentsList -contains '--no-kv-unified') 'Jinja and non-unified KV arguments'
 $aliasAt=[array]::IndexOf($argumentsList,'--alias');Check ($argumentsList[$aliasAt+1] -eq $preset.alias) 'custom alias argument'
 [IO.File]::WriteAllText((Join-Path $work 'bad-model.gguf'),'not a gguf')
 Reject {Test-Rdna2ModelPaths $preset @{model=(Join-Path $work 'bad-model.gguf')}} 'non-GGUF model file rejected'
 $tampered=$preset|ConvertTo-Json -Depth 16|ConvertFrom-Json;$tampered.ini.'cache-type-v'='f16';Check (Test-Rdna2CustomPreset $tampered) 'server-supported f16 KV custom preset accepted'
 $tampered=$preset|ConvertTo-Json -Depth 16|ConvertFrom-Json;$tampered.ini.'cache-type-v'='bogus-cache';Reject {Test-Rdna2CustomPreset $tampered} 'unsupported KV cache type rejected'
 $tampered=$preset|ConvertTo-Json -Depth 16|ConvertFrom-Json;$tampered.ini.np='2';Check (Test-Rdna2CustomPreset $tampered) 'multi-slot custom preset accepted (np unlocked)'
 $tampered=$preset|ConvertTo-Json -Depth 16|ConvertFrom-Json;$tampered.ini.np='0';Reject {Test-Rdna2CustomPreset $tampered} 'zero-slot custom preset rejected'
 $tampered=$preset|ConvertTo-Json -Depth 16|ConvertFrom-Json;$tampered.ini.c='0';Reject {Test-Rdna2CustomPreset $tampered} 'zero-context custom preset rejected'
 $tampered=$preset|ConvertTo-Json -Depth 16|ConvertFrom-Json;$tampered.request.temperature=0.9;Reject {Test-Rdna2CustomPreset $tampered} 'unsupported temperature rejected'
}
$capped=New-Rdna2CustomPreset 'D:\virtual\Long.gguf' @{architecture='qwen2';context_length=[long]524288;vision=$false}
Check ($capped.ini.c -eq '262144') 'context is capped to 262144'
Check ($capped.context_capped -and $capped.native_context_length -eq 524288) 'context cap is recorded'
$small=New-Rdna2CustomPreset 'D:\virtual\Small.gguf' @{architecture='qwen2';context_length=[long]4096;vision=$false}
Check ($small.ini.c -eq '4096' -and !$small.context_capped) 'small native context is kept'
Reject {New-Rdna2CustomPreset 'D:\virtual\NoContext.gguf' @{architecture='qwen2';context_length=[long]0;vision=$false}} 'missing native context rejected'
$embedded=New-Rdna2CustomPreset $samplePath @{architecture='gemma4';context_length=[long]131072;vision=$true}
Check ($embedded.vision -and $embedded.embedded_vision -and !(Test-Rdna2PresetValue $embedded.ini 'mmproj')) 'embedded vision needs no projector'
Check (Test-Rdna2ModelPaths $embedded @{model=$samplePath}) 'embedded vision validates without a projector file'

if($projectorMetadata -and $qwenMetadata){
 $visionPreset=New-Rdna2CustomPreset $qwenPath $qwenMetadata $projectorPath
 Check ($visionPreset.vision -and $visionPreset.ini.mmproj -eq '@PROJECTOR_ROOT@/B1-9B.mmproj-Q8_0.gguf') 'projector attachment sets the placeholder'
 Check (Test-Rdna2ModelPaths $visionPreset @{model=$qwenPath;projector=$projectorPath}) 'vision paths validate'
 Reject {Test-Rdna2ModelPaths $visionPreset @{model=$qwenPath;projector=''}} 'missing projector rejected'
 Reject {New-Rdna2CustomPreset $projectorPath $projectorMetadata} 'projector cannot be used as a text model'
 Check ((Get-Rdna2VisionProjectorMetadata $projectorPath).vision) 'projector metadata helper accepts an mmproj'
 $visionSettings=New-Rdna2Settings;$visionPaths=@{model=$qwenPath;projector=$projectorPath};$visionPaths.custom=$true;$visionPaths.preset=ConvertTo-Rdna2Hashtable $visionPreset;$visionSettings.models[$visionPreset.model_id]=$visionPaths
 $visionFile=Join-Path $work 'vision-settings.json';Write-Rdna2Settings $visionFile $visionSettings;$visionRound=@(Get-Rdna2CustomPresets (Read-Rdna2Settings $visionFile))
 Check ($visionRound.Count -eq 1 -and $visionRound[0].vision -and $visionRound[0].ini.mmproj -like '@PROJECTOR_ROOT@/*') 'vision custom entry round-trips'
}
if($nonVisionPath){Reject {Get-Rdna2VisionProjectorMetadata $nonVisionPath} 'non-vision GGUF rejected as projector'}

if($qwenMetadata){
 $preset=New-Rdna2CustomPreset $qwenPath $qwenMetadata
 $settings=New-Rdna2Settings
 $paths=@{model=$qwenPath;projector='';template='';ple=''};$paths.custom=$true;$paths.preset=ConvertTo-Rdna2Hashtable $preset
 $settings.models[$preset.model_id]=$paths
 $settings.models['catalog-placeholder.gguf']=@{model=$qwenPath;projector='';template='';ple=''}
 $file=Join-Path $work 'settings.json';Write-Rdna2Settings $file $settings;$loaded=Read-Rdna2Settings $file
 Check ($loaded.models.ContainsKey($preset.model_id)) 'custom entry persists in settings.json'
 $custom=@(Get-Rdna2CustomPresets $loaded)
 Check ($custom.Count -eq 1) 'only custom entries are listed as custom'
 Check ($custom[0].model_id -eq $preset.model_id -and $custom[0].ini.c -eq '32768' -and $custom[0].gguf_architecture -eq 'qwen2' -and !$custom[0].vision) 'custom preset round-trips through settings.json'
 $merged=@(Get-Rdna2PresetList $root $loaded)
 Check ($merged.Count -eq @(Get-Rdna2Presets $root).Count+1) 'custom entry merges into the catalog'
 Check ((Get-Rdna2DisplayName $merged[-1]) -like '*(custom)') 'custom entry is marked in the menu label'
 $roundTripArgs=New-Rdna2Arguments $custom[0] $paths 8080 $work (Join-Path $work 'ui2.json')
 Check (@($roundTripArgs|Where-Object{$_ -eq '--spec-type'}).Count -eq 1) 'round-tripped preset has no duplicate spec-type'
 $settings.lastPreset=$preset.model_id;Write-Rdna2Settings $file $settings;Check ((Read-Rdna2Settings $file).lastPreset -eq $preset.model_id) 'last preset persists'
 $broken=New-Rdna2Settings;$broken.models['custom/broken/x.gguf']=@{custom=$true;preset=@{ini='bad';request='bad'};model=$qwenPath}
 $oldWarning=$WarningPreference;$WarningPreference='SilentlyContinue';$brokenRows=@(Get-Rdna2CustomPresets $broken);$WarningPreference=$oldWarning
 Check ($brokenRows.Count -eq 0) 'malformed custom entry is skipped'
}
$dupMerged=@(Merge-Rdna2Presets @([pscustomobject]@{model_id='model-a.gguf';tag='catalog'}) @([pscustomobject]@{model_id='MODEL-A.gguf';tag='custom'}))
Check ($dupMerged.Count -eq 1 -and $dupMerged[0].tag -eq 'custom') 'duplicate preset IDs merge with the later source winning'
Reject {Merge-Rdna2Presets @(@{model_id=' '}) @()} 'preset without an ID rejected'

if($qwenMetadata){
 # Exercise the [C] flow without dialogs by replacing the picker and prompt.
 $script:modelPick=$qwenPath
 function Select-Rdna2File([string]$Title,[string]$Expected,[switch]$Template,[switch]$ConsoleOnly){if($Title -like 'Choose any model GGUF'){return $script:modelPick};return $null}
 function Read-Host([string]$Prompt){return ''}
 $flowSettings=New-Rdna2Settings;$flowConfig=Join-Path $work 'flow-settings.json'
 $flowPreset=Select-Rdna2CustomPreset $root $flowSettings $flowConfig -ConsoleOnly
 Check ($flowPreset.custom -and $flowSettings.models.ContainsKey($flowPreset.model_id)) 'custom flow saves the entry in memory'
 Check ((Read-Rdna2Settings $flowConfig).models.ContainsKey($flowPreset.model_id)) 'custom flow writes settings.json'
 Check (@(Get-Rdna2CustomPresets (Read-Rdna2Settings $flowConfig)).Count -eq 1) 'custom flow entry is listed on the next run'
 if($projectorMetadata){$script:modelPick=$projectorPath;Reject {Select-Rdna2CustomPreset $root (New-Rdna2Settings) (Join-Path $work 'flow-reject.json') -ConsoleOnly} 'custom flow rejects a projector as the model'}
}

$result=@{pass=$true;assertions=$script:checks;server_or_model_started=$false;job_created=$false;GPU_calls=$false;model_directory=$ModelDirectory;real_models_read=$realCount;fixture_scope='tiny synthetic headers plus read-only real GGUF headers';work_directory=$work}
$result|ConvertTo-Json|Set-Content -LiteralPath (Join-Path $work 'custom-model-tests.json') -Encoding UTF8;$result|ConvertTo-Json
