# SPDX-License-Identifier: MIT
param([string]$WorkDirectory)
$ErrorActionPreference='Stop';$root=Split-Path -Parent $PSScriptRoot
if(!$WorkDirectory){throw 'Pass a writable temporary WorkDirectory outside the release archive.'}
$work=[IO.Path]::GetFullPath($WorkDirectory);New-Item -ItemType Directory -Force -Path $work|Out-Null
$env:TEMP=$work;$env:TMP=$work
. (Join-Path $root 'RDNA2.Launcher.ps1')
$script:checks=0
function Check($value,[string]$label){$script:checks++;if(!$value){throw "FAILED:$label"}}
function Reject([scriptblock]$action,[string]$label){$rejected=$false;try{&$action|Out-Null}catch{$rejected=$true};Check $rejected $label}
function Clone-Preset($Preset){return ($Preset|ConvertTo-Json -Depth 16|ConvertFrom-Json)}

# Synthetic metadata only: no model file, server or GPU is touched.
$metadata=@{architecture='qwen2';context_length=[long]4096;vision=$false;name='Selftest';has_chat_template=$true}
$base=New-Rdna2CustomPreset 'D:\virtual\selftest-preset.gguf' $metadata
$base.model_id='selftest-preset.gguf'
Check (Test-Rdna2CustomPreset $base) 'store-shaped default custom preset accepted'

# Relaxed validation: every accepted variant mirrors a server-parsed value.
$accept=@(
 @{label='temperature 0.9 both';apply={param($p)$p.ini.temp='0.9';$p.request.temperature=0.9}},
 @{label='temperature 0 both';apply={param($p)$p.ini.temp='0';$p.request.temperature=0}},
 @{label='temperature 2 both';apply={param($p)$p.ini.temp='2';$p.request.temperature=2}},
 @{label='temperature 2.5 both (unlocked)';apply={param($p)$p.ini.temp='2.5';$p.request.temperature=2.5}},
 @{label='np 4 (unlocked)';apply={param($p)$p.ini.np='4'}},
 @{label='ngl 1500 (unlocked)';apply={param($p)$p.ini.'n-gpu-layers'='1500'}},
 @{label='presence_penalty 3.5 (finite only)';apply={param($p)$p.request.presence_penalty=3.5}},
 @{label='repeat_penalty 3.5 (finite >0)';apply={param($p)$p.request.repeat_penalty=3.5}},
 @{label='top_p 1.5 (finite only)';apply={param($p)$p.request.top_p=1.5}},
 @{label='min_p -0.5 (finite only)';apply={param($p)$p.request.min_p=-0.5}},
 @{label='spec draft-ngl auto';apply={param($p)$p.ini|Add-Member -NotePropertyName 'spec-draft-ngl' -NotePropertyValue 'auto'}},
 @{label='spec-ngram-mod-n-match 16';apply={param($p)$p.ini|Add-Member -NotePropertyName 'spec-ngram-mod-n-match' -NotePropertyValue '16'}},
 @{label='cache f16';apply={param($p)$p.ini.'cache-type-k'='f16';$p.ini.'cache-type-v'='f16'}},
 @{label='cache bf16';apply={param($p)$p.ini.'cache-type-v'='bf16'}},
 @{label='cache q4_0';apply={param($p)$p.ini.'cache-type-k'='q4_0'}},
 @{label='cache kvarn4';apply={param($p)$p.ini.'cache-type-k'='kvarn4';$p.ini.'cache-type-v'='kvarn4'}},
 @{label='cache f8_e4m3';apply={param($p)$p.ini.'cache-type-v'='f8_e4m3'}},
 @{label='flash off';apply={param($p)$p.ini.'flash-attn'='off'}},
 @{label='flash auto';apply={param($p)$p.ini.'flash-attn'='auto'}},
 @{label='kv-unified true';apply={param($p)$p.ini.'kv-unified'='true'}},
 @{label='load-mode mmap';apply={param($p)$p.ini.'load-mode'='mmap'}},
 @{label='load-mode auto';apply={param($p)$p.ini.'load-mode'='auto'}},
 @{label='load-mode none';apply={param($p)$p.ini.'load-mode'='none'}},
 @{label='load-mode mlock';apply={param($p)$p.ini.'load-mode'='mlock'}},
 @{label='load-mode mmap+mlock';apply={param($p)$p.ini.'load-mode'='mmap+mlock'}},
 @{label='threads 4';apply={param($p)$p.ini.threads='4'}},
 @{label='threads-batch 2';apply={param($p)$p.ini.'threads-batch'='2'}},
 @{label='batch 2048 ubatch 128';apply={param($p)$p.ini.b='2048';$p.ini.ub='128'}},
 @{label='ctx-checkpoints 0';apply={param($p)$p.ini.'ctx-checkpoints'='0'}},
 @{label='checkpoint-min-step 1';apply={param($p)$p.ini.'checkpoint-min-step'='1'}},
 @{label='n-predict 0';apply={param($p)$p.ini.'n-predict'='0'}},
 @{label='n-predict -1';apply={param($p)$p.ini.'n-predict'='-1'}},
 @{label='n-predict 12345';apply={param($p)$p.ini.'n-predict'='12345'}},
 @{label='ngl 0';apply={param($p)$p.ini.'n-gpu-layers'='0'}},
 @{label='ngl 21';apply={param($p)$p.ini.'n-gpu-layers'='21'}},
 @{label='kv-tail-tokens 128';apply={param($p)$p.ini|Add-Member -NotePropertyName 'kv-tail-tokens' -NotePropertyValue '128'}},
 @{label='image-max-tokens 256';apply={param($p)$p.ini|Add-Member -NotePropertyName 'image-max-tokens' -NotePropertyValue '256'}},
 @{label='lazy-mode auto';apply={param($p)$p.ini|Add-Member -NotePropertyName 'lazy-mode' -NotePropertyValue 'auto'}},
 @{label='spec sssd';apply={param($p)$p.ini.'spec-type'='sssd'}},
 @{label='spec draft-mtp with draft';apply={param($p)$p.ini.'spec-type'='draft-mtp';$p.ini|Add-Member -NotePropertyName 'spec-draft-model' -NotePropertyValue '@DRAFT_ROOT@/draft.gguf'}},
 @{label='spec-draft-n-max 6';apply={param($p)$p.ini|Add-Member -NotePropertyName 'spec-draft-n-max' -NotePropertyValue '6'}},
 @{label='context equals native';apply={param($p)$p.ini.c='4096'}},
 @{label='context 1';apply={param($p)$p.ini.c='1'}},
 @{label='top_p 0.5';apply={param($p)$p.request.top_p=0.5}},
 @{label='top_k 0';apply={param($p)$p.request.top_k=0}},
 @{label='min_p 0.05';apply={param($p)$p.request.min_p=0.05}},
 @{label='repeat_penalty 1.2';apply={param($p)$p.request.repeat_penalty=1.2}},
 @{label='presence_penalty -0.5';apply={param($p)$p.request.presence_penalty=-0.5}},
 @{label='frequency_penalty 0.5';apply={param($p)$p.request.frequency_penalty=0.5}},
 @{label='max_tokens 0';apply={param($p)$p.request.max_tokens=0}},
 @{label='parallel_tool_calls true';apply={param($p)$p.request.parallel_tool_calls=$true}},
 @{label='tool_choice none';apply={param($p)$p.request.tool_choice='none'}}
)
foreach($case in $accept){
 $candidate=Clone-Preset $base;& $case.apply $candidate
 Check (Test-Rdna2CustomPreset $candidate) ("accepted: "+$case.label)
}

$reject=@(
 @{label='temperature -0.5';apply={param($p)$p.ini.temp='-0.5';$p.request.temperature=-0.5}},
 @{label='repeat_penalty 0 (engine throws <= 0)';apply={param($p)$p.request.repeat_penalty=0}},
 @{label='np 0';apply={param($p)$p.ini.np='0'}},
 @{label='temperature mismatch';apply={param($p)$p.request.temperature=0.9}},
 @{label='cache bogus';apply={param($p)$p.ini.'cache-type-k'='bogus'}},
 @{label='flash bogus';apply={param($p)$p.ini.'flash-attn'='sometimes'}},
 @{label='kv-unified yes';apply={param($p)$p.ini.'kv-unified'='yes'}},
 @{label='load-mode bogus';apply={param($p)$p.ini.'load-mode'='bogus'}},
 @{label='threads 0';apply={param($p)$p.ini.threads='0'}},
 @{label='threads-batch 0';apply={param($p)$p.ini.'threads-batch'='0'}},
 @{label='batch 0';apply={param($p)$p.ini.b='0'}},
 @{label='ubatch -1';apply={param($p)$p.ini.ub='-1'}},
 @{label='ctx-checkpoints -1';apply={param($p)$p.ini.'ctx-checkpoints'='-1'}},
 @{label='checkpoint-min-step 0';apply={param($p)$p.ini.'checkpoint-min-step'='0'}},
 @{label='n-predict -2';apply={param($p)$p.ini.'n-predict'='-2'}},
 @{label='ngl -1';apply={param($p)$p.ini.'n-gpu-layers'='-1'}},
 @{label='spec-draft-ngl bogus';apply={param($p)$p.ini|Add-Member -NotePropertyName 'spec-draft-ngl' -NotePropertyValue 'sometimes'}},
 @{label='spec-ngram-mod-n-match 0';apply={param($p)$p.ini|Add-Member -NotePropertyName 'spec-ngram-mod-n-match' -NotePropertyValue '0'}},
 @{label='kv-tail-tokens -1';apply={param($p)$p.ini|Add-Member -NotePropertyName 'kv-tail-tokens' -NotePropertyValue '-1'}},
 @{label='spec bogus';apply={param($p)$p.ini.'spec-type'='bogus'}},
 @{label='draft-mtp without draft model';apply={param($p)$p.ini.'spec-type'='draft-mtp'}},
 @{label='draft placeholder bare path';apply={param($p)$p.ini|Add-Member -NotePropertyName 'spec-draft-model' -NotePropertyValue 'C:/drafts/draft.gguf'}},
 @{label='spec-draft-n-max -1';apply={param($p)$p.ini|Add-Member -NotePropertyName 'spec-draft-n-max' -NotePropertyValue '-1'}},
 @{label='context 0';apply={param($p)$p.ini.c='0'}},
 @{label='context above native';apply={param($p)$p.ini.c='4097'}},
 @{label='top_k -1';apply={param($p)$p.request.top_k=-1}},
 @{label='max_tokens -1';apply={param($p)$p.request.max_tokens=-1}},
 @{label='tool_choice bogus';apply={param($p)$p.request.tool_choice='bogus'}}
)
foreach($case in $reject){
 $candidate=Clone-Preset $base;& $case.apply $candidate
 Reject {Test-Rdna2CustomPreset $candidate} ("rejected: "+$case.label)
}

# Shared store round-trip on a scratch data directory.
$dataDirectory=Join-Path $work 'user-data';New-Item -ItemType Directory -Force -Path $dataDirectory|Out-Null
$staleStore=Join-Path $dataDirectory 'custom-presets.json';if(Test-Path -LiteralPath $staleStore){Remove-Item -LiteralPath $staleStore -Force}
$paths=@{model='D:\virtual\selftest-preset.gguf';projector='';template='';ple='';draft=''}
$storePath=Save-Rdna2StoreCustomPreset $dataDirectory $base $paths
Check (Test-Path -LiteralPath $storePath) 'store file written'
$stored=@(Get-Rdna2StoreCustomPresets $dataDirectory)
Check ($stored.Count -eq 1 -and $stored[0].model_id -eq 'selftest-preset.gguf' -and $stored[0].custom) 'store preset lists back'
$storePaths=Get-Rdna2PresetPaths (New-Rdna2Settings) $stored[0] $dataDirectory
Check ($null -ne $storePaths -and $storePaths.model -eq $paths.model) 'store paths resolve without a settings mirror'
$updated=Clone-Preset $base;$updated.ini.threads='4'
[void](Save-Rdna2StoreCustomPreset $dataDirectory $updated $paths)
$stored=@(Get-Rdna2StoreCustomPresets $dataDirectory)
Check ($stored.Count -eq 1 -and $stored[0].ini.threads -eq '4') 'store upsert replaces by ID'
Check (Remove-Rdna2StoreCustomPreset $dataDirectory 'selftest-preset.gguf') 'store delete reports removal'
Check (@(Get-Rdna2StoreCustomPresets $dataDirectory).Count -eq 0) 'store empty after delete'
Check (!(Remove-Rdna2StoreCustomPreset $dataDirectory 'selftest-preset.gguf')) 'store delete of a missing preset reports false'

# Merge precedence: catalog < legacy settings customs < shared store.
$catalog=Get-Rdna2Presets $root
Check ($catalog.Count -eq 36) 'catalog still validates at 36 strict release presets'
[void](Save-Rdna2StoreCustomPreset $dataDirectory $base $paths)
$merged=@(Get-Rdna2PresetList $root (New-Rdna2Settings) $dataDirectory)
Check ($merged.Count -eq 37) 'store preset merges after the catalog'
$shadow=Clone-Preset $base;$shadow.model_id=$catalog[0].model_id;$shadow.ini.model='@MODEL_ROOT@/'+$catalog[0].model_id;$shadow.alias=$catalog[0].model_id
foreach($extraKey in @('mmproj','ple')){if($shadow.ini.PSObject.Properties.Name -contains $extraKey){$shadow.ini.PSObject.Properties.Remove($extraKey)}}
[void](Save-Rdna2StoreCustomPreset $dataDirectory $shadow $paths)
$merged=@(Get-Rdna2PresetList $root (New-Rdna2Settings) $dataDirectory)
$winner=@($merged|Where-Object{$_.model_id -ceq $catalog[0].model_id})
Check ($winner.Count -eq 1 -and $winner[0].custom -eq $true) 'store preset shadows a same-file catalog preset'

$result=@{pass=$true;assertions=$script:checks;server_or_model_started=$false;GPU_calls=$false;work_directory=$work}
$result|ConvertTo-Json|Set-Content -LiteralPath (Join-Path $work 'preset-store-tests.json') -Encoding UTF8;$result|ConvertTo-Json
