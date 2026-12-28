# SPDX-License-Identifier: MIT
Set-StrictMode -Version 2
. (Join-Path $PSScriptRoot 'RDNA2.Cache.ps1')

function Get-Rdna2DataDirectory([string]$Root) {
 $full=[IO.Path]::GetFullPath($Root);$sha=[Security.Cryptography.SHA256]::Create()
 try{$id=([BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($full.ToLowerInvariant())))).Replace('-','').Substring(0,12).ToLowerInvariant()}finally{$sha.Dispose()}
 $candidates=New-Object Collections.Generic.List[string];$candidates.Add((Join-Path $full 'user-data'))
 $local=[Environment]::GetFolderPath('LocalApplicationData');if($local){$candidates.Add((Join-Path (Join-Path $local 'RDNA2Runtime') $id))}
 $candidates.Add((Join-Path (Join-Path ([IO.Path]::GetTempPath()) 'RDNA2Runtime') $id))
 foreach($candidate in $candidates){
  try{
   [IO.Directory]::CreateDirectory($candidate)|Out-Null
   $probe=Join-Path $candidate ('.writable-'+[Guid]::NewGuid().ToString('N'))
   $stream=New-Object IO.FileStream($probe,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None,1,[IO.FileOptions]::DeleteOnClose)
   $stream.Dispose();return [IO.Path]::GetFullPath($candidate)
  }catch{}
 }
 throw 'No writable per-installation or per-user data folder is available.'
}
function Get-Rdna2MemoryArchiveDirectory([string]$DataDirectory) {
 if([string]::IsNullOrWhiteSpace($DataDirectory)){throw 'A writable persistent data directory is required for the memory archive.'}
 return [IO.Path]::GetFullPath((Join-Path ([IO.Path]::GetFullPath($DataDirectory)) 'memory-archive'))
}
function Get-Rdna2WorkspaceDirectory([string]$DataDirectory) {
 # The server roots skills at <workspace>/.agents/skills (LLAMA_RUNTIME_WORKSPACE).
 # Default the workspace beside the persistent data and create the catalog so
 # skills dropped there are discovered; an explicit environment value wins.
 if([string]::IsNullOrWhiteSpace($DataDirectory)){throw 'A writable persistent data directory is required for the runtime workspace.'}
 $workspace=if(![string]::IsNullOrWhiteSpace($env:LLAMA_RUNTIME_WORKSPACE)){[IO.Path]::GetFullPath($env:LLAMA_RUNTIME_WORKSPACE)}else{[IO.Path]::GetFullPath((Join-Path ([IO.Path]::GetFullPath($DataDirectory)) 'workspace'))}
 $skills=Join-Path $workspace '.agents\skills'
 New-Item -ItemType Directory -Force -Path $skills|Out-Null
 return $workspace
}

function Test-Rdna2PackageRuntime([string]$Root) {
 $rootPath=[IO.Path]::GetFullPath($Root)
 $manifestPath=Join-Path $rootPath 'package-manifest.json'
 $provenancePath=Join-Path $rootPath 'build-provenance.json'
 $hasManifest=Test-Path -LiteralPath $manifestPath -PathType Leaf
 $hasProvenance=Test-Path -LiteralPath $provenancePath -PathType Leaf
 if(!$hasManifest -and !$hasProvenance){return [pscustomobject]@{verified=$false;release='unversioned-local-build';release_commit=''}}
 if(!$hasManifest -or !$hasProvenance){throw 'Release package metadata is incomplete; refusing to launch a potentially stale or mixed runtime.'}
 try{
  $manifest=Get-Content -LiteralPath $manifestPath -Raw|ConvertFrom-Json
  $provenance=Get-Content -LiteralPath $provenancePath -Raw|ConvertFrom-Json
 }catch{throw ('Release package metadata could not be parsed: '+$_.Exception.Message)}
 if($manifest.schema -ne 1 -or [string]::IsNullOrWhiteSpace([string]$manifest.release) -or
    $provenance.release -ne $manifest.release -or
    [string]$manifest.packaging_source_commit -notmatch '^[a-fA-F0-9]{40}$' -or
    [string]$provenance.release_commit -notmatch '^[a-fA-F0-9]{40}$' -or
    [string]$manifest.packaging_source_commit -ine [string]$provenance.release_commit){
  throw 'Release package identity does not match build provenance; refusing to launch.'
 }
 $required=@('bin/llama-server.exe','bin/llama-server-impl.dll','bin/llama.dll','bin/ggml-base.dll','bin/ggml-hip.dll','bin/rdna2-media-worker.exe','bin/rdna2-audio-worker.exe','bin/audiocpp.dll')
 $nativeRows=@($manifest.files|Where-Object{([string]$_.path -match '^bin/[^/]+\.(exe|dll)$')})
 foreach($relative in $required){
  if(@($nativeRows|Where-Object{[string]$_.path -ceq $relative}).Count -ne 1){throw "Release package manifest is missing a unique runtime entry: $relative"}
 }
 foreach($entry in $nativeRows){
  $relative=[string]$entry.path
  if($relative -match '(^|/)\.\.?(/|$)' -or [string]$entry.sha256 -notmatch '^[a-fA-F0-9]{64}$' -or [long]$entry.bytes -lt 1){
   throw "Invalid runtime entry in package manifest: $relative"
  }
  $nativePath=Join-Path $rootPath ($relative.Replace('/','\'))
  if(!(Test-Path -LiteralPath $nativePath -PathType Leaf)){throw "Release runtime file is missing: $relative"}
  $file=Get-Item -LiteralPath $nativePath
  if([long]$file.Length -ne [long]$entry.bytes){throw "Release runtime size differs from its manifest: $relative"}
  $hash=(Get-FileHash -LiteralPath $nativePath -Algorithm SHA256).Hash.ToLowerInvariant()
  if($hash -cne ([string]$entry.sha256).ToLowerInvariant()){throw "Release runtime hash differs from its manifest: $relative"}
 }
 return [pscustomobject]@{verified=$true;release=[string]$manifest.release;release_commit=[string]$provenance.release_commit;native_file_count=$nativeRows.Count}
}

function ConvertTo-Rdna2Hashtable($Value) {
 if($null -eq $Value){return $null}
 if($Value -is [Collections.IDictionary]){$out=@{};foreach($key in $Value.Keys){$out[$key]=ConvertTo-Rdna2Hashtable $Value[$key]};return $out}
 if($Value -is [pscustomobject]){$out=@{};foreach($property in $Value.PSObject.Properties){$out[$property.Name]=ConvertTo-Rdna2Hashtable $property.Value};return $out}
 if($Value -is [array]){return ,@($Value|ForEach-Object{ConvertTo-Rdna2Hashtable $_})}
 return $Value
}
function Get-Rdna2Presets([string]$Root) {
 $catalog=Get-Content -LiteralPath (Join-Path $Root 'presets\models.json') -Raw|ConvertFrom-Json
 $rows=@($catalog.models)
 if($catalog.schema -ne 3 -or [int]$catalog.model_count -ne $rows.Count -or $rows.Count -lt 1){throw 'The package preset catalog is missing or has an unsupported schema.'}
 $seen=[Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
 foreach($entry in $rows){
  if(!$seen.Add([string]$entry.model_id) -or $entry.model_id -notmatch '(?i)^[^/\\\x00-\x1f]+\.gguf$' -or $entry.ini.'cache-type-k' -ne 'q8_0' -or $entry.ini.'cache-type-v' -ne 'q8_0' -or
     $entry.ini.temp -ne '0.4' -or $entry.request.temperature -ne 0.4 -or
     $entry.request.max_tokens -notin @(0,32768) -or $entry.ini.threads -ne '8' -or
     $entry.ini.'threads-batch' -ne '8' -or $entry.ini.b -notin @('512','2048') -or
     $entry.ini.ub -notin @('64','128','512') -or $entry.ini.'load-mode' -ne 'dio' -or
     $entry.ini.'ctx-checkpoints' -ne '32' -or $entry.ini.'checkpoint-min-step' -ne '8192' -or
     $entry.ini.'n-predict' -notin @('0','-1','32768') -or $entry.request.parallel_tool_calls -ne $false -or
     [int]$entry.ini.c -lt 1 -or [int]$entry.ini.c -gt 750000 -or [int]$entry.ini.'n-gpu-layers' -lt 0 -or
     [int]$entry.ini.'n-gpu-layers' -gt 99){throw "Invalid q8-KV release preset: $($entry.model_id)"}
  if($entry.PSObject.Properties.Name -contains 'native_context_length'){
   if([long]$entry.native_context_length -lt 1 -or [long]$entry.ini.c -gt [long]$entry.native_context_length){throw "Preset exceeds its native context: $($entry.model_id)"}
  }
  if($entry.ini.PSObject.Properties.Name -contains 'lazy-mode'){
   if($entry.ini.'lazy-mode' -notin @('on','auto','off')){throw 'Invalid lazy-mode'}
  }
  if($entry.ini.PSObject.Properties.Name -contains 'ple'){
   if([string]$entry.ini.ple -notmatch '^@MODEL_ROOT@/[^/\\,\x00-\x1f]+$' -or $entry.ini.'lazy-mode' -ne 'on'){throw 'Invalid PLE companion preset'}
  }
  if([bool]$entry.vision -ne ($entry.ini.PSObject.Properties.Name -contains 'mmproj')){throw "Vision/projector mismatch: $($entry.model_id)"}
 }
 return $rows
}
function Get-Rdna2DisplayName($PresetOrId) {
 $preset=$null;$Id=''
 if($PresetOrId -is [string]){$Id=$PresetOrId}else{$preset=$PresetOrId;$Id=[string](Get-Rdna2CacheValue $preset 'model_id' '')}
 if($null -ne $preset -and (Get-Rdna2CacheValue $preset 'custom' $false)){return ([IO.Path]::GetFileNameWithoutExtension($Id)+' (custom)')}
 if($Id -like 'empero-ai_Qwythos*'){return 'Qwythos v2 9B Q8_0'}
 if($Id -like 'Qwen3.5-9B-Claude-3xMerge*'){return 'Qwen3.5 9B 3xMerge Heretic Q8_0 (vision)'}
 if($Id -like 'Qwythos-9B-Claude-Mythos-5-1M-uncensored-heretic*'){return 'Qwythos Mythos 1M Heretic Q8_0 (vision)'}
 if($Id -like 'B1-9B*'){return 'B1 9B Q8_0'}
 if($Id -like 'DeepSeek-V4-Pro-Qwen3.5-9B-Tema_Q*'){return 'DeepSeek Tema_Q Abliterated 9B Q8_0'}
 if($Id -like 'DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED*'){return 'DeepSeek Uncensored Heretic 9B Q8_0'}
 return [IO.Path]::GetFileNameWithoutExtension($Id)
}
function New-Rdna2Settings {return @{schema=2;lastPreset='';models=@{};limits=@{MaxSystemRamBytes=0;MinFreeRamMiB=0};GpuIndex='0';Port=8080}}
function Read-Rdna2Settings([string]$File) {
 if(!(Test-Path -LiteralPath $File)){return New-Rdna2Settings}
 $settings=ConvertTo-Rdna2Hashtable (Get-Content -LiteralPath $File -Raw|ConvertFrom-Json)
 if($settings.schema -eq 1 -and $settings.models -is [Collections.IDictionary] -and $settings.limits -is [Collections.IDictionary]){
  $old=[double]$settings.limits.MaxSystemRamMiB
  if([double]::IsNaN($old) -or $old -lt 512 -or $old -gt 6144){throw 'Invalid version 1 RAM limit in settings file.'}
  $settings.limits.MaxSystemRamBytes=if($old -eq 6144){[int64]14000000000}else{[int64][math]::Round($old*1MB)}
  [void]$settings.limits.Remove('MaxSystemRamMiB');$settings.schema=2
  Write-Rdna2Settings $File $settings
 }
 if($settings.schema -ne 2 -or !($settings.models -is [Collections.IDictionary])){throw 'Invalid settings file. Rename it to reset local configuration.'}
 Test-Rdna2Limits $settings.limits|Out-Null
 if([string]$settings.GpuIndex -notmatch '^\d{1,2}$' -or [int]$settings.Port -lt 1024 -or [int]$settings.Port -gt 65535){throw 'Invalid saved GPU index or port.'}
 return $settings
}
function Write-Rdna2Settings([string]$File,$Settings) {
 $dir=Split-Path -Parent $File;New-Item -ItemType Directory -Force -Path $dir|Out-Null
 $temp=$File+'.new';[IO.File]::WriteAllBytes($temp,[Text.UTF8Encoding]::new($false).GetBytes(($Settings|ConvertTo-Json -Depth 16)))
 $null=[Text.Encoding]::UTF8.GetString([IO.File]::ReadAllBytes($temp))|ConvertFrom-Json
 if(Test-Path -LiteralPath $File){Copy-Item -LiteralPath $File -Destination ($File+'.previous') -Force}
 Move-Item -LiteralPath $temp -Destination $File -Force
}
function Test-Rdna2Limits($Limits) {
 $max=[double]$Limits.MaxSystemRamBytes;$min=[double]$Limits.MinFreeRamMiB
 if([double]::IsNaN($max) -or [double]::IsNaN($min) -or [double]::IsInfinity($max) -or [double]::IsInfinity($min) -or $max -lt 0 -or $min -lt 0){throw 'RAM limits must be finite and >= 0 (0 = unlocked/disabled).'}
 return $true
}
function Test-Rdna2Budget([double]$FreeMiB,[double]$AggregateMiB,$Limits,[double]$CommitHeadroomMiB=[double]::PositiveInfinity) {
 Test-Rdna2Limits $Limits|Out-Null
 if([double]::IsNaN($FreeMiB) -or [double]::IsNaN($AggregateMiB) -or [double]::IsInfinity($FreeMiB) -or [double]::IsInfinity($AggregateMiB) -or $FreeMiB -lt 0 -or $AggregateMiB -lt 0){return 'Resource telemetry unavailable'}
 if([double]::IsNaN($CommitHeadroomMiB) -or $CommitHeadroomMiB -lt 192){return 'System commit headroom below 192 MiB'}
 if([double]$Limits.MinFreeRamMiB -gt 0 -and $FreeMiB -lt [double]$Limits.MinFreeRamMiB){return 'Free system RAM reserve reached'}
 if([double]$Limits.MaxSystemRamBytes -gt 0 -and ($AggregateMiB*1MB) -gt [double]$Limits.MaxSystemRamBytes){return 'System RAM usage limit reached'}
 return ''
}
function Test-Rdna2File([string]$File,[string]$Expected,[switch]$Template) {
 if([string]::IsNullOrWhiteSpace($File) -or $File.IndexOfAny([char[]]"`r`n`0") -ge 0 -or !(Test-Path -LiteralPath $File -PathType Leaf)){throw "File is missing: $Expected"}
 if($Template){if((Get-Item -LiteralPath $File).Length -gt 1MB){throw 'The Jinja template exceeds the size limit.'};return $true}
 if(![string]::Equals([IO.Path]::GetFileName($File),$Expected,[StringComparison]::OrdinalIgnoreCase)){throw "This preset expects the filename: $Expected"}
 $stream=[IO.File]::Open($File,[IO.FileMode]::Open,[IO.FileAccess]::Read,[IO.FileShare]::ReadWrite)
 try{$bytes=New-Object byte[] 4;if($stream.Length -lt 24 -or $stream.Read($bytes,0,4) -ne 4 -or [Text.Encoding]::ASCII.GetString($bytes) -ne 'GGUF'){throw "Not a valid GGUF header: $Expected"}}finally{$stream.Dispose()}
 return $true
}
function Get-Rdna2GgufMetadata([string]$Path) {
 if([string]::IsNullOrWhiteSpace($Path) -or $Path.IndexOfAny([char[]]"`r`n`0") -ge 0){throw 'A valid GGUF file path is required.'}
 $full=[IO.Path]::GetFullPath($Path)
 if(!(Test-Path -LiteralPath $full -PathType Leaf)){throw "GGUF file is missing: $Path"}
 $stream=$null
 try{
  $stream=[IO.File]::Open($full,[IO.FileMode]::Open,[IO.FileAccess]::Read,[IO.FileShare]::ReadWrite)
  if($stream.Length -lt 24){throw "Not a GGUF file (shorter than a header): $Path"}
  $limit=[int][math]::Min([long]$stream.Length,[long]64MB)
  $buffer=New-Object byte[] $limit;$read=0
  while($read -lt $limit){$count=$stream.Read($buffer,$read,$limit-$read);if($count -le 0){break};$read+=$count}
  if($read -ne $limit){throw "The GGUF header could not be read: $Path"}
 }finally{if($null -ne $stream){$stream.Dispose()}}
 $offset=0
 function Bound([int]$At,[long]$Count){if($Count -lt 0 -or $At -gt $limit-$Count){throw "The GGUF header is truncated or exceeds 64 MiB: $Path"}}
 function Width([uint32]$Type){if($Type -in @(0,1,7)){return 1};if($Type -in @(2,3)){return 2};if($Type -in @(4,5,6)){return 4};return 8}
 function Scalar([uint32]$Type,[int]$At){
  if($Type -eq 0){return [long]$buffer[$At]}
  if($Type -eq 1){$value=[int]$buffer[$At];if($value -ge 128){$value-=256};return [long]$value}
  if($Type -eq 2){return [long][BitConverter]::ToUInt16($buffer,$At)}
  if($Type -eq 3){$value=[int][BitConverter]::ToUInt16($buffer,$At);if($value -ge 32768){$value-=65536};return [long]$value}
  if($Type -eq 4){return [long][BitConverter]::ToUInt32($buffer,$At)}
  if($Type -eq 5){$value=[long][BitConverter]::ToUInt32($buffer,$At);if($value -ge 2147483648){$value-=4294967296};return $value}
  if($Type -eq 6){return [double][BitConverter]::ToSingle($buffer,$At)}
  if($Type -eq 7){return ($buffer[$At] -ne 0)}
  if($Type -eq 10){return [uint64][BitConverter]::ToUInt64($buffer,$At)}
  if($Type -eq 11){return [long][BitConverter]::ToInt64($buffer,$At)}
  return [double][BitConverter]::ToDouble($buffer,$At)
 }
 function Skip-Value([uint32]$Type,[int]$Depth,[int]$At){
  if($Depth -gt 8){throw "GGUF metadata nesting is too deep: $Path"}
  if($Type -le 7 -or ($Type -ge 10 -and $Type -le 12)){$width=Width $Type;Bound $At $width;return $At+$width}
  if($Type -eq 8){Bound $At 8;$size=[BitConverter]::ToUInt64($buffer,$At);if($size -gt [long]$limit){throw "The GGUF header is truncated or exceeds 64 MiB: $Path"};Bound ($At+8) ([long]$size);return $At+8+[int]$size}
  if($Type -ne 9){throw "Unknown GGUF metadata type ${Type}: $Path"}
  Bound $At 12;$element=[BitConverter]::ToUInt32($buffer,$At);$count=[BitConverter]::ToUInt64($buffer,$At+4);$At+=12
  if($count -gt 10000000){throw "GGUF metadata array is too large: $Path"}
  $width=if($element -le 7 -or ($element -ge 10 -and $element -le 12)){Width $element}else{0}
  if($width -gt 0){$bytes=[long]$count*$width;Bound $At $bytes;return $At+[int]$bytes}
  if($element -eq 8){for([uint64]$index=0;$index -lt $count;$index++){if($At -gt $limit-8){throw "The GGUF header is truncated or exceeds 64 MiB: $Path"};$size=[BitConverter]::ToUInt64($buffer,$At);$At+=8;if($size -gt [long]$limit-$At){throw "The GGUF header is truncated or exceeds 64 MiB: $Path"};$At+=[int]$size};return $At}
  for([uint64]$index=0;$index -lt $count;$index++){$At=Skip-Value $element ($Depth+1) $At}
  return $At
 }
 Bound $offset 4
 if([Text.Encoding]::ASCII.GetString($buffer,0,4) -ne 'GGUF'){throw "Not a GGUF file (missing GGUF magic): $Path"}
 $offset=4;Bound $offset 4;$version=[BitConverter]::ToUInt32($buffer,$offset);$offset+=4
 if($version -notin @(2,3)){throw "Unsupported GGUF version $version (expected 2 or 3): $Path"}
 Bound $offset 16;$tensorCount=[BitConverter]::ToUInt64($buffer,$offset);$metadataCount=[BitConverter]::ToUInt64($buffer,$offset+8);$offset+=16
 if($tensorCount -gt 1000000 -or $metadataCount -gt 1000000){throw "Invalid GGUF item counts: $Path"}
 $raw=@{}
 for([uint64]$entry=0;$entry -lt $metadataCount;$entry++){
  Bound $offset 8;$size=[BitConverter]::ToUInt64($buffer,$offset);$offset+=8
  if($size -gt [long]16MB){throw "Invalid GGUF metadata key length: $Path"};Bound $offset ([long]$size)
  $key=[Text.Encoding]::UTF8.GetString($buffer,$offset,[int]$size);$offset+=[int]$size
  if([string]::IsNullOrEmpty($key)){throw "Empty GGUF metadata key: $Path"}
  Bound $offset 4;$type=[BitConverter]::ToUInt32($buffer,$offset);$offset+=4
  $wanted=($key -in @('general.architecture','general.name','clip.has_vision_encoder','tokenizer.chat_template')) -or ($key -match '\.(context_length|block_count|embedding_length|attention\.head_count|attention\.head_count_kv)$')
  if(!$wanted){$offset=Skip-Value $type 0 $offset;continue}
  if($type -eq 8){Bound $offset 8;$size=[BitConverter]::ToUInt64($buffer,$offset);$offset+=8;if($size -gt [long]16MB){throw "Invalid GGUF string length: $Path"};Bound $offset ([long]$size);$raw[$key]=[Text.Encoding]::UTF8.GetString($buffer,$offset,[int]$size);$offset+=[int]$size;continue}
  if($type -eq 9){
   Bound $offset 12;$element=[BitConverter]::ToUInt32($buffer,$offset);$count=[BitConverter]::ToUInt64($buffer,$offset+4);$offset+=12
   if($count -gt 10000000){throw "GGUF metadata array is too large: $Path"}
   $first=$null;$width=if($element -le 7 -or ($element -ge 10 -and $element -le 12)){Width $element}else{0}
   if($width -gt 0){$bytes=[long]$count*$width;Bound $offset $bytes;if($count -gt 0){$first=Scalar $element $offset};$offset+=[int]$bytes}
   elseif($element -eq 8){for([uint64]$index=0;$index -lt $count;$index++){if($offset -gt $limit-8){throw "The GGUF header is truncated or exceeds 64 MiB: $Path"};$strSize=[BitConverter]::ToUInt64($buffer,$offset);$offset+=8;if($strSize -gt [long]$limit-$offset){throw "The GGUF header is truncated or exceeds 64 MiB: $Path"};if($index -eq 0){$first=[Text.Encoding]::UTF8.GetString($buffer,$offset,[int]$strSize)};$offset+=[int]$strSize}}
   else{for([uint64]$index=0;$index -lt $count;$index++){$offset=Skip-Value $element 1 $offset}}
   $raw[$key]=$first;continue
  }
  Bound $offset (Width $type);$raw[$key]=Scalar $type $offset;$offset+=Width $type
 }
 $architecture=[string]$raw['general.architecture']
 if([string]::IsNullOrWhiteSpace($architecture)){throw "The GGUF header does not declare general.architecture: $Path"}
 function Get-MetaNumber([string]$Key){if(!$raw.ContainsKey($Key)){return [long]0};try{return [long]$raw[$Key]}catch{return [long]0}}
 function Get-MetaText([string]$Key){if(!$raw.ContainsKey($Key)){return ''};return [string]$raw[$Key]}
 $vision=($architecture -in @('clip','mtmd')) -or ($raw.ContainsKey('clip.has_vision_encoder') -and $raw['clip.has_vision_encoder'] -eq $true)
 return [pscustomobject]@{path=$full;version=[int]$version;tensor_count=[long]$tensorCount;metadata_count=[long]$metadataCount;architecture=$architecture;name=(Get-MetaText 'general.name');context_length=(Get-MetaNumber ($architecture+'.context_length'));block_count=(Get-MetaNumber ($architecture+'.block_count'));embedding_length=(Get-MetaNumber ($architecture+'.embedding_length'));head_count=(Get-MetaNumber ($architecture+'.attention.head_count'));head_count_kv=(Get-MetaNumber ($architecture+'.attention.head_count_kv'));vision=$vision;has_chat_template=$raw.ContainsKey('tokenizer.chat_template')}
}
function Test-Rdna2PresetValue($Object,[string]$Name) {
 if($null -eq $Object){return $false}
 if($Object -is [Collections.IDictionary]){return $Object.Contains($Name)}
 return $null -ne $Object.PSObject.Properties[$Name]
}
function Test-Rdna2ModelPaths($Preset,$Paths) {
 $isCustom=[bool](Get-Rdna2CacheValue $Preset 'custom' $false)
 if($isCustom){$model=[string](Get-Rdna2CacheValue $Paths 'model' '');Test-Rdna2File $model ([IO.Path]::GetFileName($model))|Out-Null}else{Test-Rdna2File $Paths.model $Preset.model_id|Out-Null}
 if(Test-Rdna2PresetValue $Preset.ini 'mmproj'){$expected=[IO.Path]::GetFileName(([string]$Preset.ini.mmproj).Replace('/','\'));Test-Rdna2File $Paths.projector $expected|Out-Null}
 if($Preset.ini.PSObject.Properties.Name -contains 'chat-template-file'){Test-Rdna2File $Paths.template 'GLM OpenAI-tools Jinja template' -Template|Out-Null}
 if($Preset.ini.PSObject.Properties.Name -contains 'ple'){$expected=([string]$Preset.ini.ple).Substring(13);Test-Rdna2File $Paths.ple $expected|Out-Null}
 if(Test-Rdna2PresetValue $Preset.ini 'spec-draft-model'){$expected=[IO.Path]::GetFileName(([string]$Preset.ini.'spec-draft-model').Replace('/','\'));Test-Rdna2File (Get-Rdna2CacheValue $Paths 'draft' '') $expected|Out-Null}
 return $true
}
function Select-Rdna2File([string]$Title,[string]$Expected,[switch]$Template,[switch]$ConsoleOnly) {
 if(!$ConsoleOnly){try{Add-Type -AssemblyName System.Windows.Forms;$dialog=New-Object Windows.Forms.OpenFileDialog;$dialog.Title=$Title;$dialog.FileName=$Expected;$dialog.Filter=$(if($Template){'Jinja templates|*.jinja;*.j2;*.txt|All files|*.*'}else{'GGUF files|*.gguf|All files|*.*'});$dialog.CheckFileExists=$true;if($dialog.ShowDialog() -eq 'OK'){return $dialog.FileName};return $null}catch{Write-Host 'File picker unavailable. Use a file or folder path below.'}}
 while($true){$value=(Read-Host "$Title - enter a full file path, folder to browse, or blank to cancel").Trim('"');if(!$value){return $null};if(Test-Path -LiteralPath $value -PathType Container){$files=@(Get-ChildItem -LiteralPath $value -File|Where-Object{if($Template){$_.Extension -in @('.jinja','.j2','.txt')}else{$_.Extension -eq '.gguf'}});for($i=0;$i -lt $files.Count;$i++){Write-Host "[$($i+1)] $($files[$i].Name)"};$pick=Read-Host 'File number';$number=0;if([int]::TryParse($pick,[ref]$number) -and $number -gt 0 -and $number -le $files.Count){return $files[$number-1].FullName}}elseif(Test-Path -LiteralPath $value -PathType Leaf){return [IO.Path]::GetFullPath($value)}else{Write-Host 'That file or folder does not exist.'}}
}
function Set-Rdna2ModelPaths($Preset,$Settings,[switch]$ConsoleOnly,[switch]$Replace) {
 $id=$Preset.model_id;$paths=@{model='';projector='';template='';ple=''};$isCustom=[bool](Get-Rdna2CacheValue $Preset 'custom' $false)
 if(!$Replace){$known=Resolve-Rdna2KnownPaths $Preset $Settings;if($null -ne $known){$Settings.models[$id]=$known;return $known}}
 if(!$Replace -and $Settings.models.ContainsKey($id)){$paths=$Settings.models[$id]}
 $needed=@(@{key='model';expected=$id;title='Choose model GGUF';template=$false})
 if(Test-Rdna2PresetValue $Preset.ini 'mmproj'){$needed+=@{key='projector';expected=[IO.Path]::GetFileName(([string]$Preset.ini.mmproj).Replace('/','\'));title='Choose the matching vision projector';template=$false}}
 if(Test-Rdna2PresetValue $Preset.ini 'chat-template-file'){$needed+=@{key='template';expected='glm4-openai-tools.jinja';title='Choose the compatible GLM OpenAI-tools Jinja template';template=$true}}
 if(Test-Rdna2PresetValue $Preset.ini 'ple'){$needed+=@{key='ple';expected=([string]$Preset.ini.ple).Substring(13);title='Choose the matching PLE tensor companion';template=$false}}
 foreach($item in $needed){
  $expected=$item.expected
  if($item.key -eq 'model' -and $isCustom -and $paths.model){$expected=[IO.Path]::GetFileName([string]$paths.model)}
  $ok=$false;try{Test-Rdna2File $paths[$item.key] $expected -Template:$item.template|Out-Null;$ok=$true}catch{}
  if(!$ok){Write-Host $expected;$chosen=Select-Rdna2File $item.title $expected -Template:$item.template -ConsoleOnly:$ConsoleOnly;if(!$chosen){throw 'Selection cancelled. Saved configuration was not changed.'};$paths[$item.key]=$chosen;if($item.key -eq 'model' -and $isCustom){$expected=[IO.Path]::GetFileName($chosen)};Test-Rdna2File $chosen $expected -Template:$item.template|Out-Null}
 }
 Test-Rdna2ModelPaths $Preset $paths|Out-Null;$Settings.models[$id]=$paths;return $paths
}
function Test-Rdna2CustomPreset($Preset) {
 # Custom-preset validation with ranges grounded in this fork's server
 # argument acceptance (common/arg.cpp, common/speculative.cpp). Catalog
 # presets keep their strict release locks in Get-Rdna2Presets; only custom
 # (user-created) presets use these ranges. Bounds are engine-true only:
 # sampler penalties throw in common_sampler_init on non-finite values
 # (repeat also <= 0); top_p/min_p out-of-range merely disable sampling;
 # np>=1 flows to --parallel unchanged (the router policy derives SSD
 # identity per worker, so multi-slot customs launch normally).
 $ini=Get-Rdna2CacheValue $Preset 'ini' $null;$request=Get-Rdna2CacheValue $Preset 'request' $null
 if($null -eq $ini -or $null -eq $request){throw 'Custom model preset is incomplete: native settings or request settings are missing.'}
 $id=[string](Get-Rdna2CacheValue $Preset 'model_id' '')
 if(!(Test-Rdna2CacheModelId $id) -or $id -notmatch '(?i)\.gguf$'){throw "Custom model preset has an invalid model ID: $id"}
 $cacheTypes=@('f32','f16','bf16','f8_e4m3','q8_0','q4_0','q4_1','iq4_nl','q5_0','q5_1','q6_0','q6_1','q3_0','q3_1','q2_0','q2_1','kvarn2','kvarn3','kvarn4','kvarn5','kvarn6','kvarn8')
 $loadModes=@('auto','none','mmap','mlock','mmap+mlock','dio')
 $specTypes=@('none','draft-simple','draft-eagle3','draft-mtp','draft-dflash','draft-dspark','draft-dflash2','draft-lilicorr','ngram-simple','ngram-map-k','ngram-map-k4v','ngram-mod','ngram-cache','grammar-forced','archive-suffix','replay-memo','sssd','bitplane','jacobi','goose','knapspec')
 $draftModelTypes=@('draft-simple','draft-eagle3','draft-mtp','draft-dflash','draft-dspark','draft-dflash2','draft-lilicorr')
 $toInvariantFloatText={param($value) if($value -is [double] -or $value -is [float] -or $value -is [decimal]){return [Convert]::ToString($value,[Globalization.CultureInfo]::InvariantCulture)};return [string]$value}
 $intValue={param($name,$minimum,$maximum=[long]::MaxValue) $raw=[string](Get-Rdna2CacheValue $ini $name '');$parsed=0L;if(![long]::TryParse($raw,[ref]$parsed) -or $parsed -lt $minimum -or $parsed -gt $maximum){throw "Custom model preset has an unsupported $name value: $raw (expected $minimum..$maximum)"};return $parsed}
 $floatValue={param($value,$name,$minimum,$maximum) $text=& $toInvariantFloatText $value;$parsed=0.0;if(![double]::TryParse($text,[Globalization.NumberStyles]::Float,[Globalization.CultureInfo]::InvariantCulture,[ref]$parsed) -or [double]::IsNaN($parsed) -or [double]::IsInfinity($parsed) -or $parsed -lt $minimum -or $parsed -gt $maximum){throw "Custom model preset has an unsupported $name value: $text (expected finite $minimum..$maximum)"};return $parsed}
 foreach($name in @('cache-type-k','cache-type-v')){if([string](Get-Rdna2CacheValue $ini $name '') -notin $cacheTypes){throw "Custom model preset has an unsupported $name value: $(Get-Rdna2CacheValue $ini $name '')"}}
 if([string](Get-Rdna2CacheValue $ini 'load-mode' '') -notin $loadModes){throw "Custom model preset has an unsupported load-mode value: $(Get-Rdna2CacheValue $ini 'load-mode' '')"}
 if([string](Get-Rdna2CacheValue $ini 'flash-attn' '') -notin @('on','off','auto')){throw "Custom model preset has an unsupported flash-attn value: $(Get-Rdna2CacheValue $ini 'flash-attn' '')"}
 if([string](Get-Rdna2CacheValue $ini 'kv-unified' '') -notin @('true','false')){throw "Custom model preset has an unsupported kv-unified value: $(Get-Rdna2CacheValue $ini 'kv-unified' '')"}
 if((Test-Rdna2PresetValue $ini 'jinja') -and ([string](Get-Rdna2CacheValue $ini 'jinja' '')) -ne 'true'){throw 'Custom model preset jinja must be true (the launcher always passes --jinja).'}
 $specVal=[string](Get-Rdna2CacheValue $ini 'spec-type' 'none')
 if($specVal -notin $specTypes){throw "Custom model preset has an unsupported spec-type value: $specVal"}
 if((Test-Rdna2PresetValue $ini 'spec-draft-model') -and ([string](Get-Rdna2CacheValue $ini 'spec-draft-model' '')) -notmatch '^@DRAFT_ROOT@/[^/\\,\x00-\x1f]+$'){throw 'Custom model draft placeholder is invalid.'}
 if($specVal -in $draftModelTypes -and [string](Get-Rdna2CacheValue $ini 'spec-draft-model' '') -notmatch '^@DRAFT_ROOT@/[^/\\,\x00-\x1f]+$'){throw 'Custom model preset needs a draft model (@DRAFT_ROOT@/<file>) for this spec-type.'}
 if(Test-Rdna2PresetValue $ini 'spec-draft-n-max'){[void](& $intValue 'spec-draft-n-max' 0)}
 if(Test-Rdna2PresetValue $ini 'spec-draft-n-min'){[void](& $intValue 'spec-draft-n-min' ([long]::MinValue))}
 if(Test-Rdna2PresetValue $ini 'spec-draft-n-ubatch'){[void](& $intValue 'spec-draft-n-ubatch' 0)}
 if(Test-Rdna2PresetValue $ini 'spec-draft-ngl'){$draftNgl=[string](Get-Rdna2CacheValue $ini 'spec-draft-ngl' '');$draftNglParsed=0L;if($draftNgl -notin @('auto','all') -and ![long]::TryParse($draftNgl,[ref]$draftNglParsed)){throw "Custom model preset has an unsupported spec-draft-ngl value: $draftNgl (expected auto, all or an integer)"}}
 if(Test-Rdna2PresetValue $ini 'spec-draft-threads'){[void](& $intValue 'spec-draft-threads' ([long]::MinValue))}
 if(Test-Rdna2PresetValue $ini 'spec-draft-threads-batch'){[void](& $intValue 'spec-draft-threads-batch' ([long]::MinValue))}
 foreach($draftCacheName in @('spec-draft-type-k','spec-draft-type-v')){if((Test-Rdna2PresetValue $ini $draftCacheName) -and ([string](Get-Rdna2CacheValue $ini $draftCacheName '')) -notin $cacheTypes){throw "Custom model preset has an unsupported $draftCacheName value: $(Get-Rdna2CacheValue $ini $draftCacheName '')"}}
 if(Test-Rdna2PresetValue $ini 'spec-draft-p-min'){[void](& $floatValue (Get-Rdna2CacheValue $ini 'spec-draft-p-min' '') 'spec-draft-p-min' ([double]::MinValue) ([double]::MaxValue))}
 if(Test-Rdna2PresetValue $ini 'spec-draft-p-split'){[void](& $floatValue (Get-Rdna2CacheValue $ini 'spec-draft-p-split' '') 'spec-draft-p-split' ([double]::MinValue) ([double]::MaxValue))}
 if((Test-Rdna2PresetValue $ini 'spec-draft-sampling') -and ([string](Get-Rdna2CacheValue $ini 'spec-draft-sampling' '')) -notin @('greedy','probabilistic')){throw 'Custom model preset has an unsupported spec-draft-sampling value.'}
 if((Test-Rdna2PresetValue $ini 'spec-draft-backend-sampling') -and ([string](Get-Rdna2CacheValue $ini 'spec-draft-backend-sampling' '')) -notin @('true','false')){throw 'Custom model preset has an unsupported spec-draft-backend-sampling value.'}
 if((Test-Rdna2PresetValue $ini 'spec-draft-device') -and ([string](Get-Rdna2CacheValue $ini 'spec-draft-device' '')) -notmatch '^[A-Za-z0-9_,.\-]+$'){throw 'Custom model preset has an unsupported spec-draft-device value.'}
 if(Test-Rdna2PresetValue $ini 'spec-ngram-mod-n-min'){[void](& $intValue 'spec-ngram-mod-n-min' 0 1024)}
 if(Test-Rdna2PresetValue $ini 'spec-ngram-mod-n-max'){[void](& $intValue 'spec-ngram-mod-n-max' 0 1024)}
 if(Test-Rdna2PresetValue $ini 'spec-ngram-mod-n-match'){[void](& $intValue 'spec-ngram-mod-n-match' 1 1024)}
 if(Test-Rdna2PresetValue $ini 'spec-grammar-forced-n-max'){[void](& $intValue 'spec-grammar-forced-n-max' 1 1024)}
 [void](& $intValue 'threads' 1);[void](& $intValue 'threads-batch' 1);[void](& $intValue 'b' 1);[void](& $intValue 'ub' 1)
 [void](& $intValue 'ctx-checkpoints' 0);[void](& $intValue 'checkpoint-min-step' 1);[void](& $intValue 'n-predict' -1)
 if(Test-Rdna2PresetValue $ini 'n-gpu-layers'){[void](& $intValue 'n-gpu-layers' 0)}
 if(Test-Rdna2PresetValue $ini 'np'){[void](& $intValue 'np' 1)}
 if(Test-Rdna2PresetValue $ini 'kv-tail-tokens'){[void](& $intValue 'kv-tail-tokens' 0)}
 if(Test-Rdna2PresetValue $ini 'image-max-tokens'){[void](& $intValue 'image-max-tokens' 0)}
 if((Test-Rdna2PresetValue $ini 'lazy-mode') -and ([string](Get-Rdna2CacheValue $ini 'lazy-mode' '')) -notin @('on','auto','off')){throw 'Custom model preset has an unsupported lazy-mode value.'}
 $iniTemp=& $floatValue (Get-Rdna2CacheValue $ini 'temp' '') 'temp' 0 ([double]::MaxValue)
 $reqTempRaw=Get-Rdna2CacheValue $request 'temperature' $null
 if($null -eq $reqTempRaw){throw 'Custom model preset request temperature is missing.'}
 $reqTemp=& $floatValue $reqTempRaw 'request.temperature' 0 ([double]::MaxValue)
 if([math]::Abs($iniTemp-$reqTemp) -gt 1e-9){throw "Custom model preset temp ($iniTemp) must equal request temperature ($reqTemp)."}
 $nativeContext=[long](Get-Rdna2CacheValue $Preset 'native_context_length' 0)
 if($nativeContext -lt 1){throw 'Custom model preset does not record its native context length.'}
 $context=& $intValue 'c' 1
 if($context -gt $nativeContext){throw "Custom model context ($context) exceeds the native context ($nativeContext)."}
 if($context -gt 750000){throw "Custom model context is outside the supported range: $context"}
 if(!(Test-Rdna2PresetValue $ini 'model')){throw 'Custom model preset has no model placeholder.'}
 $modelPlaceholder=[string](Get-Rdna2CacheValue $ini 'model' '')
 if($modelPlaceholder -notmatch '^@MODEL_ROOT@/[^/\\,\x00-\x1f]+$'){throw 'Custom model placeholder is invalid.'}
 if([IO.Path]::GetFileName($modelPlaceholder.Replace('/','\')) -cne [IO.Path]::GetFileName($id)){throw 'Custom model placeholder must name the preset model file.'}
 if(Test-Rdna2PresetValue $ini 'mmproj'){
  if([string](Get-Rdna2CacheValue $ini 'mmproj' '') -notmatch '^@PROJECTOR_ROOT@/[^/\\,\x00-\x1f]+$'){throw 'Custom model projector placeholder is invalid.'}
  if(![bool](Get-Rdna2CacheValue $Preset 'vision' $false)){throw 'Custom model preset has a projector but vision is disabled.'}
 }
 if(Test-Rdna2PresetValue $ini 'ple'){
  if([string](Get-Rdna2CacheValue $ini 'ple' '') -notmatch '^@MODEL_ROOT@/[^/\\,\x00-\x1f]+$'){throw 'Custom model PLE placeholder is invalid.'}
  if([string](Get-Rdna2CacheValue $ini 'lazy-mode' '') -ne 'on'){throw 'Custom model PLE companion requires lazy-mode on.'}
 }
 $reqInt={param($name,$minimum,$maximum=[long]::MaxValue) $raw=Get-Rdna2CacheValue $request $name $null;$parsed=0L;if($null -eq $raw -or ![long]::TryParse((& $toInvariantFloatText $raw),[ref]$parsed) -or $parsed -lt $minimum -or $parsed -gt $maximum){throw "Custom model preset has an unsupported request.$name value: $raw (expected $minimum..$maximum)"};return $parsed}
 $reqFloat={param($name,$minimum,$maximum) $raw=Get-Rdna2CacheValue $request $name $null;if($null -eq $raw){throw "Custom model preset request.$name is missing."};return (& $floatValue $raw "request.$name" $minimum $maximum)}
 [void](& $reqInt 'max_tokens' 0);[void](& $reqFloat 'top_p' ([double]::MinValue) ([double]::MaxValue));[void](& $reqInt 'top_k' 0);[void](& $reqFloat 'min_p' ([double]::MinValue) ([double]::MaxValue))
 $repeatPenalty=& $reqFloat 'repeat_penalty' 0 ([double]::MaxValue);if($repeatPenalty -le 0){throw 'Custom model preset request.repeat_penalty must be finite and greater than 0.'}
 [void](& $reqFloat 'presence_penalty' ([double]::MinValue) ([double]::MaxValue));[void](& $reqFloat 'frequency_penalty' ([double]::MinValue) ([double]::MaxValue))
 $parallelRaw=Get-Rdna2CacheValue $request 'parallel_tool_calls' $null
 if($null -eq $parallelRaw -or $parallelRaw -isnot [bool]){throw 'Custom model preset request.parallel_tool_calls must be true or false.'}
 if([string](Get-Rdna2CacheValue $request 'tool_choice' '') -notin @('auto','none','required')){throw 'Custom model preset has an unsupported request.tool_choice value.'}
 if(Test-Rdna2PresetValue $request 'reasoning_effort'){$effort=[string](Get-Rdna2CacheValue $request 'reasoning_effort' '');if($effort.Length -lt 1 -or $effort.Length -gt 32){throw 'Custom model preset request.reasoning_effort is invalid.'}}
 if(Test-Rdna2PresetValue $request 'chat_template_kwargs'){$kwargs=Get-Rdna2CacheValue $request 'chat_template_kwargs' $null;if($null -eq $kwargs -or $kwargs -is [string] -or $kwargs -is [array]){throw 'Custom model preset request.chat_template_kwargs must be an object.'}}
 if(Test-Rdna2PresetValue $Preset 'preserve_historical_reasoning'){$preserveRaw=Get-Rdna2CacheValue $Preset 'preserve_historical_reasoning' $null;if($preserveRaw -isnot [bool]){throw 'Custom model preset preserve_historical_reasoning must be true or false.'}}
 return $true
}
function New-Rdna2CustomPreset([string]$ModelPath,$Metadata,[string]$ProjectorPath='') {
 if($null -eq $Metadata){throw 'GGUF metadata is required.'}
 $architecture=[string](Get-Rdna2CacheValue $Metadata 'architecture' '')
 if($architecture -in @('clip','mtmd')){throw "That GGUF is a vision projector (mmproj), not a text model: $ModelPath"}
 $nativeContext=[long](Get-Rdna2CacheValue $Metadata 'context_length' 0)
 if($nativeContext -lt 1){throw "The GGUF does not declare $architecture.context_length; its context cannot be sized safely: $ModelPath"}
 $context=[math]::Min($nativeContext,[long]262144)
 $fileName=[IO.Path]::GetFileName($ModelPath)
 $identity=(Get-Rdna2CacheTextHash ([IO.Path]::GetFullPath($ModelPath).ToLowerInvariant())).Substring(0,12)
 $id='custom/'+$identity+'/'+$fileName
 # 262144 is the largest context the 16 GB profile ships and 99 offloads every
 # layer; the native VRAM preflight refuses a load that does not fit instead of
 # silently lowering these values.
 $ini=[ordered]@{'spec-type'='none';model='@MODEL_ROOT@/'+$fileName;c=[string]$context;b='512';ub='512';'cache-type-k'='q8_0';'cache-type-v'='q8_0';'ctx-checkpoints'='32';'flash-attn'='on';'load-mode'='dio';'n-gpu-layers'='99';np='1';temp='0.4';threads='8';'threads-batch'='8';'checkpoint-min-step'='8192';jinja='true';'kv-unified'='false';'n-predict'='-1'}
 $vision=[bool](Get-Rdna2CacheValue $Metadata 'vision' $false)
 if($ProjectorPath){$ini.mmproj='@PROJECTOR_ROOT@/'+[IO.Path]::GetFileName($ProjectorPath);$vision=$true}
 $request=[ordered]@{max_tokens=32768;temperature=0.4;top_p=0.95;top_k=20;min_p=0;repeat_penalty=1;presence_penalty=0;frequency_penalty=0;parallel_tool_calls=$false;tool_choice='auto'}
 $preset=[pscustomobject]@{model_id=$id;alias=$fileName;request=[pscustomobject]$request;ini=[pscustomobject]$ini;vision=$vision;custom=$true;native_context_length=$nativeContext;context_capped=($context -lt $nativeContext);gguf_architecture=$architecture;gguf_name=[string](Get-Rdna2CacheValue $Metadata 'name' '');has_chat_template=[bool](Get-Rdna2CacheValue $Metadata 'has_chat_template' $false);embedded_vision=[bool](Get-Rdna2CacheValue $Metadata 'vision' $false)}
 Test-Rdna2CustomPreset $preset|Out-Null
 return $preset
}
function Get-Rdna2CustomPresets($Settings) {
 $rows=New-Object Collections.Generic.List[object]
 $models=Get-Rdna2CacheValue $Settings 'models' $null
 if(!($models -is [Collections.IDictionary])){return $rows.ToArray()}
 foreach($key in @($models.Keys|Sort-Object)){
  $entry=$models[$key]
  if(!(Get-Rdna2CacheValue $entry 'custom' $false)){continue}
  try{
   $stored=Get-Rdna2CacheValue $entry 'preset' $null
   if($null -eq $stored){throw 'the saved preset is missing'}
   $saved=$stored|ConvertTo-Json -Depth 16|ConvertFrom-Json
   $preset=[pscustomobject]@{model_id=[string]$key;alias=[string](Get-Rdna2CacheValue $saved 'alias' ([IO.Path]::GetFileName([string]$key)));request=(Get-Rdna2CacheValue $saved 'request' $null);ini=(Get-Rdna2CacheValue $saved 'ini' $null);vision=[bool](Get-Rdna2CacheValue $saved 'vision' $false);custom=$true;native_context_length=[long](Get-Rdna2CacheValue $saved 'native_context_length' 0);context_capped=[bool](Get-Rdna2CacheValue $saved 'context_capped' $false);gguf_architecture=[string](Get-Rdna2CacheValue $saved 'gguf_architecture' '');gguf_name=[string](Get-Rdna2CacheValue $saved 'gguf_name' '');has_chat_template=[bool](Get-Rdna2CacheValue $saved 'has_chat_template' $false);embedded_vision=[bool](Get-Rdna2CacheValue $saved 'embedded_vision' $false)}
   Test-Rdna2CustomPreset $preset|Out-Null
   $rows.Add($preset)
  }catch{Write-Warning "Skipping custom model '$key': $($_.Exception.Message)"}
 }
 return $rows.ToArray()
}
function Get-Rdna2ExistingDataDirectory([string]$Root) {
 # Resolve the per-installation data directory WITHOUT creating anything:
 # preset listing also runs in contexts (tests, --ListPresets) that must
 # not create folders as a side effect. Mirrors Get-Rdna2DataDirectory's
 # candidate order; returns '' when no candidate exists yet.
 $full=[IO.Path]::GetFullPath($Root);$sha=[Security.Cryptography.SHA256]::Create()
 try{$id=([BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($full.ToLowerInvariant())))).Replace('-','').Substring(0,12).ToLowerInvariant()}finally{$sha.Dispose()}
 $candidates=@((Join-Path $full 'user-data'))
 $local=[Environment]::GetFolderPath('LocalApplicationData');if($local){$candidates+=(Join-Path (Join-Path $local 'RDNA2Runtime') $id)}
 $candidates+=(Join-Path (Join-Path ([IO.Path]::GetTempPath()) 'RDNA2Runtime') $id)
 foreach($candidate in $candidates){if(Test-Path -LiteralPath $candidate -PathType Container){return [IO.Path]::GetFullPath($candidate)}}
 return ''
}
function Get-Rdna2CustomPresetStorePath([string]$DataDirectory) {
 if([string]::IsNullOrWhiteSpace($DataDirectory)){return ''}
 return (Join-Path ([IO.Path]::GetFullPath($DataDirectory)) 'custom-presets.json')
}
function Read-Rdna2CustomPresetStore([string]$DataDirectory) {
 # Shared user-preset store: <data>/custom-presets.json, schema 1. The
 # server derives the same directory as the parent of
 # LLAMA_MEMORY_ARCHIVE_DIR, so GUI, launcher and browser editor agree.
 $path=Get-Rdna2CustomPresetStorePath $DataDirectory
 $empty=@{schema=1;presets=@()}
 if(!$path -or !(Test-Path -LiteralPath $path -PathType Leaf)){return $empty}
 try{
  $store=Get-Content -LiteralPath $path -Raw|ConvertFrom-Json
  if([int]$store.schema -ne 1 -or $null -eq $store.presets){throw 'schema is not 1 or presets are missing'}
  return @{schema=1;presets=@($store.presets)}
 }catch{Write-Warning "Custom preset store '$path' is unreadable ($($_.Exception.Message)); ignoring it. Fix or delete the file to silence this.";return $empty}
}
function Write-Rdna2CustomPresetStore([string]$DataDirectory,$Presets) {
 $path=Get-Rdna2CustomPresetStorePath $DataDirectory
 if(!$path){throw 'A writable data directory is required to save custom presets.'}
 New-Item -ItemType Directory -Force -Path (Split-Path -Parent $path)|Out-Null
 $payload=@{schema=1;presets=@($Presets)}
 $temp=$path+'.'+[Guid]::NewGuid().ToString('N')+'.tmp'
 try{
  [IO.File]::WriteAllBytes($temp,([Text.UTF8Encoding]::new($false)).GetBytes(($payload|ConvertTo-Json -Depth 16)))
  $null=[Text.Encoding]::UTF8.GetString([IO.File]::ReadAllBytes($temp))|ConvertFrom-Json
  if([IO.File]::Exists($path)){[IO.File]::Replace($temp,$path,[System.Management.Automation.Language.NullString]::Value)}else{[IO.File]::Move($temp,$path)}
 }finally{if([IO.File]::Exists($temp)){[IO.File]::Delete($temp)}}
 return $path
}
function ConvertTo-Rdna2StorePreset($Entry) {
 $preset=[pscustomobject]@{model_id=[string]$Entry.model_id;alias=[string](Get-Rdna2CacheValue $Entry 'alias' ([string]$Entry.model_id));request=$Entry.request;ini=$Entry.ini;vision=[bool](Get-Rdna2CacheValue $Entry 'vision' $false);custom=$true;native_context_length=[long](Get-Rdna2CacheValue $Entry 'native_context_length' 0);context_capped=[bool](Get-Rdna2CacheValue $Entry 'context_capped' $false);gguf_architecture=[string](Get-Rdna2CacheValue $Entry 'gguf_architecture' '');gguf_name=[string](Get-Rdna2CacheValue $Entry 'gguf_name' '');has_chat_template=[bool](Get-Rdna2CacheValue $Entry 'has_chat_template' $false);embedded_vision=[bool](Get-Rdna2CacheValue $Entry 'embedded_vision' $false)}
 if(Test-Rdna2PresetValue $Entry 'preserve_historical_reasoning'){$preset|Add-Member -NotePropertyName preserve_historical_reasoning -NotePropertyValue ([bool]$Entry.preserve_historical_reasoning)}
 Test-Rdna2CustomPreset $preset|Out-Null
 $storedPaths=Get-Rdna2CacheValue $Entry 'paths' $null
 $paths=@{model='';projector='';template='';ple='';draft=''}
 if($null -ne $storedPaths){foreach($key in @($paths.Keys)){if(Test-Rdna2PresetValue $storedPaths $key){$paths[$key]=[string](Get-Rdna2CacheValue $storedPaths $key '')}}}
 return [pscustomobject]@{Preset=$preset;Paths=$paths}
}
function Get-Rdna2StoreCustomPresets([string]$DataDirectory) {
 $rows=New-Object Collections.Generic.List[object]
 $store=Read-Rdna2CustomPresetStore $DataDirectory
 foreach($entry in @($store.presets)){
  if($null -eq $entry){continue}
  try{$rows.Add((ConvertTo-Rdna2StorePreset $entry).Preset)}catch{Write-Warning "Skipping custom preset '$($entry.model_id)': $($_.Exception.Message)"}
 }
 return $rows.ToArray()
}
function Get-Rdna2StoreCustomPresetPaths([string]$DataDirectory,[string]$ModelId) {
 $store=Read-Rdna2CustomPresetStore $DataDirectory
 foreach($entry in @($store.presets)){
  if([string]$entry.model_id -ceq $ModelId){try{return (ConvertTo-Rdna2StorePreset $entry).Paths}catch{return $null}}
 }
 return $null
}
function Get-Rdna2PresetPaths($Settings,$Preset,[string]$DataDirectory='') {
 # Saved paths come from settings first (legacy mirror), then the shared
 # store (browser/GUI-created presets that were never mirrored).
 $id=[string]$Preset.model_id
 $models=Get-Rdna2CacheValue $Settings 'models' $null
 if(($models -is [Collections.IDictionary]) -and $models.ContainsKey($id)){return $models[$id]}
 if(!$DataDirectory){return $null}
 return (Get-Rdna2StoreCustomPresetPaths $DataDirectory $id)
}
function Resolve-Rdna2KnownPaths($Preset,$Settings,[string]$DataDirectory='') {
 # Paths the runtime already knows: saved paths (settings/store), then the
 # preset's catalog filenames looked up in the model folders. Never prompts.
 # Returns $null when any required file cannot be found.
 $paths=@{model='';projector='';template='';ple='';draft=''}
 $saved=Get-Rdna2PresetPaths $Settings $Preset $DataDirectory
 if($null -ne $saved){foreach($key in @($paths.Keys)){if($saved.ContainsKey($key)){$paths[$key]=[string]$saved[$key]}}}
 $needed=@{model=[string]$Preset.model_id}
 if(Test-Rdna2PresetValue $Preset.ini 'mmproj'){$needed.projector=[IO.Path]::GetFileName(([string]$Preset.ini.mmproj).Replace('/','\'))}
 if(Test-Rdna2PresetValue $Preset.ini 'ple'){$needed.ple=([string]$Preset.ini.ple).Substring(13)}
 if(Test-Rdna2PresetValue $Preset.ini 'chat-template-file'){$needed.template='glm4-openai-tools.jinja'}
 if(Test-Rdna2PresetValue $Preset.ini 'spec-draft-model'){$needed.draft=[IO.Path]::GetFileName(([string]$Preset.ini.'spec-draft-model').Replace('/','\'))}
 $roots=@($env:LLAMA_RUNTIME_MODELS_DIR,'D:\models')|Where-Object{$_}
 foreach($key in $needed.Keys){
  if($paths[$key] -and (Test-Path -LiteralPath $paths[$key] -PathType Leaf)){continue}
  $paths[$key]=''
  foreach($dir in $roots){$candidate=Join-Path $dir $needed[$key];if(Test-Path -LiteralPath $candidate -PathType Leaf){$paths[$key]=[IO.Path]::GetFullPath($candidate);break}}
 }
 try{Test-Rdna2ModelPaths $Preset $paths|Out-Null}catch{return $null}
 return $paths
}
function Save-Rdna2StoreCustomPreset([string]$DataDirectory,$Preset,$Paths) {
 Test-Rdna2CustomPreset $Preset|Out-Null
 $id=[string]$Preset.model_id
 if($id -match '[/\\]' -or [IO.Path]::GetFileName($id) -cne $id){throw "Store custom presets must use a plain GGUF file name as ID: $id"}
 $store=Read-Rdna2CustomPresetStore $DataDirectory
 $entries=@($store.presets|Where-Object{[string]$_.model_id -cne $id})
 $entry=[ordered]@{model_id=$id;alias=[string](Get-Rdna2CacheValue $Preset 'alias' $id);vision=[bool]$Preset.vision;custom=$true;native_context_length=[long]$Preset.native_context_length;context_capped=[bool]$Preset.context_capped;gguf_architecture=[string]$Preset.gguf_architecture;gguf_name=[string]$Preset.gguf_name;has_chat_template=[bool]$Preset.has_chat_template;embedded_vision=[bool]$Preset.embedded_vision;paths=@{model=[string](Get-Rdna2CacheValue $Paths 'model' '');projector=[string](Get-Rdna2CacheValue $Paths 'projector' '');template=[string](Get-Rdna2CacheValue $Paths 'template' '');ple=[string](Get-Rdna2CacheValue $Paths 'ple' '');draft=[string](Get-Rdna2CacheValue $Paths 'draft' '')};ini=$Preset.ini;request=$Preset.request}
 if(Test-Rdna2PresetValue $Preset 'preserve_historical_reasoning'){$entry.preserve_historical_reasoning=[bool]$Preset.preserve_historical_reasoning}
 $entries=@($entries)+@($entry)
 return (Write-Rdna2CustomPresetStore $DataDirectory $entries)
}
function Remove-Rdna2StoreCustomPreset([string]$DataDirectory,[string]$ModelId) {
 $store=Read-Rdna2CustomPresetStore $DataDirectory
 $entries=@($store.presets|Where-Object{[string]$_.model_id -cne $ModelId})
 if($entries.Count -eq @($store.presets).Count){return $false}
 [void](Write-Rdna2CustomPresetStore $DataDirectory $entries)
 return $true
}
function Merge-Rdna2Presets($Catalog,$Custom) {
 # Later sources win on ID collision (case-insensitive), keeping the first
 # slot's position: the caller merges catalog, then legacy settings
 # customs, then shared-store customs, so the store shadows a same-file
 # catalog preset only when the user explicitly saved a custom for it.
 $merged=New-Object Collections.Generic.List[object];$slotById=@{}
 foreach($preset in @($Catalog)+@($Custom)){
  if($null -eq $preset){continue}
  $id=[string](Get-Rdna2CacheValue $preset 'model_id' '')
  if([string]::IsNullOrWhiteSpace($id)){throw 'A model preset has no ID.'}
  $key=$id.ToLowerInvariant()
  if($slotById.ContainsKey($key)){$merged[$slotById[$key]]=$preset}else{$slotById[$key]=$merged.Count;$merged.Add($preset)}
 }
 return $merged.ToArray()
}
function Get-Rdna2PresetList([string]$Root,$Settings,[string]$DataDirectory='') {
 $effectiveData=$DataDirectory
 if(!$effectiveData){$effectiveData=Get-Rdna2ExistingDataDirectory $Root}
 $merged=Merge-Rdna2Presets (Get-Rdna2Presets $Root) (Get-Rdna2CustomPresets $Settings)
 return (Merge-Rdna2Presets $merged (Get-Rdna2StoreCustomPresets $effectiveData))
}
function Get-Rdna2VisionProjectorMetadata([string]$Path) {
 $metadata=Get-Rdna2GgufMetadata $Path
 if(!$metadata.vision){throw "The selected projector is not a vision GGUF (no clip vision encoder): $Path"}
 return $metadata
}
function Select-Rdna2CustomPreset([string]$Root,$Settings,[string]$ConfigFile='',[switch]$ConsoleOnly) {
 $model=Select-Rdna2File 'Choose any model GGUF' 'model.gguf' -ConsoleOnly:$ConsoleOnly
 if(!$model){throw 'Selection cancelled. Saved configuration was not changed.'}
 $metadata=Get-Rdna2GgufMetadata $model
 if($metadata.architecture -in @('clip','mtmd')){throw 'That GGUF is a vision projector (mmproj), not a text model. Choose the text model GGUF; the projector is selected separately.'}
 Write-Host ("GGUF: {0}; architecture {1}; native context {2:N0}" -f [IO.Path]::GetFileName($model),$metadata.architecture,$metadata.context_length)
 $projector=''
 if(!$metadata.vision){
  if((Read-Host 'Attach a separate vision projector (mmproj)? [y/N]') -match '^(?i)y'){
   $projector=Select-Rdna2File 'Choose the matching vision projector (mmproj)' 'mmproj.gguf' -ConsoleOnly:$ConsoleOnly
   if($projector){Get-Rdna2VisionProjectorMetadata $projector|Out-Null}
  }
 }else{Write-Host 'The GGUF contains an embedded vision encoder; no separate projector is required.'}
 if($metadata.has_chat_template){Write-Host 'The GGUF provides a chat template; Jinja will use it.'}
 $preset=New-Rdna2CustomPreset $model $metadata $projector
 $paths=@{model=$model;projector=$projector;template='';ple=''};$paths.custom=$true;$paths.preset=ConvertTo-Rdna2Hashtable $preset
 $Settings.models[$preset.model_id]=$paths
 Test-Rdna2ModelPaths $preset $paths|Out-Null
 Test-Rdna2Limits $Settings.limits|Out-Null
 if($preset.context_capped){Write-Host ("Native context {0:N0} exceeds the 16 GB profile cap; using {1:N0}." -f $preset.native_context_length,[long]$preset.ini.c)}
 if($ConfigFile){Write-Rdna2Settings $ConfigFile $Settings}
 return $preset
}
function ConvertTo-Rdna2Argument([string]$Value) {
 if($Value.IndexOfAny([char[]]"`r`n`0") -ge 0){throw 'Invalid command argument'}
 if($Value -notmatch '[\s"]'){return $Value}
 $escaped=[regex]::Replace($Value,'(\\*)"','$1$1\"');$escaped=[regex]::Replace($escaped,'(\\+)$','$1$1');return '"'+$escaped+'"'
}
function New-Rdna2Arguments($Preset,$Paths,[int]$Port,[string]$WebRoot,[string]$UiConfig,[string]$DataDirectory='',[string]$BindAddress='127.0.0.1',[string]$ApiKey='',[switch]$AllowNoKey) {
 Test-Rdna2ModelPaths $Preset $Paths|Out-Null
 if([string]::IsNullOrWhiteSpace($BindAddress)){$BindAddress='127.0.0.1'}
 if($BindAddress -notin @('127.0.0.1','localhost','::1','[::1]') -and [string]::IsNullOrWhiteSpace($ApiKey) -and !$AllowNoKey){throw 'An API key is required when the server is reachable beyond localhost: pass -ApiKey (or -AllowNoKey on a trusted network).'}
 $preserveReasoning=[bool](Get-Rdna2CacheValue $Preset 'preserve_historical_reasoning' $false)
 if($preserveReasoning){$Paths.template=New-Rdna2ReasoningTemplate -Root $PSScriptRoot -Preset $Preset -Paths $Paths -DataDirectory $DataDirectory}
 if($Port -lt 1024 -or $Port -gt 65535){throw 'Invalid port'}
 $aliases=@{c='ctx-size';b='batch-size';ub='ubatch-size';np='parallel';temp='temp'}
 $values=New-Object Collections.Generic.List[string]
 foreach($property in $Preset.ini.PSObject.Properties){
  $key=$property.Name;$value=[string]$property.Value
  # --jinja is always passed below; a second "--jinja true" is an invalid argument.
  if($key -eq 'jinja'){continue}
  if($key -eq 'model'){$value=$Paths.model}elseif($key -eq 'mmproj'){$value=$Paths.projector}elseif($key -eq 'chat-template-file'){$value=$Paths.template}elseif($key -eq 'ple'){$value=$Paths.ple}elseif($key -eq 'spec-draft-model'){$value=[string](Get-Rdna2CacheValue $Paths 'draft' '')}
  if($aliases.ContainsKey($key)){$key=$aliases[$key]}
  # Boolean ini values are flags, not "--flag true": true adds the flag, false its --no- form.
  if($value -eq 'true'){$values.Add('--'+$key);continue}
  if($value -eq 'false'){$values.Add('--no-'+$key);continue}
  $values.Add('--'+$key);$values.Add($value)
 }
 # A preset that predates the speculative schema defaults to no speculative
 # decoding (--spec-type none); SSSD presets name their own spec-type.
 if($Preset.ini.PSObject.Properties.Name -notcontains 'spec-type'){$values.Add('--spec-type');$values.Add('none')}
 if($preserveReasoning -and !($Preset.ini.PSObject.Properties.Name -contains 'chat-template-file')){$values.Add('--chat-template-file');$values.Add([string]$Paths.template)}
 $alias=[string](Get-Rdna2CacheValue $Preset 'alias' '');if([string]::IsNullOrWhiteSpace($alias)){$alias=[string]$Preset.model_id}
 foreach($value in @('--host',$BindAddress,'--port',[string]$Port,'--alias',$alias,'--jinja','--webui','--path',$WebRoot,'--ui-config-file',$UiConfig)){$values.Add([string]$value)}
 # Native tools and skills are always on: --tools all enables every
 # built-in tool registered by the server; the server always injects the
 # extended runtime manifest (archive/working-state/inspection tools and
 # the skill tools). Tools can run shell commands, so a non-loopback bind
 # without an API key needs the same trusted network acknowledgement as
 # -AllowNoKey.
 $values.Add('--tools');$values.Add('all')
 if([string]::IsNullOrWhiteSpace($ApiKey) -and $BindAddress -notin @('127.0.0.1','localhost','::1','[::1]')){$values.Add('--allow-unauthenticated-tools')}
 if($Preset.ini.PSObject.Properties.Name -notcontains 'n-predict'){$values.Add('--n-predict');$values.Add('-1')}
 if($Preset.ini.PSObject.Properties.Name -notcontains 'image-max-tokens'){$values.Add('--image-max-tokens');$values.Add('512')}
 # The API key is never put on the command line: the caller passes it through
 # the LLAMA_API_KEY environment variable, so it does not show in process
 # listings or in the saved launch arguments.
 return ,$values.ToArray()
}
function New-Rdna2RouterArguments([int]$Port,[string]$PresetIni,[string]$WebRoot,[string]$UiConfig,[string]$BindAddress='127.0.0.1',[string]$ApiKey='',[switch]$AllowNoKey) {
 # Router-mode server arguments: no model is named on the command line; the
 # router loads presets from the INI catalog (see New-Rdna2RouterCatalog).
 # At most one model stays loaded (--models-max 1) so switching presets in
 # the web UI unloads the previous one instead of accumulating VRAM/RAM.
 if([string]::IsNullOrWhiteSpace($BindAddress)){$BindAddress='127.0.0.1'}
 if($BindAddress -notin @('127.0.0.1','localhost','::1','[::1]') -and [string]::IsNullOrWhiteSpace($ApiKey) -and !$AllowNoKey){throw 'An API key is required when the server is reachable beyond localhost: pass -ApiKey (or -AllowNoKey on a trusted network).'}
 if($Port -lt 1024 -or $Port -gt 65535){throw 'Invalid port'}
 if(!(Test-Path -LiteralPath $PresetIni -PathType Leaf)){throw 'Router preset INI is missing.'}
 $values=New-Object Collections.Generic.List[string]
 foreach($value in @('--host',$BindAddress,'--port',[string]$Port,'--models-preset',$PresetIni,'--models-max','1','--models-autoload','--jinja','--webui','--path',$WebRoot,'--ui-config-file',$UiConfig)){$values.Add([string]$value)}
 $values.Add('--tools');$values.Add('all')
 if([string]::IsNullOrWhiteSpace($ApiKey) -and $BindAddress -notin @('127.0.0.1','localhost','::1','[::1]')){$values.Add('--allow-unauthenticated-tools')}
 return ,$values.ToArray()
}
function New-Rdna2UiConfig($Preset) {return @{max_tokens=32768;temperature=[double]$Preset.request.temperature;top_p=0.95;top_k=20;min_p=0;repeat_penalty=1;presence_penalty=0;frequency_penalty=0;customJson='{"parallel_tool_calls":false}';titleGenerationUseLLM=$false}}
function Get-Rdna2FreePort([int]$First,[string]$BindAddress='127.0.0.1') {
 $address=[Net.IPAddress]::Loopback
 if($BindAddress -in @('0.0.0.0','::','[::]')){$address=[Net.IPAddress]::Any}
 elseif($BindAddress -notin @('127.0.0.1','localhost')){try{$address=[Net.IPAddress]::Parse(($BindAddress -replace '[\[\]]',''))}catch{$address=[Net.IPAddress]::Loopback}}
 for($port=$First;$port -le [math]::Min(65535,$First+30);$port++){$listener=$null;try{$listener=New-Object Net.Sockets.TcpListener($address,$port);$listener.Start();return $port}catch{}finally{if($listener){$listener.Stop()}}};throw 'No free port was found.'
}
function Get-Rdna2GpuSystemMiB([int[]]$ProcessIds,$Category) {
 $total=0.0;$instances=$Category.GetInstanceNames()
 foreach($processId in $ProcessIds){foreach($instance in $instances){if($instance -notmatch ('^pid_'+$processId+'_')){continue};$counter=$null;try{$counter=New-Object Diagnostics.PerformanceCounter('GPU Process Memory','Shared Usage',$instance,$true);$total+=$counter.NextValue()/1MB}finally{if($counter){$counter.Dispose()}}}}
 return $total
}
function Start-Rdna2Hud([string]$Root,[string]$ServerUrl,[string]$DataDirectory,[string]$ApiKey='',[int]$ParentProcessId=0,[switch]$Hidden,[switch]$NoTray) {
 $hudScript=Join-Path $Root 'RDNA2.Hud.ps1'
 if(!(Test-Path -LiteralPath $hudScript -PathType Leaf)){return $null}
 $psExe=Join-Path $env:WINDIR 'System32\WindowsPowerShell\v1.0\powershell.exe'
 if(!(Test-Path -LiteralPath $psExe -PathType Leaf)){$psExe=(Get-Process -Id $PID).MainModule.FileName}
 $hudArgs=@('-NoLogo','-NoProfile','-WindowStyle','Hidden','-STA','-ExecutionPolicy','Bypass','-File',$hudScript,'-ServerUrl',$ServerUrl,'-DataDirectory',$DataDirectory)
 if($ParentProcessId -gt 0){$hudArgs+=@('-ParentPid',[string]$ParentProcessId)}
 # The tray icon always starts with the runtime; -Hidden only hides the bubble.
 if($Hidden){$hudArgs+=@('-Hidden')}
 if($NoTray){$hudArgs+=@('-NoTray')}
 $savedKey=[Environment]::GetEnvironmentVariable('LLAMA_API_KEY','Process')
 try{
  if(![string]::IsNullOrWhiteSpace($ApiKey)){[Environment]::SetEnvironmentVariable('LLAMA_API_KEY',$ApiKey,'Process')}
  $hudProcess=Start-Process -FilePath $psExe -ArgumentList (($hudArgs|ForEach-Object{ConvertTo-Rdna2Argument ([string]$_)}) -join ' ') -WorkingDirectory $Root -WindowStyle Hidden -PassThru
  return $hudProcess
 }catch{Write-Host ("Argus HUD failed to start: "+$_.Exception.Message);return $null}finally{
  [Environment]::SetEnvironmentVariable('LLAMA_API_KEY',$savedKey,'Process')
 }
}
function Stop-Rdna2Hud($HudProcess) {
 if($null -eq $HudProcess){return}
 try{if(!$HudProcess.HasExited){$HudProcess.Kill();$null=$HudProcess.WaitForExit(3000)}}catch{}finally{try{$HudProcess.Dispose()}catch{}}
}
function Start-Rdna2Runtime([string]$Root,$Preset,$Paths,$Settings,[switch]$NoBrowser,[string]$BindAddress='127.0.0.1',[string]$ApiKey='',[switch]$AllowNoKey,[switch]$NoHud,[switch]$HudTrayOff) {
 $exe=Join-Path $Root 'bin\llama-server.exe';if(!(Test-Path -LiteralPath $exe)){throw 'Packaged bin\llama-server.exe is missing. Extract the complete Windows release archive.'}
 $data=Get-Rdna2DataDirectory $Root;$memoryArchive=Get-Rdna2MemoryArchiveDirectory $data;$logs=Join-Path $data 'logs';$tmp=Join-Path $data 'tmp';$webRoot=Join-Path $data 'webui';foreach($dir in @($data,$memoryArchive,$logs,$tmp,$webRoot)){New-Item -ItemType Directory -Force -Path $dir|Out-Null}
 $uiSource=if(Test-Path -LiteralPath (Join-Path $Root 'webui\index.html')){Join-Path $Root 'webui'}else{Join-Path $Root 'webui-legacy'};Copy-Item -Path (Join-Path $uiSource '*') -Destination $webRoot -Recurse -Force
 $env:TEMP=$tmp;$env:TMP=$tmp
 if(!('RDNA2Portable.OwnedJob' -as [type])){Add-Type -Path (Join-Path $Root 'RDNA2.Job.cs')}
 $freeCounter=New-Object Diagnostics.PerformanceCounter('Memory','Available MBytes','',$true)
 $commitCounter=New-Object Diagnostics.PerformanceCounter('Memory','Committed Bytes','',$true)
 $commitLimitCounter=New-Object Diagnostics.PerformanceCounter('Memory','Commit Limit','',$true)
 try{$gpuCategory=New-Object Diagnostics.PerformanceCounterCategory('GPU Process Memory');$null=$gpuCategory.GetInstanceNames()}catch{$freeCounter.Dispose();$commitCounter.Dispose();$commitLimitCounter.Dispose();throw 'GPU Process Memory counters are unavailable. The launcher cannot safely monitor GPU allocations in system RAM. Check the AMD driver and Windows performance counters.'}
 $available=[double]$freeCounter.NextValue();$reason=Test-Rdna2Budget $available 0 $Settings.limits;if($reason){$freeCounter.Dispose();$commitCounter.Dispose();$commitLimitCounter.Dispose();throw "$reason. Close memory-heavy applications before loading a model."}
 $port=Get-Rdna2FreePort ([int]$Settings.Port) $BindAddress;$probeHost=if($BindAddress -in @('0.0.0.0','::','[::]')){'127.0.0.1'}elseif($BindAddress -match ':'){"[$($BindAddress -replace '[\[\]]','')]"}else{$BindAddress};$uri="http://${probeHost}:$port/";$ui=New-Rdna2UiConfig $Preset;$uiFile=Join-Path $data 'ui-config.json';$ui|ConvertTo-Json|Set-Content -LiteralPath $uiFile -Encoding UTF8
 $public=@{model=$Preset.model_id;label=(Get-Rdna2DisplayName $Preset);vision=[bool]$Preset.vision;context=[int]$Preset.ini.c;max_tokens=32768;temperature=[double]$Preset.request.temperature;cacheTypeK=[string]$Preset.ini.'cache-type-k';cacheTypeV=[string]$Preset.ini.'cache-type-v';automaticSSD=$true;systemRamCapGB=[math]::Round([double]$Settings.limits.MaxSystemRamBytes/1e9,2);freeRamFloorGB=[math]::Round([double]$Settings.limits.MinFreeRamMiB*1MB/1e9,2)}
 # Router mode: translate the schema-3 preset catalog plus saved model
 # paths into a router INI in the data directory. Presets whose files are
 # not present are skipped and reported; the selected preset MUST be in
 # the catalog - there is no silent single-model fallback.
 . (Join-Path $Root 'RDNA2.Router.ps1')
 $searchRoots=@($env:LLAMA_RUNTIME_MODELS_DIR,'D:\models')|Where-Object{$_}
 $catalog=New-Rdna2RouterCatalog $Root $Settings $data $searchRoots
 foreach($skip in $catalog.Skipped){Write-Host ('Unavailable preset: '+$skip)}
 if($catalog.ModelIds -notcontains ([string]$Preset.model_id)){throw "Selected preset '$($Preset.model_id)' has no complete local files. Register its files with the launcher/GUI picker first (saved paths), then start it again."}
 $routerIni=Join-Path $data 'router-models.ini'
 Write-Rdna2RouterIni $routerIni $catalog.Text
 Write-Host ("Router catalog: {0} preset(s) available; selected preset '{1}' will auto-load." -f $catalog.ModelIds.Count,$Preset.model_id)
 $argumentsList=New-Rdna2RouterArguments $port $routerIni $webRoot $uiFile $BindAddress $ApiKey -AllowNoKey:$AllowNoKey
 @{executable=$exe;workingDirectory=(Join-Path $Root 'bin');arguments=$argumentsList;apiBase=($uri+'v1');bindAddress=$BindAddress;modelAlias=$Preset.model_id;automaticSSD=$true;memoryArchiveDirectory=$memoryArchive;systemRamCapGB=[math]::Round([double]$Settings.limits.MaxSystemRamBytes/1e9,2);freeRamFloorGB=[math]::Round([double]$Settings.limits.MinFreeRamMiB*1MB/1e9,2)}|ConvertTo-Json -Depth 8|Set-Content -LiteralPath (Join-Path $data 'last-launch-arguments.json') -Encoding UTF8
 $stamp=[DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ');$resourceFile=Join-Path $logs "$stamp-resources.csv";'Time,CPUPercentWholeMachine,NativeResidentMiB,GpuSystemRamMiB,SystemRamAggregateMiB,AvailableMiB,CommitHeadroomMiB,Action'|Set-Content -LiteralPath $resourceFile
 $saved=@{};$environment=Get-Content -LiteralPath (Join-Path $Root 'config\runtime-env.json') -Raw|ConvertFrom-Json
 $changes=@{};foreach($property in $environment.environment.PSObject.Properties){$changes[$property.Name]=[string]$property.Value}
 foreach($entry in [Environment]::GetEnvironmentVariables('Process').Keys){if([string]$entry -like 'LLAMA_ARG_*'){$changes[[string]$entry]=$null}}
 foreach($property in $environment.environment.PSObject.Properties){$changes[$property.Name]=[string]$property.Value}
 $changes.HIP_VISIBLE_DEVICES=[string]$Settings.GpuIndex;$changes.HSA_OVERRIDE_GFX_VERSION=$null;$changes.PATH=(Join-Path $Root 'bin')+';'+$env:PATH
 if(![string]::IsNullOrWhiteSpace($ApiKey)){$changes.LLAMA_API_KEY=$ApiKey}
 $changes.LLAMA_MEMORY_ARCHIVE_DIR=$memoryArchive
 $changes.LLAMA_MEMORY_ARCHIVE_QUOTA_BYTES='0'
 $changes.LLAMA_MEMORY_ARCHIVE_RESERVE_BYTES='0'
 $changes.LLAMA_MEDIA_CACHE_LIMIT_BYTES='0'
 $changes.LLAMA_STORAGE_DISK_FLOOR_BYTES='0'
 if([double]$Settings.limits.MaxSystemRamBytes -gt 0){$changes.LLAMA_RAM_CEILING_BYTES=[string][int64]$Settings.limits.MaxSystemRamBytes}else{$changes.LLAMA_RAM_CEILING_BYTES=$null}
 if([double]$Settings.limits.MinFreeRamMiB -gt 0){$changes.LLAMA_RAM_FLOOR_BYTES=[string][int64]([double]$Settings.limits.MinFreeRamMiB*1MB)}else{$changes.LLAMA_RAM_FLOOR_BYTES=$null}
 $routerCache=Join-Path $data 'router-hf-cache';New-Item -ItemType Directory -Force -Path $routerCache|Out-Null;$changes.LLAMA_CACHE=$routerCache
 $workspace=Get-Rdna2WorkspaceDirectory $data
 $mediaProfilesFile=Join-Path $workspace 'media-profiles.json'
 if(!(Test-Path -LiteralPath $mediaProfilesFile -PathType Leaf)){
  $mediaOut=Join-Path $data 'media-output'
  New-Item -ItemType Directory -Force -Path $mediaOut|Out-Null
  $seedRoots=@()
  $pkgModels=Join-Path $Root 'models'
  if(Test-Path -LiteralPath $pkgModels -PathType Container){$seedRoots+=$pkgModels}
  $seedCfg=@{version=1;worker_path='bin/rdna2-media-worker.exe';audio_worker_path='bin/rdna2-audio-worker.exe';output_root=$mediaOut;model_roots=$seedRoots;profiles=@()}
  $seedJson=$seedCfg|ConvertTo-Json -Depth 6
  [IO.File]::WriteAllText($mediaProfilesFile,$seedJson,(New-Object Text.UTF8Encoding($false)))
 }
 $changes.LLAMA_RUNTIME_WORKSPACE=$workspace
 # Keep the workspace index current: a bounded watcher re-indexes changed files
 # and drops the ones that vanished, so search never returns stale sources.
 $changes.LLAMA_RUNTIME_WATCH_WORKSPACE='1'
 . (Join-Path $Root 'RDNA2.Cache.ps1')
 $cacheEnvironment=@{};foreach($property in $environment.environment.PSObject.Properties){$cacheEnvironment[$property.Name]=$changes[$property.Name]};$cacheEnvironment.HIP_VISIBLE_DEVICES=[string]$Settings.GpuIndex;$cacheEnvironment.HSA_OVERRIDE_GFX_VERSION=''
 $cache=New-Rdna2RouterCachePolicy -Root $Root -DataDirectory $data -ModelIds ([string[]]$catalog.ModelIds)
 if(!$cache.Enabled){$freeCounter.Dispose();$commitCounter.Dispose();$commitLimitCounter.Dispose();throw ('Automatic SSD policy setup failed: '+$cache.Reason)}
 $public|ConvertTo-Json|Set-Content -LiteralPath (Join-Path $webRoot 'launcher-config.json') -Encoding UTF8
 $changes.MSTY_AUTO_SSD_CACHE_POLICY=$cache.PolicyPath;$changes.MSTY_AUTO_SSD_CACHE_DISABLED=$null
 $publicEnvironment=@{};foreach($property in $environment.environment.PSObject.Properties){$publicEnvironment[$property.Name]=$changes[$property.Name]};$publicEnvironment.HIP_VISIBLE_DEVICES=[string]$Settings.GpuIndex;$publicEnvironment.LLAMA_MEMORY_ARCHIVE_DIR=$memoryArchive;$publicEnvironment.LLAMA_MEMORY_ARCHIVE_QUOTA_BYTES='0';$publicEnvironment.LLAMA_MEMORY_ARCHIVE_RESERVE_BYTES='0';$publicEnvironment.LLAMA_MEDIA_CACHE_LIMIT_BYTES='0';$publicEnvironment.LLAMA_STORAGE_DISK_FLOOR_BYTES='0';$publicEnvironment.LLAMA_RUNTIME_WORKSPACE=$workspace;$publicEnvironment.LLAMA_RUNTIME_WATCH_WORKSPACE='1';$publicEnvironment.MSTY_AUTO_SSD_CACHE_POLICY=$cache.PolicyPath;$publicEnvironment.MSTY_AUTO_SSD_CACHE_DISABLED='UNSET';$publicEnvironment.HSA_OVERRIDE_GFX_VERSION='UNSET';$publicEnvironment|ConvertTo-Json|Set-Content -LiteralPath (Join-Path $data 'last-launch-environment.json') -Encoding UTF8
 $job=$null;$process=$null;$hudProcess=$null
 try{
  foreach($key in $changes.Keys){$saved[$key]=[Environment]::GetEnvironmentVariable($key,'Process');[Environment]::SetEnvironmentVariable($key,$changes[$key],'Process')}
  $job=New-Object RDNA2Portable.OwnedJob([uint64]255)
  try{$process=Start-Process -FilePath $exe -ArgumentList (($argumentsList|ForEach-Object{ConvertTo-Rdna2Argument $_}) -join ' ') -WorkingDirectory (Join-Path $Root 'bin') -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $logs "$stamp-server.stdout.log") -RedirectStandardError (Join-Path $logs "$stamp-server.stderr.log");$null=$process.Handle;$process.ProcessorAffinity=[IntPtr]255;$process.PriorityClass='BelowNormal';$job.Assign($process.Handle)}catch{if($process -and !$process.HasExited){$process.Kill()};throw}
  foreach($key in $saved.Keys){[Environment]::SetEnvironmentVariable($key,$saved[$key],'Process')};$saved.Clear()
  Write-Host "Loading $(Get-Rdna2DisplayName $Preset)...";Write-Host 'Automatic SSD cache is ENABLED for eligible prefixes. Models remain local.';Write-Host "SSD cache directory: $($cache.CacheDirectory)";$capTxt=if([double]$Settings.limits.MaxSystemRamBytes -gt 0){'{0:N2} GB' -f ([double]$Settings.limits.MaxSystemRamBytes/1e9)}else{'unlocked'};$floorTxt=if([double]$Settings.limits.MinFreeRamMiB -gt 0){'{0:N2} GB' -f ([double]$Settings.limits.MinFreeRamMiB*1MB/1e9)}else{'unlocked'};Write-Host "Limits: 8 logical CPUs; system RAM cap $capTxt; free minimum $floorTxt.";Write-Host 'Press S to stop the model and return to the preset menu.'
  $watch=[Diagnostics.Stopwatch]::StartNew();$lastSample=0L;$previousCpu=0.0;$previousTime=0.0;$ready=$false;$gpu=0.0;$routerHealthy=$false;$loadRequested=$false;$loadWatch=$null;$loadStatus=''
  while(!$process.HasExited){
   $free=[double]$freeCounter.NextValue();$commitHeadroom=([double]$commitLimitCounter.NextValue()-[double]$commitCounter.NextValue())/1MB;$ids=@($job.ProcessIds());$resident=0.0;$cpu=0.0
   foreach($processId in $ids){$owned=$null;try{$owned=[Diagnostics.Process]::GetProcessById($processId);$owned.Refresh();$resident+=$owned.WorkingSet64/1MB;$cpu+=$owned.TotalProcessorTime.TotalSeconds}catch{}finally{if($owned){$owned.Dispose()}}}
   $launcher=[Diagnostics.Process]::GetCurrentProcess();$resident+=$launcher.WorkingSet64/1MB;$launcher.Dispose()
   if($watch.ElapsedMilliseconds-$lastSample -ge 1000){$gpu=Get-Rdna2GpuSystemMiB $ids $gpuCategory;$now=$watch.Elapsed.TotalSeconds;$cpuPercent=if($now-$previousTime -gt 0){[math]::Max(0,100*($cpu-$previousCpu)/($now-$previousTime)/[Environment]::ProcessorCount)}else{0};$previousCpu=$cpu;$previousTime=$now;$lastSample=$watch.ElapsedMilliseconds
    "$([DateTime]::UtcNow.ToString('o')),$cpuPercent,$resident,$gpu,$($resident+$gpu),$free,$commitHeadroom,"|Add-Content -LiteralPath $resourceFile
    if(!$ready){try{
     $authHeaders=if(![string]::IsNullOrWhiteSpace($ApiKey)){@{'Authorization'='Bearer '+$ApiKey}}else{@{}}
     if(!$routerHealthy){$health=Invoke-WebRequest -Uri ($uri+'health') -UseBasicParsing -TimeoutSec 1;if([int]$health.StatusCode -eq 200){$routerHealthy=$true;Write-Host 'Router is healthy. Loading the selected model...'}}
     if($routerHealthy -and !$loadRequested){
      $loadBody=@{model=[string]$Preset.model_id}|ConvertTo-Json -Compress
      try{$null=Invoke-RestMethod -Uri ($uri+'models/load') -Method Post -ContentType 'application/json' -Body $loadBody -Headers $authHeaders -TimeoutSec 15;$loadRequested=$true;$loadWatch=[Diagnostics.Stopwatch]::StartNew();Write-Host ('Model load requested: '+[string]$Preset.model_id)}catch{
       $detail='';try{$detail=[string]$_.ErrorDetails.Message}catch{}
       if(($detail -match 'already running') -or ($_.Exception.Message -match 'already running')){$loadRequested=$true;$loadWatch=[Diagnostics.Stopwatch]::StartNew();Write-Host 'Model load already in progress.'}
       elseif(($detail -match 'not found') -or ($_.Exception.Message -match 'not found')){Write-Host 'Router model list is not ready yet; will retry the load request.'}
       else{throw ('Router model-load request failed for '+[string]$Preset.model_id+': '+$_.Exception.Message+' '+$detail)}
      }
     }
     if($loadRequested){
      $list=Invoke-RestMethod -Uri ($uri+'models') -Headers $authHeaders -TimeoutSec 5
      $rows=if($list -is [array]){@($list)}else{@($list.data)}
      $entry=@($rows|Where-Object{[string]$_.id -eq [string]$Preset.model_id})|Select-Object -First 1
      if($null -ne $entry){
       $statusObj=$entry.status;$loadStatus=[string]$statusObj.value
       $failedProp=$null;try{$failedProp=$statusObj.PSObject.Properties['failed']}catch{}
       if($failedProp -and $failedProp.Value){$exitCode='';try{$exitCode=[string]$statusObj.exit_code}catch{};throw ('Selected model failed to load: '+[string]$Preset.model_id+' (exit code '+$exitCode+'). See the server stderr log.')}
       if($loadStatus -in @('loaded','sleeping')){
        $ready=$true;Write-Host "Ready: $uri";Write-Host "API base URL: $($uri)v1";Write-Host "Model alias: $($Preset.model_id)";if($BindAddress -notin @('127.0.0.1','localhost')){Write-Host "Listening on $BindAddress (port $port): from another device on this network open http://<this-PC-IP>:$port/ and enter the API key in Settings."};$hudProcess=Start-Rdna2Hud -Root $Root -ServerUrl $uri -DataDirectory $data -ApiKey $ApiKey -ParentProcessId $PID -Hidden:$NoHud -NoTray:$HudTrayOff;if(!$NoBrowser){Start-Process $uri}
       }elseif($loadWatch -and $loadWatch.Elapsed.TotalSeconds -gt 300){throw ('Model load timed out after 300 seconds for '+[string]$Preset.model_id+' (router status: '+$loadStatus+'). See the server stderr log; no settings were lowered.')}
      }elseif($loadWatch -and $loadWatch.Elapsed.TotalSeconds -gt 300){throw ('Model did not appear in the router model list within 300 seconds: '+[string]$Preset.model_id+'. See the server stderr log; no settings were lowered.')}
     }
    }catch{if($_.Exception.Message -match 'Selected model failed to load|Model load timed out|Router model-load request failed|did not appear in the router model list'){throw}}}
   }
   $reason=Test-Rdna2Budget $free ($resident+$gpu) $Settings.limits $commitHeadroom
   if($reason){"$([DateTime]::UtcNow.ToString('o')),0,$resident,$gpu,$($resident+$gpu),$free,$commitHeadroom,$reason"|Add-Content -LiteralPath $resourceFile;Write-Host "$reason. Stopping only this launcher's native job.";break}
   if(!$ready -and !$loadRequested -and $watch.Elapsed.TotalSeconds -gt 60){throw 'Router startup timed out. See the server stderr log; no settings were lowered.'}
   try{if([Console]::KeyAvailable -and [Console]::ReadKey($true).Key -eq 'S'){break}}catch{}
   Start-Sleep -Milliseconds 250;$process.Refresh()
  }
  if($process.HasExited -and $process.ExitCode -ne 0){Write-Host 'The native server exited. Check its stderr log for missing VC++ runtime, model/template mismatch or GPU allocation errors.'}
 }finally{Stop-Rdna2Hud $hudProcess;foreach($key in $saved.Keys){[Environment]::SetEnvironmentVariable($key,$saved[$key],'Process')};if($job){$job.Dispose()};if($process){try{$null=$process.WaitForExit(5000)}catch{};$process.Dispose()};$freeCounter.Dispose();$commitCounter.Dispose();$commitLimitCounter.Dispose()}
}
