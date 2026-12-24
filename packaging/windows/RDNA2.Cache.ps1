# SPDX-License-Identifier: MIT
# Standalone native policy writer. No Msty application/configuration dependency.
# This file defines functions only; sourcing it does not start a server or model.
Set-StrictMode -Version 2

function Get-Rdna2CacheValue($Object,[string]$Name,$Default=$null) {
 # Preserve the collection itself: PowerShell otherwise collapses [] to null
 # and a singleton native array to its element before canonical serialization.
 if($null -eq $Object){return ,$Default}
 if($Object -is [Collections.IDictionary]){if($Object.Contains($Name)){return ,$Object[$Name]};return ,$Default}
 $property=$Object.PSObject.Properties[$Name];if($null -ne $property){return ,$property.Value};return ,$Default
}
function ConvertTo-Rdna2PolicyLimit($Value,[string]$Name) {
 if($null -eq $Value -or $Value -is [bool]){throw "Invalid nonnegative integer policy value: $Name"}
 try{$number=[decimal]$Value}catch{throw "Invalid nonnegative integer policy value: $Name"}
 if($number -lt 0 -or $number -gt [long]::MaxValue -or $number -ne [decimal]::Truncate($number)){throw "Invalid nonnegative integer policy value: $Name"}
 return [long]$number
}
function Resolve-Rdna2CachePolicyLimits($ExistingPolicy,[string]$ModelId,[long]$MaxFileBytes=-1,[long]$MaxModelBytes=-1,[long]$ReserveDiskBytes=-1) {
 if($MaxFileBytes -lt -1 -or $MaxModelBytes -lt -1 -or $ReserveDiskBytes -lt -1){throw 'Policy override values must be nonnegative or omitted'}
 $old=$ExistingPolicy;$isRefresh=$null -ne $old
 $oldEntries=$null;if($isRefresh){$oldEntries=Get-Rdna2CacheValue $old 'entries' @()}
 if($isRefresh -and ((Get-Rdna2CacheValue $old 'schema' 0) -notin @(3,4) -or $oldEntries -isnot [Collections.IEnumerable] -or $oldEntries -is [string] -or $oldEntries -is [Collections.IDictionary])){throw 'Existing SSD policy is malformed; preserving it instead of replacing it'}
 $entry=$null
 if($isRefresh){foreach($candidate in @($oldEntries)){if([string](Get-Rdna2CacheValue $candidate 'model_id' '') -ceq $ModelId){$entry=$candidate;break}}}
 $file=if($MaxFileBytes -ge 0){[long]$MaxFileBytes}elseif($isRefresh -and $null -ne (Get-Rdna2CacheValue $old 'max_file_bytes' $null)){ConvertTo-Rdna2PolicyLimit (Get-Rdna2CacheValue $old 'max_file_bytes') 'max_file_bytes'}else{[long]0}
 $model=if($MaxModelBytes -ge 0){[long]$MaxModelBytes}elseif($isRefresh -and $null -ne (Get-Rdna2CacheValue $old 'max_model_bytes' $null)){ConvertTo-Rdna2PolicyLimit (Get-Rdna2CacheValue $old 'max_model_bytes') 'max_model_bytes'}else{[long]0}
 $entryModel=if($MaxModelBytes -lt 0 -and $null -ne (Get-Rdna2CacheValue $entry 'max_model_bytes' $null)){ConvertTo-Rdna2PolicyLimit (Get-Rdna2CacheValue $entry 'max_model_bytes') 'entry.max_model_bytes'}else{$model}
 $legacyCap=$false
 if($isRefresh){
  foreach($key in @('max_file_bytes','max_model_bytes')){
   $saved=Get-Rdna2CacheValue $old $key $null
   if($null -ne $saved -and (ConvertTo-Rdna2PolicyLimit $saved $key) -gt 0){$legacyCap=$true}
  }
  foreach($candidate in @($oldEntries)){
   $saved=Get-Rdna2CacheValue $candidate 'max_model_bytes' $null
   if($null -ne $saved -and (ConvertTo-Rdna2PolicyLimit $saved 'entry.max_model_bytes') -gt 0){$legacyCap=$true}
  }
 }
 $disk=if($ReserveDiskBytes -ge 0){[long]$ReserveDiskBytes}elseif($isRefresh -and $null -ne (Get-Rdna2CacheValue $old 'reserve_disk_bytes' $null)){ConvertTo-Rdna2PolicyLimit (Get-Rdna2CacheValue $old 'reserve_disk_bytes') 'reserve_disk_bytes'}else{[long]0}
 $media=if($isRefresh -and $null -ne (Get-Rdna2CacheValue $old 'media_max_bytes' $null)){ConvertTo-Rdna2PolicyLimit (Get-Rdna2CacheValue $old 'media_max_bytes') 'media_max_bytes'}else{[long]0}
 $ram=if($isRefresh -and $null -ne (Get-Rdna2CacheValue $old 'reserve_ram_bytes' $null)){ConvertTo-Rdna2PolicyLimit (Get-Rdna2CacheValue $old 'reserve_ram_bytes') 'reserve_ram_bytes'}else{[long]536870912}
 return @{max_file_bytes=$file;max_model_bytes=$model;entry_max_model_bytes=$entryModel;reserve_disk_bytes=$disk;media_max_bytes=$media;reserve_ram_bytes=$ram}
}
function ConvertTo-Rdna2CacheString([string]$Text) {
 $b=New-Object Text.StringBuilder;[void]$b.Append('"')
 foreach($ch in $Text.ToCharArray()) {
  switch([int]$ch) {
   34 {[void]$b.Append('\"');break}
   92 {[void]$b.Append('\\');break}
   8 {[void]$b.Append('\b');break}
   9 {[void]$b.Append('\t');break}
   10 {[void]$b.Append('\n');break}
   12 {[void]$b.Append('\f');break}
   13 {[void]$b.Append('\r');break}
   default {if([int]$ch -lt 32){[void]$b.Append(('\u{0:x4}' -f [int]$ch))}else{[void]$b.Append($ch)}}
  }
 }
 [void]$b.Append('"');return $b.ToString()
}
function ConvertTo-Rdna2CacheJson($Value) {
 if($null -eq $Value){return 'null'}
 if($Value -is [string]){return ConvertTo-Rdna2CacheString $Value}
 if($Value -is [bool]){if($Value){return 'true'};return 'false'}
 if($Value -is [Collections.IDictionary] -or $Value -is [pscustomobject]) {
  if($Value -is [Collections.IDictionary]){[string[]]$keys=@($Value.Keys)}else{[string[]]$keys=@($Value.PSObject.Properties.Name)}
  [Array]::Sort($keys,[StringComparer]::Ordinal);$parts=New-Object 'Collections.Generic.List[string]'
  foreach($key in $keys){$parts.Add((ConvertTo-Rdna2CacheString $key)+':'+(ConvertTo-Rdna2CacheJson (Get-Rdna2CacheValue $Value $key)))}
  return '{'+[string]::Join(',',$parts.ToArray())+'}'
 }
 if($Value -is [Collections.IEnumerable]) {
  $parts=New-Object 'Collections.Generic.List[string]';foreach($item in $Value){$parts.Add((ConvertTo-Rdna2CacheJson $item))}
  return '['+[string]::Join(',',$parts.ToArray())+']'
 }
 if($Value -is [double] -or $Value -is [single]) {
  $number=[double]$Value;if([double]::IsNaN($number) -or [double]::IsInfinity($number)){throw 'Nonfinite cache identity number'}
  $text=$number.ToString('R',[Globalization.CultureInfo]::InvariantCulture)
  if($text -notmatch '[.eE]'){$text+='.0'};return $text.Replace('E','e')
 }
 if($Value -is [byte] -or $Value -is [sbyte] -or $Value -is [int16] -or $Value -is [uint16] -or $Value -is [int32] -or $Value -is [uint32] -or $Value -is [int64] -or $Value -is [uint64] -or $Value -is [decimal]) {
  return $Value.ToString([Globalization.CultureInfo]::InvariantCulture)
 }
 throw 'Unsupported native cache identity value'
}
function Get-Rdna2CacheTextHash([string]$Text) {
 $sha=[Security.Cryptography.SHA256]::Create()
 try{return ([BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($Text)))).Replace('-','').ToLowerInvariant()}finally{$sha.Dispose()}
}
function Get-Rdna2CacheWritableDirectory([string]$Directory) {
 if([string]::IsNullOrWhiteSpace($Directory) -or $Directory.IndexOfAny([char[]]"`0`r`n") -ge 0){throw 'Invalid cache storage directory'}
 $full=[IO.Path]::GetFullPath($Directory);[IO.Directory]::CreateDirectory($full)|Out-Null
 $probe=Join-Path $full ('.rdna2-write-'+[Guid]::NewGuid().ToString('N')+'.tmp');$stream=$null
 try{$stream=[IO.File]::Open($probe,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None);$stream.WriteByte(0);$stream.Flush($true)}
 finally{if($null -ne $stream){$stream.Dispose()};if([IO.File]::Exists($probe)){[IO.File]::Delete($probe)}}
 return $full
}
function Get-Rdna2CacheDataDirectory([string]$Root,[string]$DataDirectory='') {
 if($DataDirectory){try{return Get-Rdna2CacheWritableDirectory $DataDirectory}catch{}}
 if(Get-Command Get-Rdna2DataDirectory -ErrorAction SilentlyContinue){try{return Get-Rdna2CacheWritableDirectory (Get-Rdna2DataDirectory $Root)}catch{}}
 $install=[IO.Path]::GetFullPath($Root)
 try{return Get-Rdna2CacheWritableDirectory (Join-Path $install 'user-data')}catch{}
 $local=[Environment]::GetFolderPath([Environment+SpecialFolder]::LocalApplicationData)
 if([string]::IsNullOrWhiteSpace($local)){throw 'No writable installation or per-user cache directory is available'}
 $key=(Get-Rdna2CacheTextHash ($install.TrimEnd([char[]]'\/').ToLowerInvariant())).Substring(0,12)
 return Get-Rdna2CacheWritableDirectory (Join-Path (Join-Path $local 'RDNA2Runtime') $key)
}
function Get-Rdna2CacheScratchDirectory([string]$Root,[string]$DataDirectory='') {
 if($DataDirectory){try{return Get-Rdna2CacheWritableDirectory (Join-Path $DataDirectory 'tmp')}catch{}}
 if($env:TEMP -and [IO.Directory]::Exists($env:TEMP)){try{return Get-Rdna2CacheWritableDirectory $env:TEMP}catch{}}
 $data=Get-Rdna2CacheDataDirectory $Root
 return Get-Rdna2CacheWritableDirectory (Join-Path $data 'tmp')
}
function Initialize-Rdna2CacheNative([string]$DataDirectory='',[string]$Root=$PSScriptRoot) {
 if('RDNA2CacheNativeV1' -as [type]){return}
 # Use the launcher's chosen writable data/temp directory, without a fixed drive.
 $scratch=Get-Rdna2CacheScratchDirectory $Root $DataDirectory
 $oldTemp=$env:TEMP;$oldTmp=$env:TMP
 try {
  $env:TEMP=$scratch;$env:TMP=$scratch
  Add-Type -TypeDefinition @'
using System;
using System.IO;
using System.Text;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;
public static class RDNA2CacheNativeV1 {
 [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
 static extern SafeFileHandle CreateFile(string path,uint access,uint share,IntPtr security,uint mode,uint flags,IntPtr template);
 [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
 static extern uint GetFinalPathNameByHandle(SafeFileHandle handle,StringBuilder text,uint size,uint flags);
 public static string Canonical(string path) {
  using(var h=CreateFile(Path.GetFullPath(path),0,7,IntPtr.Zero,3,0x02000000,IntPtr.Zero)) {
   if(h.IsInvalid)throw new IOException("Cache identity path is unavailable");
   var b=new StringBuilder(32768);uint n=GetFinalPathNameByHandle(h,b,(uint)b.Capacity,0);
   if(n==0 || n>=b.Capacity)throw new IOException("Cache identity path cannot be resolved");
   string p=b.ToString();
   if(p.StartsWith(@"\\?\UNC\",StringComparison.OrdinalIgnoreCase))p=@"\\"+p.Substring(8);
   else if(p.StartsWith(@"\\?\",StringComparison.OrdinalIgnoreCase))p=p.Substring(4);
   var chars=p.Replace('\\','/').ToCharArray();for(int i=0;i<chars.Length;i++)if(chars[i]>='A'&&chars[i]<='Z')chars[i]=(char)(chars[i]+32);
   return new string(chars);
  }
 }
 static void Bound(BinaryReader r,long limit,long bytes) {
  if(bytes<0 || r.BaseStream.Position>limit-bytes)throw new InvalidDataException("GGUF header exceeds64MiB or is truncated");
 }
 static ulong U64(BinaryReader r,long limit){Bound(r,limit,8);return r.ReadUInt64();}
 static uint U32(BinaryReader r,long limit){Bound(r,limit,4);return r.ReadUInt32();}
 static string Text(BinaryReader r,long limit,bool read) {
  ulong size=U64(r,limit);if(size>Int32.MaxValue)throw new InvalidDataException("GGUF string length");Bound(r,limit,(long)size);
  if(read){if(size>65536)throw new InvalidDataException("GGUF metadata key length");return Encoding.UTF8.GetString(r.ReadBytes((int)size));}
  r.BaseStream.Seek((long)size,SeekOrigin.Current);return null;
 }
 static void Value(BinaryReader r,long limit,uint type,int depth) {
  if(depth>8)throw new InvalidDataException("GGUF nesting limit");
  int width=type==0||type==1||type==7?1:type==2||type==3?2:type==4||type==5||type==6?4:type==10||type==11||type==12?8:0;
  if(width>0){Bound(r,limit,width);r.BaseStream.Seek(width,SeekOrigin.Current);return;}
  if(type==8){Text(r,limit,false);return;}
  if(type==9){uint element=U32(r,limit);ulong count=U64(r,limit);if(count>10000000)throw new InvalidDataException("GGUF array count");for(ulong i=0;i<count;i++)Value(r,limit,element,depth+1);return;}
  throw new InvalidDataException("Unknown GGUF metadata type");
 }
 public static long HeaderBytes(string path) {
  using(var f=new FileStream(path,FileMode.Open,FileAccess.Read,FileShare.Read))using(var r=new BinaryReader(f)) {
   long limit=Math.Min(f.Length,64L*1024*1024);Bound(r,limit,24);
   if(Encoding.ASCII.GetString(r.ReadBytes(4))!="GGUF")throw new InvalidDataException("Missing GGUF magic");
   uint version=U32(r,limit);if(version!=2&&version!=3)throw new InvalidDataException("Unsupported GGUF version");
   ulong tensors=U64(r,limit),metadata=U64(r,limit);if(tensors>1000000||metadata>1000000)throw new InvalidDataException("GGUF item count");uint alignment=32;
   for(ulong i=0;i<metadata;i++) {
    string key=Text(r,limit,true);uint type=U32(r,limit);
    if(key=="general.alignment"&&type==4)alignment=U32(r,limit);else Value(r,limit,type,0);
   }
   for(ulong i=0;i<tensors;i++) {
    Text(r,limit,false);uint dims=U32(r,limit);if(dims>8)throw new InvalidDataException("GGUF tensor dimensions");
    Bound(r,limit,(long)dims*8+12);r.BaseStream.Seek((long)dims*8+12,SeekOrigin.Current);
   }
   if(alignment==0||alignment>1048576||(alignment&(alignment-1))!=0)throw new InvalidDataException("GGUF alignment");
   long length=((f.Position+alignment-1)/alignment)*alignment;
   if(length<24||length>limit)throw new InvalidDataException("GGUF aligned header limit");return length;
  }
 }
 public static string ChatTemplate(string path) {
  using(var f=new FileStream(path,FileMode.Open,FileAccess.Read,FileShare.Read))using(var r=new BinaryReader(f)) {
   long limit=Math.Min(f.Length,64L*1024*1024);Bound(r,limit,24);
   if(Encoding.ASCII.GetString(r.ReadBytes(4))!="GGUF")throw new InvalidDataException("Missing GGUF magic");
   uint version=U32(r,limit);if(version!=2&&version!=3)throw new InvalidDataException("Unsupported GGUF version");
   ulong tensors=U64(r,limit),metadata=U64(r,limit);if(tensors>1000000||metadata>1000000)throw new InvalidDataException("GGUF item count");
   string found=null;
   for(ulong i=0;i<metadata;i++) {
    string key=Text(r,limit,true);uint type=U32(r,limit);
    if(key=="tokenizer.chat_template") {
     if(found!=null||type!=8)throw new InvalidDataException("Missing or ambiguous string chat template");
     ulong size=U64(r,limit);if(size>1024*1024)throw new InvalidDataException("Chat template exceeds1MiB");Bound(r,limit,(long)size);
     found=new UTF8Encoding(false,true).GetString(r.ReadBytes((int)size));
    } else Value(r,limit,type,0);
   }
   if(found==null)throw new InvalidDataException("GGUF has no tokenizer.chat_template string");
   return found;
  }
 }
}
'@ -ErrorAction Stop|Out-Null
 } finally {$env:TEMP=$oldTemp;$env:TMP=$oldTmp}
}
function Get-Rdna2CachePath([string]$Path) {
 if([string]::IsNullOrWhiteSpace($Path) -or $Path.IndexOfAny([char[]]"`0`r`n") -ge 0){throw 'Invalid cache identity path'}
 Initialize-Rdna2CacheNative;$canonical=[RDNA2CacheNativeV1]::Canonical($Path)
 return $canonical
}
function Get-Rdna2CacheStat([string]$Path) {
 $canonical=Get-Rdna2CachePath $Path;$file=Get-Item -LiteralPath $canonical -Force -ErrorAction Stop
 if($file.PSIsContainer){throw 'Expected an identity file'}
 return @{path=$canonical;size=[int64]$file.Length;mtime=[string]$file.LastWriteTimeUtc.ToFileTimeUtc()}
}
function Get-Rdna2CacheFileHash([string]$Path,[int64]$Limit=-1) {
 $stream=[IO.File]::Open($Path,[IO.FileMode]::Open,[IO.FileAccess]::Read,[IO.FileShare]::Read);$sha=[Security.Cryptography.SHA256]::Create()
 try {
  if($Limit -lt 0){$bytes=$sha.ComputeHash($stream)}else{
   $buffer=New-Object byte[] 1048576;$remaining=$Limit
   while($remaining -gt 0){$count=$stream.Read($buffer,0,[int][math]::Min($buffer.Length,$remaining));if($count -le 0){throw 'Identity file truncated during hashing'};[void]$sha.TransformBlock($buffer,0,$count,$buffer,0);$remaining-=$count}
   [void]$sha.TransformFinalBlock((New-Object byte[] 0),0,0);$bytes=$sha.Hash
  }
  return ([BitConverter]::ToString($bytes)).Replace('-','').ToLowerInvariant()
 }finally{$sha.Dispose();$stream.Dispose()}
}
function Get-Rdna2CacheFileFacts([string]$Path,[switch]$Gguf) {
 $before=Get-Rdna2CacheStat $Path;$result=@{path=$before.path;size=$before.size;mtime=$before.mtime}
 if($Gguf){$header=[RDNA2CacheNativeV1]::HeaderBytes($before.path);$result.header_bytes=[int64]$header;$result.header_sha256=Get-Rdna2CacheFileHash $before.path $header}else{$result.sha256=Get-Rdna2CacheFileHash $before.path}
 $after=Get-Rdna2CacheStat $Path
 if((ConvertTo-Rdna2CacheJson $before) -cne (ConvertTo-Rdna2CacheJson $after)){throw 'Identity file changed during hashing'}
 return $result
}
function Get-Rdna2CacheConfig($Preset) {
 $ini=Get-Rdna2CacheValue $Preset 'ini';if($null -eq $ini){throw 'Preset has no native settings'}
 $get={param($key,$default) Get-Rdna2CacheValue $ini $key $default}
 $ctx=[int64](& $get 'c' 750000);$tail=[int64](& $get 'kv-tail-tokens' 0)
 $overrides=@();$override=[string](& $get 'override-kv' '')
 if($override){if($override -cne 'tokenizer.ggml.eom_token_id=int:151338'){throw 'Unreviewed cache override'};$overrides=@(@{key='tokenizer.ggml.eom_token_id';type='int';value=[int64]151338})}
 $config=@{n_ctx=$ctx;n_ctx_allocated=[int64]([math]::Ceiling($ctx/256.0)*256);n_parallel=[int64](& $get 'np' 1);cache_type_k=[string](& $get 'cache-type-k' '');cache_type_v=[string](& $get 'cache-type-v' '');kv_tail_tokens=$tail;kv_tail_type=[string](& $get 'kv-tail-type' 'auto');kvarn_window_chunk=[int64](& $get 'kvarn-window-chunk' 0);n_batch=[int64](& $get 'b' 512);n_ubatch=[int64](& $get 'ub' 16);n_threads=[int64](& $get 'threads' 8);n_threads_batch=[int64](& $get 'threads-batch' 8);n_gpu_layers=[int64](& $get 'n-gpu-layers' 99);flash_attn=[string](& $get 'flash-attn' 'on');load_mode=[string](& $get 'load-mode' 'dio');use_jinja=$true;kv_unified=$false;image_max_tokens=[int64]512;rope_freq_base=[double]0.0;rope_freq_scale=[double]0.0;kv_overrides=$overrides}
 if($ctx -lt 1 -or $ctx -gt 4000000 -or $config.n_parallel -ne 1 -or $config.n_threads -ne 8 -or $config.n_threads_batch -ne 8 -or $config.n_gpu_layers -lt 0 -or $config.n_gpu_layers -gt 999 -or !$config.cache_type_k -or !$config.cache_type_v){throw 'Automatic caching requires an explicit context up to 4,000,000 tokens, one slot, eight CPU threads, a valid placement, and explicit K/V cache types'}
 return $config
}
function Test-Rdna2CacheModelId([string]$Id) {
 if([string]::IsNullOrWhiteSpace($Id) -or $Id.Length -gt 1024){return $false}
 $segments=$Id.Split('/');if(@($segments|Where-Object{!$_ -or $_ -in @('.','..')}).Count){return $false}
 foreach($segment in $segments){if($segment -match '[\x00-\x1f\x7f\\<>:"|?*]'){return $false}}
 return $true
}
function ConvertTo-Rdna2PreservedReasoningTemplate([string]$Template) {
 $original='{%- if loop.index0 > ns.last_query_index %}'
 $replacement='{%- if preserve_reasoning|default(true) or loop.index0 > ns.last_query_index %}'
 $oldCount=[regex]::Matches($Template,[regex]::Escape($original)).Count
 $newCount=[regex]::Matches($Template,[regex]::Escape($replacement)).Count
 if($oldCount -eq 0 -and $newCount -eq 1){return $Template}
 if($oldCount -ne 1 -or $newCount -ne 0){throw 'Unsupported reasoning-history template: expected exactly one reviewed condition; no template was written.'}
 return $Template.Replace($original,$replacement)
}
function New-Rdna2ReasoningTemplate([string]$Root,$Preset,$Paths,[string]$DataDirectory='') {
 if(!(Get-Rdna2CacheValue $Preset 'preserve_historical_reasoning' $false)){return [string](Get-Rdna2CacheValue $Paths 'template' '')}
 $id=[string](Get-Rdna2CacheValue $Preset 'model_id')
 if($id -cnotin @('Huihui-Qwythos-9B-Claude-Mythos-5-1M-abliterated-Q4_K.gguf','PINQWEN-3.5-9B-1M-BF16.i1-Q4_K_S.gguf')){throw 'Reasoning-history template adaptation is reviewed for Huihui and PINQWEN only.'}
 $data=Get-Rdna2CacheDataDirectory $Root $DataDirectory
 Initialize-Rdna2CacheNative -Root $Root -DataDirectory $data
 $model=[string](Get-Rdna2CacheValue $Paths 'model');$facts=Get-Rdna2CacheFileFacts $model -Gguf
 $original=[RDNA2CacheNativeV1]::ChatTemplate($model)
 $patched=ConvertTo-Rdna2PreservedReasoningTemplate $original
 $after=Get-Rdna2CacheFileFacts $model -Gguf
 if((ConvertTo-Rdna2CacheJson $facts) -cne (ConvertTo-Rdna2CacheJson $after)){throw 'Model metadata changed during template extraction; no template was written.'}
 $directory=Get-Rdna2CacheWritableDirectory (Join-Path (Join-Path $data 'ssd-cache') 'templates')
 $target=Join-Path $directory ($facts.header_sha256+'.jinja');$backup=Join-Path $directory ($facts.header_sha256+'.original.jinja')
 foreach($item in @(@{path=$backup;text=$original},@{path=$target;text=$patched})){
  if(Test-Path -LiteralPath $item.path){if([IO.File]::ReadAllText($item.path) -cne $item.text){throw 'An existing generated template or original backup differs; refusing to overwrite it.'}}
  else{Write-Rdna2CacheAtomic $item.path $item.text}
 }
 return $target
}
function Write-Rdna2CacheAtomic([string]$Path,[string]$Json) {
 $parent=Split-Path -Parent $Path;[IO.Directory]::CreateDirectory($parent)|Out-Null
 $temp=Join-Path $parent ([IO.Path]::GetFileName($Path)+'.'+[Guid]::NewGuid().ToString('N')+'.tmp')
 try {
  $bytes=(New-Object Text.UTF8Encoding($false)).GetBytes($Json)
  $stream=[IO.File]::Open($temp,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
  try{$stream.Write($bytes,0,$bytes.Length);$stream.Flush($true)}finally{$stream.Dispose()}
  # Windows PowerShell 5.1 coerces an ordinary $null string argument to ''.
  # Pass a real null backup filename; an empty filename makes File.Replace fail.
  if(Test-Path -LiteralPath $Path){[IO.File]::Replace($temp,$Path,[System.Management.Automation.Language.NullString]::Value)}else{[IO.File]::Move($temp,$Path)}
 }finally{if(Test-Path -LiteralPath $temp){[IO.File]::Delete($temp)}}
}
function New-Rdna2RouterCachePolicy {
 [CmdletBinding()]
 param([Parameter(Mandatory=$true)][string]$Root,[Parameter(Mandatory=$true)][string]$DataDirectory,[Parameter(Mandatory=$true)][string[]]$ModelIds)
 $locker=$null
 try {
  if($ModelIds.Count -lt 1){throw 'The router requires at least one registered model'}
  $ids=New-Object 'Collections.Generic.HashSet[string]' ([StringComparer]::Ordinal)
  foreach($id in $ModelIds){if(!(Test-Rdna2CacheModelId $id) -or !$ids.Add($id)){throw 'Router model IDs must be valid and unique'}}
  $data=Get-Rdna2CacheWritableDirectory $DataDirectory
  $path=Join-Path $data 'auto-ssd-policy.json'
  $locker=[IO.File]::Open(($path+'.lock'),[IO.FileMode]::OpenOrCreate,[IO.FileAccess]::ReadWrite,[IO.FileShare]::None)
  $previous=$null
  if(Test-Path -LiteralPath $path){$previous=[Text.Encoding]::UTF8.GetString([IO.File]::ReadAllBytes($path))|ConvertFrom-Json -ErrorAction Stop}
  $limits=Resolve-Rdna2CachePolicyLimits $previous $ModelIds[0]
  $cache=if($null -ne $previous){[string](Get-Rdna2CacheValue $previous 'cache_dir' '')}else{''}
  if(!$cache){$cache=Join-Path $data 'ssd-cache'}
  $cache=Get-Rdna2CacheWritableDirectory $cache
  # The model worker derives its exact model/projector/speculative identity.
  # Preserve pre-existing entries and physical limits while adding router IDs.
  $previousEntries=Get-Rdna2CacheValue $previous 'entries' @()
  $entries=@($previousEntries)
  $allIds=New-Object 'Collections.Generic.HashSet[string]' ([StringComparer]::Ordinal)
  $previousIds=Get-Rdna2CacheValue $previous 'native_derived_models' @()
  foreach($id in $previousIds){[void]$allIds.Add([string]$id)}
  foreach($id in $ModelIds){[void]$allIds.Add($id)}
  $policy=@{schema=[long]4;prefix_mode='incremental_pre_prompt_v1';cache_dir=$cache;max_file_bytes=[long]$limits.max_file_bytes;max_model_bytes=[long]$limits.max_model_bytes;reserve_disk_bytes=[long]$limits.reserve_disk_bytes;media_max_bytes=[long]$limits.media_max_bytes;reserve_ram_bytes=[long]$limits.reserve_ram_bytes;entries=@($entries);native_derived_models=@($allIds|Sort-Object)}
  Write-Rdna2CacheAtomic $path (ConvertTo-Rdna2CacheJson $policy)
  $onDisk=[Text.Encoding]::UTF8.GetString([IO.File]::ReadAllBytes($path))|ConvertFrom-Json -ErrorAction Stop
  if($onDisk.schema -ne 4 -or @($onDisk.native_derived_models).Count -ne $allIds.Count){throw 'Router SSD policy did not round trip'}
  return [pscustomobject]@{Enabled=$true;PolicyPath=$path;CacheDirectory=$cache;Schema=4;Environment=@{MSTY_AUTO_SSD_CACHE_DISABLED='0';MSTY_AUTO_SSD_CACHE_POLICY=$path};Reason='Native per-worker SSD identity enabled for registered router models'}
 }finally{if($null -ne $locker){$locker.Dispose()}}
}

function New-Rdna2CachePolicy {
 [CmdletBinding()]
 param([Parameter(Mandatory=$true)][string]$Root,[Parameter(Mandatory=$true)]$Preset,[Parameter(Mandatory=$true)]$Paths,$Settings=$null,[Collections.IDictionary]$Environment=@{},[string]$CacheDirectory='',[string]$PolicyPath='',[string]$DataDirectory='',[long]$MaxFileBytes=-1,[long]$MaxModelBytes=-1,[long]$ReserveDiskBytes=-1)
 $disabled=@{MSTY_AUTO_SSD_CACHE_DISABLED='1';MSTY_AUTO_SSD_CACHE_POLICY=''};$locker=$null
 try {
  $id=[string](Get-Rdna2CacheValue $Preset 'model_id');if(!(Test-Rdna2CacheModelId $id)){throw 'Model ID is not a valid stable namespaced identifier'}
  $DataDirectory=Get-Rdna2CacheDataDirectory $Root $DataDirectory
  Initialize-Rdna2CacheNative -DataDirectory $DataDirectory -Root $Root
  if(!$CacheDirectory){$CacheDirectory=Join-Path $DataDirectory 'ssd-cache'}
  try{$CacheDirectory=Get-Rdna2CacheWritableDirectory $CacheDirectory}catch{$CacheDirectory=Get-Rdna2CacheWritableDirectory (Join-Path $DataDirectory 'ssd-cache')}
  $cache=Get-Rdna2CachePath $CacheDirectory
  if(!$PolicyPath){$PolicyPath=Join-Path $DataDirectory 'auto-ssd-policy.json'}
  try{$null=Get-Rdna2CacheWritableDirectory (Split-Path -Parent $PolicyPath)}catch{$PolicyPath=Join-Path $DataDirectory 'auto-ssd-policy.json';$null=Get-Rdna2CacheWritableDirectory $DataDirectory}
  $policyParent=Get-Rdna2CachePath (Split-Path -Parent $PolicyPath);$PolicyPath=Join-Path $policyParent ([IO.Path]::GetFileName($PolicyPath))
  $locker=[IO.File]::Open(($PolicyPath+'.lock'),[IO.FileMode]::OpenOrCreate,[IO.FileAccess]::ReadWrite,[IO.FileShare]::None)
  $previousPolicy=$null
  if([IO.File]::Exists($PolicyPath)){
   try{$previousPolicy=[IO.File]::ReadAllText($PolicyPath,[Text.Encoding]::UTF8)|ConvertFrom-Json -ErrorAction Stop}catch{throw 'Existing SSD policy cannot be parsed; preserving it instead of replacing it.'}
  }
  $policyLimits=Resolve-Rdna2CachePolicyLimits $previousPolicy $id $MaxFileBytes $MaxModelBytes $ReserveDiskBytes
  $model=Get-Rdna2CacheFileFacts ([string](Get-Rdna2CacheValue $Paths 'model')) -Gguf
  $projector=[string](Get-Rdna2CacheValue $Paths 'projector' '');$mmproj=$null;if($projector){$mmproj=Get-Rdna2CacheFileFacts $projector -Gguf}
  $modules=@();foreach($name in @('llama-server.exe','llama-server-impl.dll','llama-common.dll','llama.dll','ggml-hip.dll','ggml-base.dll','ggml.dll','mtmd.dll')){$facts=Get-Rdna2CacheFileFacts (Join-Path (Join-Path $Root 'bin') $name);$facts.name=$name;$modules+=,$facts}
  $envFacts=@{};foreach($key in @('GGML_CUDA_ENABLE_UNIFIED_MEMORY','GGML_CUDA_NO_PINNED','GGML_KVARN_RDNA2_WINDOW','GGML_KVARN_RDNA2_WINDOW_DECODE','HIP_VISIBLE_DEVICES','HSA_OVERRIDE_GFX_VERSION','LLAMA_ARG_CONTEXT_SHIFT','LLAMA_QWEN2_K_CENTER_PREFIX','ROCBLAS_USE_HIPBLASLT')){
   if($Environment.Contains($key)){$envFacts[$key]=[string]$Environment[$key]}else{$envFacts[$key]=[string][Environment]::GetEnvironmentVariable($key,'Process')}
  }
  $identity=@{model_id=$id;prefix_mode='incremental_pre_prompt_v1';model=$model;mmproj=$mmproj;runtime_files=$modules;config=(Get-Rdna2CacheConfig $Preset);env=$envFacts}
  $soft=@{template_source='embedded GGUF header (bound by complete header hash)';template_sha256=$model.header_sha256}
  $template=[string](Get-Rdna2CacheValue $Paths 'template' '');if($template){$soft.template=Get-Rdna2CacheFileFacts $template;$soft.template_source='selected external template';$soft.template_sha256=$soft.template.sha256}
  $entry=@{model_id=$id;identity=$identity;fingerprint=(Get-Rdna2CacheTextHash (ConvertTo-Rdna2CacheJson $identity));soft=$soft;max_model_bytes=[int64]$policyLimits.entry_max_model_bytes}
  $entry.cache_dir=Join-Path (Join-Path $cache 'models') (Get-Rdna2CacheTextHash $id)
  [void][IO.Directory]::CreateDirectory($entry.cache_dir)
  $nativeDerived=[bool](Get-Rdna2CacheValue (Get-Rdna2CacheValue $Preset 'ini') 'ple' '')
# The native runtime derives auxiliary inputs whenever a second shard
# (projector, draft) or any speculative identity is present: SSSD presets all
# carry one, so a static launcher identity would be rejected at restore time.
$specType=[string](Get-Rdna2CacheValue (Get-Rdna2CacheValue $Preset 'ini') 'spec-type' '')
if(!$nativeDerived -and (($specType -and $specType -ne 'none') -or [string](Get-Rdna2CacheValue $Paths 'projector' ''))){$nativeDerived=$true}
  $entries=@();if(!$nativeDerived){$entries=@($entry)}
  # Zero byte caps defer to physical disk, RAM and storage-format admission.
  # Existing explicit caps/reserves are retained when refreshing this policy.
  $policy=@{schema=[int64]4;prefix_mode='incremental_pre_prompt_v1';cache_dir=$cache;max_file_bytes=[int64]$policyLimits.max_file_bytes;max_model_bytes=[int64]$policyLimits.max_model_bytes;reserve_disk_bytes=[int64]$policyLimits.reserve_disk_bytes;media_max_bytes=[int64]$policyLimits.media_max_bytes;reserve_ram_bytes=[int64]$policyLimits.reserve_ram_bytes;entries=$entries}
  if($nativeDerived){$policy.native_derived_models=@($id)}
  Write-Rdna2CacheAtomic $PolicyPath (ConvertTo-Rdna2CacheJson $policy)
  $fingerprint=if($nativeDerived){''}else{$entry.fingerprint}
  return [pscustomobject]@{Enabled=$true;PolicyPath=$PolicyPath;CacheDirectory=$cache;Fingerprint=$fingerprint;NativeDerivedIdentity=$nativeDerived;Environment=@{MSTY_AUTO_SSD_CACHE_DISABLED='0';MSTY_AUTO_SSD_CACHE_POLICY=$PolicyPath};Reason='Native incremental SSD prefix caching enabled; resource/identity/prefix refusals use normal prefill';Schema=4;SelectedModelId=$id;InactiveModelEntries=0}
 }catch{
  return [pscustomobject]@{Enabled=$false;PolicyPath='';CacheDirectory=$CacheDirectory;Fingerprint='';Environment=$disabled;Reason=$_.Exception.Message;Schema=4;SelectedModelId=[string](Get-Rdna2CacheValue $Preset 'model_id' '');InactiveModelEntries=0}
 }finally{if($null -ne $locker){$locker.Dispose()}}
}
