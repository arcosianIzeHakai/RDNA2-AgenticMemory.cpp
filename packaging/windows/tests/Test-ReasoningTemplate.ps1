# SPDX-License-Identifier: MIT
param([Parameter(Mandatory=$true)][string]$WorkDirectory)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
[IO.Directory]::CreateDirectory($WorkDirectory)|Out-Null
$env:TEMP=$WorkDirectory;$env:TMP=$WorkDirectory
. (Join-Path $root 'RDNA2.Launcher.ps1')
$script:checks=0
function Check($ok,[string]$name){$script:checks++;if(!$ok){throw "FAILED: $name"}}
function Reject([scriptblock]$action,[string]$name){$failed=$false;try{&$action|Out-Null}catch{$failed=$true};Check $failed $name}
function Write-TinyGguf([string]$File,[string]$Template,[uint32]$TemplateType=8){
 $f=[IO.File]::Open($File,[IO.FileMode]::Create,[IO.FileAccess]::Write,[IO.FileShare]::None);$writer=New-Object IO.BinaryWriter($f)
 try{
  $writer.Write([Text.Encoding]::ASCII.GetBytes('GGUF'));$writer.Write([uint32]3);$writer.Write([uint64]0);$writer.Write([uint64]2)
  foreach($pair in @(@{key='general.architecture';text='synthetic'},@{key='tokenizer.chat_template';text=$Template})){
   $key=[Text.Encoding]::UTF8.GetBytes($pair.key);$writer.Write([uint64]$key.Length);$writer.Write($key)
   if($pair.key -eq 'tokenizer.chat_template' -and $TemplateType -ne 8){$writer.Write($TemplateType);$writer.Write([uint32]1)}
   else{$writer.Write([uint32]8);$bytes=[Text.Encoding]::UTF8.GetBytes($pair.text);$writer.Write([uint64]$bytes.Length);$writer.Write($bytes)}
  }
  while($f.Position%32){$writer.Write([byte]0)}
 }finally{$writer.Dispose()}
}
$anchor='{%- if loop.index0 > ns.last_query_index %}'
$replacement='{%- if preserve_reasoning|default(true) or loop.index0 > ns.last_query_index %}'
$original="synthetic-prefix`n$anchor`nsynthetic-suffix"
$expected=$original.Replace($anchor,$replacement)
Check ((ConvertTo-Rdna2PreservedReasoningTemplate $original) -ceq $expected) 'one exact reviewed condition changed'
Check ((ConvertTo-Rdna2PreservedReasoningTemplate $expected) -ceq $expected) 'condition patch is idempotent'
Reject {ConvertTo-Rdna2PreservedReasoningTemplate 'no supported condition'} 'unknown template fails closed'
Reject {ConvertTo-Rdna2PreservedReasoningTemplate ($original+$anchor)} 'duplicate original condition fails closed'
Reject {ConvertTo-Rdna2PreservedReasoningTemplate ($expected+$anchor)} 'mixed old/new conditions fail closed'
$model=Join-Path $WorkDirectory 'Huihui-Qwythos-9B-Claude-Mythos-5-1M-abliterated-Q4_K.gguf'
Write-TinyGguf $model $original
$preset=[pscustomobject]@{model_id=[IO.Path]::GetFileName($model);vision=$false;preserve_historical_reasoning=$true;ini=[pscustomobject]@{model='placeholder';c='750000';threads='8';'threads-batch'='8';'n-gpu-layers'='99'}}
$paths=@{model=$model;projector='';template=''}
$before=Get-Rdna2CacheFileHash $model
$template=New-Rdna2ReasoningTemplate -Root $root -Preset $preset -Paths $paths -DataDirectory $WorkDirectory
Check ([IO.File]::ReadAllText($template) -ceq $expected) 'generated sidecar matches reviewed transformation'
$backup=$template.Replace('.jinja','.original.jinja')
Check ([IO.File]::ReadAllText($backup) -ceq $original) 'original embedded template backup preserved'
Check ((Get-Rdna2CacheFileHash $model) -ceq $before) 'source GGUF remains byte-identical'
$stamp=(Get-Item -LiteralPath $template).LastWriteTimeUtc
Check ((New-Rdna2ReasoningTemplate -Root $root -Preset $preset -Paths $paths -DataDirectory $WorkDirectory) -ceq $template) 'sidecar identity is stable'
Check ((Get-Item -LiteralPath $template).LastWriteTimeUtc -eq $stamp) 'repeat generation does not rewrite sidecar'
$arguments=New-Rdna2Arguments $preset $paths 8080 'webui' 'ui.json' $WorkDirectory
$at=[array]::IndexOf($arguments,'--chat-template-file')
Check ($at -ge 0 -and $arguments[$at+1] -ceq $template) 'native arguments automatically select generated sidecar'
Check ($paths.template -ceq $template) 'SSD policy receives the same sidecar path'
Check (([RDNA2CacheNativeV1]::ChatTemplate($model)) -ceq $original) 'existing bounded GGUF reader extracts string'
$bad=Join-Path $WorkDirectory 'not-string.gguf';Write-TinyGguf $bad $original 4
Reject {[RDNA2CacheNativeV1]::ChatTemplate($bad)} 'nonstring metadata refused'
$preset.preserve_historical_reasoning=$false
Check ((New-Rdna2ReasoningTemplate -Root $root -Preset $preset -Paths @{template='existing-glm-sidecar'}) -ceq 'existing-glm-sidecar') 'other presets remain unchanged'
$preset.preserve_historical_reasoning=$true
[IO.File]::WriteAllText($template,'manual conflicting edit')
Reject {New-Rdna2ReasoningTemplate -Root $root -Preset $preset -Paths $paths -DataDirectory $WorkDirectory} 'conflicting generated file is never overwritten'
Check ([IO.File]::ReadAllText($template) -ceq 'manual conflicting edit') 'conflicting file preserved'
foreach($file in @('Start-RDNA2.ps1','RDNA2.Launcher.ps1','RDNA2.Cache.ps1','tests\Test-ReasoningTemplate.ps1')){$tokens=$null;$errors=$null;[Management.Automation.Language.Parser]::ParseFile((Join-Path $root $file),[ref]$tokens,[ref]$errors)|Out-Null;Check ($errors.Count -eq 0) "syntax:$file"}
$result=@{pass=$true;checks=$script:checks;GPU_calls=$false;server_started=$false;fixture='tiny synthetic GGUF metadata and template strings only'}
$result|ConvertTo-Json|Set-Content -LiteralPath (Join-Path $WorkDirectory 'reasoning-template-tests.json') -Encoding UTF8
$result|ConvertTo-Json
