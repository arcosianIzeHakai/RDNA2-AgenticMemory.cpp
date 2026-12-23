# SPDX-License-Identifier: MIT
param([Parameter(Mandatory=$true)][string]$FixtureDirectory)
$ErrorActionPreference='Stop'
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\packaging\windows'))
$fixture=[IO.Path]::GetFullPath($FixtureDirectory)
if(!$fixture.StartsWith('D:\',[StringComparison]::OrdinalIgnoreCase) -or (Test-Path -LiteralPath $fixture)){throw 'Use a new D: fixture directory.'}
[void][IO.Directory]::CreateDirectory($fixture)
. (Join-Path $root 'RDNA2.Router.ps1')
$models=Join-Path $fixture 'models';[void][IO.Directory]::CreateDirectory($models)
$rows=@(Get-Rdna2Presets $root)
$header=New-Object byte[] 24;[Text.Encoding]::ASCII.GetBytes('GGUF').CopyTo($header,0)
foreach($preset in $rows){
 [IO.File]::WriteAllBytes((Join-Path $models $preset.model_id),$header)
 foreach($key in @('mmproj','ple')){
  if(Test-Rdna2PresetValue $preset.ini $key){
   $name=[IO.Path]::GetFileName(([string]$preset.ini.$key).Replace('/','\'))
   [IO.File]::WriteAllBytes((Join-Path $models $name),$header)
  }
 }
 if(Test-Rdna2PresetValue $preset.ini 'chat-template-file'){[IO.File]::WriteAllText((Join-Path $models 'glm4-openai-tools.jinja'),'fixture')}
}
# Template extraction requires actual GGUF tensors. Exercise path substitution with a stub.
function New-Rdna2ReasoningTemplate {param($Root,$Preset,$Paths,$DataDirectory) return (Join-Path $models 'preserved.jinja')}
[IO.File]::WriteAllText((Join-Path $models 'preserved.jinja'),'fixture')
$settings=New-Rdna2Settings
$catalog=New-Rdna2RouterCatalog $root $settings $fixture @($models)
if($catalog.ModelIds.Count -ne $rows.Count -or $catalog.Skipped.Count){throw ('Catalog incomplete: '+($catalog.Skipped -join '; '))}
$iniPath=Join-Path $fixture 'router.ini';Write-Rdna2RouterIni $iniPath $catalog.Text
$sections=@{};$current=$null
foreach($line in [IO.File]::ReadAllLines($iniPath)){
 if($line -match '^\[(.+)\]$'){$current=$Matches[1];$sections[$current]=@{}}
 elseif($line -match '^([^=]+?)\s*=\s*(.*)$'){$sections[$current][$Matches[1].Trim()]=$Matches[2]}
}
$aliases=@{c='ctx-size';b='batch-size';ub='ubatch-size';np='parallel';temp='temp'}
foreach($preset in $rows){
 $section=$sections[$preset.model_id]
 if(!$section){throw 'Missing section'}
 foreach($prop in $preset.ini.PSObject.Properties){
  $key=$prop.Name;$expected=[string]$prop.Value
  if($aliases.ContainsKey($key)){$key=$aliases[$key]}
  if($prop.Name -in @('model','mmproj','ple','chat-template-file')){
   if(!$section.ContainsKey($key) -or !(Test-Path -LiteralPath $section[$key])){throw ('Missing resolved path: '+$key)}
  }elseif($section[$key] -cne $expected){throw ('Setting mismatch: '+$preset.model_id+' '+$key)}
 }
}
Remove-Item -LiteralPath (Join-Path $models $rows[0].model_id)
$partial=New-Rdna2RouterCatalog $root $settings $fixture @($models)
if($partial.ModelIds.Count -ne ($rows.Count-1) -or $partial.Skipped.Count -ne 1){throw 'Missing dependency was not excluded.'}
@{passed=$true;models=$rows.Count;allPresetFieldsVerified=$true;missingDependencyExcluded=$true;reasoningExtractionStubbed=$true;realModelsLoaded=$false}|ConvertTo-Json