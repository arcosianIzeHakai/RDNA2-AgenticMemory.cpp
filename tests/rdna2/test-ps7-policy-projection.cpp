#include "../../tools/server/server-skill-script-isolation.h"
#include <iostream>
int main(int argc,char** argv) {
    if(argc!=4)return 2;
    namespace fs=std::filesystem;
    try {
        auto root=fs::absolute(argv[1]); fs::create_directories(root/"skill");
        server_skill_script_isolation::detail::Copier copy;
        copy.copy(fs::path(argv[2]),root/"runtime",true);
        copy.copy(fs::path(argv[3]),root/"bootstrap.exe");
        {std::ofstream(root/"skill"/"permitted.txt")<<"permitted-resource";}
        {std::ofstream(root/"outside.txt")<<"private-host-secret";}
        std::ofstream(root/"skill"/"probe.ps1")<<R"PS(
$ErrorActionPreference='Stop'
Write-Output ('PS7 reached: '+$PSVersionTable.PSVersion)
Get-ExecutionPolicy -List | Format-Table | Out-String | Write-Output
if ([IO.File]::ReadAllText((Join-Path $pwd 'permitted.txt')) -ne 'permitted-resource') {throw 'resource'}
$denied=$false;try{[IO.File]::ReadAllText((Join-Path (Split-Path $pwd) 'outside.txt'))|Out-Null}catch [UnauthorizedAccessException]{$denied=$true};if(!$denied){throw 'outside readable'}
$denied=$false;try{[IO.File]::WriteAllText((Join-Path $pwd 'permitted.txt'),'changed')}catch [UnauthorizedAccessException]{$denied=$true};if(!$denied){throw 'allowed file writable'}
$denied=$false;try{[IO.File]::WriteAllText((Join-Path (Split-Path $pwd) 'outside.txt'),'changed')}catch [UnauthorizedAccessException]{$denied=$true};if(!$denied){throw 'outside writable'}
$denied=$false
try{$socket=[Net.Sockets.Socket]::new([Net.Sockets.SocketType]::Stream,[Net.Sockets.ProtocolType]::Tcp)}catch{
    $e=$_.Exception;while($e.InnerException){$e=$e.InnerException}
    if($e -is [Net.Sockets.SocketException] -and $e.NativeErrorCode -in 10013,10107){$denied=$true;Write-Output ('Network API denied: '+$e.NativeErrorCode)}else{throw}
}
if(!$denied){if($socket){$socket.Dispose()};throw 'Network API denial not established'}
Write-Output 'Resource reads and denied outside read/write verified'
)PS";
        server_tool_isolation::Request r;r.exe=(root/"bootstrap.exe").u8string();r.cwd=(root/"skill").u8string();r.private_root=root.u8string();
        r.read_only_paths={r.exe,(root/"runtime").u8string(),r.cwd};r.limits.timeout_ms=30000;r.limits.max_memory_bytes=1024ULL*1024*1024;
        r.argv={(root/"runtime").u8string(),"-NoLogo","-NoProfile","-NonInteractive","-File",(root/"skill"/"probe.ps1").u8string()};
        auto out=server_tool_isolation::run(r);
        nlohmann::json evidence={{"ok",out.ok},{"exit",out.exit_code},{"error",out.error},{"stdout",out.stdout_text},{"stderr",out.stderr_text},{"receipt",out.receipt},{"staged_files",copy.manifest}};
        std::ofstream(root.parent_path()/"qualification.json")<<evidence.dump(2);std::cout<<evidence.dump(2)<<'\n';
        return out.ok?0:1;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
