#ifdef _WIN32
#include <winsock2.h>
#endif
#include "../../tools/server/server-skill-script-isolation.h"
#include <iostream>
namespace fs = std::filesystem;
static void require(bool b, const std::string & s) { if (!b) throw std::runtime_error(s); }
int main(int argc, char ** argv) {
    try {
#ifdef _WIN32
        if (argc == 4 && std::string(argv[1]) == "--native-child") {
            std::ifstream f("permitted.txt"); std::string text; std::getline(f,text);
            require(text=="permitted-resource","native allowed resource");
            require(!std::ifstream("ungranted.txt").is_open(),"native ungranted resource");
            require(!std::ifstream(argv[3]).is_open(),"native host secret denial");
            require(!std::ofstream("permitted.txt",std::ios::app).is_open(),"native read-only grant");
            WSADATA data{}; const int startup=WSAStartup(MAKEWORD(2,2),&data);
            if (startup) { require(startup==WSAEACCES || startup==WSASYSNOTREADY || startup==WSASYSCALLFAILURE,"unexpected native Winsock startup error " + std::to_string(startup)); std::cout<<"Winsock startup OS denied "<<startup<<"; "; }
            else {
                SOCKET s=socket(AF_INET,SOCK_STREAM,IPPROTO_TCP);
                if (s==INVALID_SOCKET) require(WSAGetLastError()==WSAEACCES,"native socket denial error");
                else {
                    sockaddr_in a{}; a.sin_family=AF_INET; a.sin_addr.s_addr=htonl(INADDR_LOOPBACK); a.sin_port=htons((u_short)std::stoi(argv[2]));
                    require(connect(s,(sockaddr*)&a,sizeof(a))!=0 && WSAGetLastError()==WSAEACCES,"native connect not OS denied"); closesocket(s);
                }
                WSACleanup();
            }
            std::cout<<"native allowed resource, external/file write denial, network API denial verified (live parent listener control)"; return 0;
        }
#endif
        require(argc == 4, "base, trusted python, trusted PowerShell required");
        const auto base = fs::absolute(argv[1]);
        fs::create_directories(base / "skill");
        { std::ofstream(base / "skill" / "permitted.txt") << "permitted-resource"; }
        { std::ofstream(base / "skill" / "ungranted.txt") << "ungranted-resource"; }
        { std::ofstream(base / "outside.txt") << "private-host-secret"; }
        std::ofstream(base / "skill" / "probe.py") << R"PY(import sys, pathlib, socket
assert pathlib.Path('permitted.txt').read_text() == 'permitted-resource'
assert not pathlib.Path('ungranted.txt').exists()
try:
    pathlib.Path(sys.argv[2]).read_text()
    raise AssertionError('outside readable')
except PermissionError: pass
try:
    pathlib.Path('permitted.txt').write_text('changed')
    raise AssertionError('read-only modified')
except PermissionError: pass
try:
    s=socket.socket()
    s.connect(('127.0.0.1',int(sys.argv[1])))
    raise AssertionError('connected')
except PermissionError: pass
print('python resources and OS network denial verified')
)PY";
        std::ofstream(base / "skill" / "probe.ps1") << R"PS(param([int]$Port,[string]$Outside)
$ErrorActionPreference='Stop'
if ([IO.File]::ReadAllText((Join-Path $pwd 'permitted.txt')) -ne 'permitted-resource') {throw 'resource'}
if ([IO.File]::Exists((Join-Path $pwd 'ungranted.txt'))) {throw 'ungranted'}
$denied=$false; try {[IO.File]::ReadAllText($Outside) | Out-Null} catch [UnauthorizedAccessException] {$denied=$true}
if (!$denied) {throw 'outside readable'}
$denied=$false; try {[IO.File]::WriteAllText((Join-Path $pwd 'permitted.txt'),'changed')} catch [UnauthorizedAccessException] {$denied=$true}
if (!$denied) {throw 'read-only modified'}
$denied=$false
try {$s=[Net.Sockets.Socket]::new([Net.Sockets.AddressFamily]::InterNetwork,[Net.Sockets.SocketType]::Stream,[Net.Sockets.ProtocolType]::Tcp); $s.Connect('127.0.0.1',$Port)} catch {$denied=$true; Write-Output $_.Exception.ToString()}
if (!$denied) {throw 'connected'}
Write-Output 'powershell resources and OS network denial verified'
)PS";
#ifdef _WIN32
        WSADATA data{}; require(WSAStartup(MAKEWORD(2,2), &data) == 0,"network startup");
        SOCKET listener=socket(AF_INET,SOCK_STREAM,IPPROTO_TCP);
        sockaddr_in addr{}; addr.sin_family=AF_INET; addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
        require(bind(listener,(sockaddr*)&addr,sizeof(addr))==0 && listen(listener,4)==0,"listener");
        int len=sizeof(addr); getsockname(listener,(sockaddr*)&addr,&len);
        const std::string port=std::to_string(ntohs(addr.sin_port));
        SOCKET control=socket(AF_INET,SOCK_STREAM,IPPROTO_TCP);
        require(connect(control,(sockaddr*)&addr,sizeof(addr))==0,"parent positive network control"); closesocket(control);
#else
        const std::string port="1";
#endif

        nlohmann::json evidence=nlohmann::json::array();
        fs::copy_file(fs::absolute(argv[0]),base/"skill"/"probe.exe",fs::copy_options::overwrite_existing);
        bool native_ok=false;
        for (const auto ext : {".exe", ".py", ".ps1"}) {
            server_workspace_index::SkillScriptRequest r;
            r.working_dir=(base/"skill").u8string(); r.script_path=(base/"skill"/(std::string("probe")+ext)).u8string();
            r.resource_paths={r.script_path,(base/"skill"/"permitted.txt").u8string()};
            r.args={r.script_path,port,(base/"outside.txt").u8string()};
            if (std::string(ext)==".exe") r.args={"--native-child",port,(base/"outside.txt").u8string()};
            r.timeout_ms=30000;
            const auto result=server_skill_script_isolation::run(r,(base/"private").u8string(),argv[2],argv[3]);
            require(result.confinement_receipt.value("attested",false),"child token not attested");
            require(result.confinement_receipt.value("capability_count",-1)==0,"network capability present");
            require(result.confinement_receipt.value("job_drained",false),"job not drained");
            require(result.confinement_receipt.value("staging_removed",false),"private stage not released");
            require(!fs::exists(fs::u8path(result.confinement_receipt.at("staging_root").get<std::string>())),"stage still exists");
            evidence.push_back({{"extension",ext},{"ok",result.ok},{"exit",result.exit_code},{"stdout",result.stdout_text},{"stderr",result.stderr_text},{"error",result.error},{"receipt",result.confinement_receipt}});
            std::ofstream(base/"qualification.json") << evidence.dump(2);
            std::cout<<evidence.back().dump()<<std::endl;
            if (std::string(ext)==".exe") native_ok=result.ok;
        }
#ifdef _WIN32
        closesocket(listener); WSACleanup();
#endif

        require(native_ok,"Native positive confinement failed");
        return 0;
    } catch(const std::exception & e) { std::cerr<<e.what()<<std::endl; return 1; }
}
