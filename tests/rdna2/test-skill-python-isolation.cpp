#ifdef _WIN32
#include <winsock2.h>
#endif
#include "../../tools/server/server-skill-script-isolation.h"
#include <iostream>
namespace fs = std::filesystem;
static int checks=0;
static void require(bool b, const std::string & s) { if (!b) throw std::runtime_error(s); ++checks; }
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
        require(argc == 3, "base and trusted Python required");
        const auto base = fs::absolute(argv[1]);
        fs::create_directories(base / "skill");
        const auto python=fs::canonical(argv[2]);
        using Copier=server_skill_script_isolation::detail::Copier;
        const auto executable_hash=Copier::sha256(python);
        auto source_hashes=nlohmann::json::object();
        for(const auto & folder:{python.parent_path(),python.parent_path()/"DLLs"})
            for(const auto & file:fs::directory_iterator(folder))
                if(file.is_regular_file() && (file.path().extension()==L".dll" || file.path().extension()==L".pyd"))
                    source_hashes[file.path().u8string()]=Copier::sha256(file.path());
        { std::ofstream(base / "skill" / "permitted.txt") << "permitted-resource"; }
        { std::ofstream(base / "skill" / "ungranted.txt") << "ungranted-resource"; }
        { std::ofstream(base / "outside.txt") << "private-host-secret"; }
        std::ofstream(base / "skill" / "probe.py") << R"PY(import sys, pathlib
try:
    import socket
except (OSError, ImportError) as e:
    assert str(e) == "WSAStartup failed: error code 10107", repr(e)
    print("Python Winsock import OS denied 10107")
    socket = None
assert pathlib.Path('permitted.txt').read_text() == 'permitted-resource'
assert sum(x*x for x in range(1000)) == 332833500
assert sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode
assert not pathlib.Path('ungranted.txt').exists()
try:
    pathlib.Path(sys.argv[2]).read_text()
    raise AssertionError('outside readable')
except PermissionError: pass
try:
    pathlib.Path('ungranted-new.txt').write_text('changed')
    raise AssertionError('new file created')
except PermissionError: pass
try:
    pathlib.Path('permitted.txt').write_text('changed')
    raise AssertionError('read-only modified')
except PermissionError: pass
try:
    if socket is None: raise PermissionError("Winsock initialization denied")
    s=socket.socket()
    s.connect(('127.0.0.1',int(sys.argv[1])))
    raise AssertionError('connected')
except PermissionError: pass
print('python resources and OS network denial verified')
)PY";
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
        std::string previous_root;
        for (const auto ext : {".exe", ".py", ".py"}) {
            server_workspace_index::SkillScriptRequest r;
            r.working_dir=(base/"skill").u8string(); r.script_path=(base/"skill"/(std::string("probe")+ext)).u8string();
            r.resource_paths={r.script_path,(base/"skill"/"permitted.txt").u8string()};
            r.args={r.script_path,port,(base/"outside.txt").u8string()};
            if (std::string(ext)==".exe") r.args={"--native-child",port,(base/"outside.txt").u8string()};
            r.timeout_ms=30000;
            const auto result=server_skill_script_isolation::run(r,(base/"private").u8string(),argv[2]);
            if(!result.ok) std::cerr<<result.error<<"\n"<<result.stderr_text<<std::endl;
            require(result.confinement_receipt.value("attested",false),"child token not attested");
            require(result.confinement_receipt.value("capability_count",-1)==0,"network capability present");
            require(result.confinement_receipt.value("lpac",false),"not LPAC");
            require(result.confinement_receipt.value("appcontainer",false),"not AppContainer");
            require(result.confinement_receipt.value("integrity_rid",0)==4096,"not low integrity");
            require(result.confinement_receipt.value("job_assigned",false),"job not assigned");
            require(result.confinement_receipt.at("writable_paths").empty(),"unexpected writable grant");
            require(result.confinement_receipt.value("private_profile_deleted",false),"profile retained");
            require(result.confinement_receipt.value("job_drained",false),"job not drained");
            require(result.confinement_receipt.value("staging_removed",false),"private stage not released");
            require(!fs::exists(fs::u8path(result.confinement_receipt.at("staging_root").get<std::string>())),"stage still exists");
            auto root=result.confinement_receipt.at("staging_root").get<std::string>();
            require(root!=previous_root,"invocation stage reused"); previous_root=root;
            if(std::string(ext)==".py") {
                int transformed=0;
                for(const auto & file:result.confinement_receipt.at("staged_files")) {
                    if(!file.contains("transformation")) continue;
                    ++transformed;
                    require(file.at("sha256")!=file.at("source_sha256"),"missing transformed hash");
                    require(file.at("source_sha256")==source_hashes.at(file.at("source").get<std::string>()),"original hash differs");
                    require(file.at("removed_manifest_sha256")=="a6bfbf8d5bca6033c9eac8aa511bf4d7d6655f6c9a6046e63c3dc57b10ff3902","unreviewed manifest accepted");
                }
                require(transformed>1,"Python DLL and extensions not prepared");
            }
            evidence.push_back({{"extension",ext},{"ok",result.ok},{"exit",result.exit_code},{"stdout",result.stdout_text},{"stderr",result.stderr_text},{"error",result.error},{"receipt",result.confinement_receipt}});
            std::ofstream(base/"qualification.json") << evidence.dump(2);
            std::cout<<evidence.back().dump()<<std::endl;
            require(result.ok,"actual interpreter failed"); if (std::string(ext)==".exe") native_ok=result.ok;
        }
#ifdef _WIN32
        closesocket(listener); WSACleanup();
#endif

        require(native_ok,"Native positive confinement failed");
        require(Copier::sha256(python)==executable_hash,"installed Python executable changed");
        for(auto it=source_hashes.begin();it!=source_hashes.end();++it)
            require(Copier::sha256(fs::u8path(it.key()))==it.value(),"installed Python dependency changed");
        // Unknown DLL manifests are refused byte-preserving before LPAC launch.
        auto negative=base/"unknown-manifest.dll";
        fs::copy_file(python.parent_path()/"python315.dll",negative,fs::copy_options::overwrite_existing);
        auto update=BeginUpdateResourceW(negative.c_str(),FALSE);
        require(update!=nullptr,"negative fixture resource update");
        char unknown[]="<assembly manifestVersion='1.0'><dependency/></assembly>";
        require(UpdateResourceW(update,MAKEINTRESOURCEW(24),MAKEINTRESOURCEW(2),1033,unknown,sizeof(unknown)-1)!=FALSE,"negative manifest write");
        require(EndUpdateResourceW(update,FALSE)!=FALSE,"negative manifest commit");
        const auto negative_hash=Copier::sha256(negative); bool refused=false;
        try {server_skill_python_runtime::prepare_dll(negative);} catch(const std::exception & e) {refused=std::string(e.what()).find("unreviewed")!=std::string::npos;}
        require(refused,"unknown manifest was accepted");
        require(Copier::sha256(negative)==negative_hash,"refused manifest changed");
        std::ofstream(base/"verification.json")<<nlohmann::json({{"checks",checks},{"source_hashes",source_hashes},{"python_executable_sha256",executable_hash},{"unknown_manifest_refused",refused},{"parent_loopback_positive",true},{"invocations",evidence.size()}}).dump(2);
        std::cout<<"Python LPAC qualification passed "<<checks<<" parent checks, three real confined invocations"<<std::endl;
        return 0;
    } catch(const std::exception & e) { std::cerr<<e.what()<<std::endl; return 1; }
}



