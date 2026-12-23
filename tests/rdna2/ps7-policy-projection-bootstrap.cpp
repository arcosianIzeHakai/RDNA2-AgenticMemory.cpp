// Qualification-only native CoreCLR host. Not selected by production execution.
// The parent owns registry policy provenance and supplies KEY_READ-only handles.
#define NOMINMAX
#include <windows.h>
#include <evntprov.h>
#include <filesystem>
#include <string>
#include <vector>
#include <iostream>
#include <stdexcept>
namespace fs = std::filesystem;
static void need(bool b, const char* s) { if (!b) throw std::runtime_error(std::string(s)+": "+std::to_string(GetLastError())); }
static std::string utf8(const std::wstring& w) { int n=WideCharToMultiByte(CP_UTF8,0,w.data(),(int)w.size(),nullptr,0,nullptr,nullptr); std::string s(n,0); WideCharToMultiByte(CP_UTF8,0,w.data(),(int)w.size(),s.data(),n,nullptr,nullptr); return s; }
int wmain(int argc, wchar_t** argv) {
  try {
    const GUID ps_provider={0xF90714A8,0x5509,0x434A,{0xBF,0x6D,0xB1,0x62,0x4C,0x8A,0x19,0xA2}};
    // A provider nobody has ever registered: if this is denied too, the denial
    // is the ETW registration facility itself, not the PowerShell provider.
    const GUID other_provider={0x6F1A3C2B,0x9D4E,0x4A7B,{0x8C,0x21,0x5E,0x0D,0x3A,0x9F,0x64,0x17}};
    REGHANDLE provider=0;
    auto etw_before=EventRegister(&ps_provider,nullptr,nullptr,&provider);
    std::cerr<<"PowerShell native ETW registration before mapping: "<<etw_before<<'\n';
    if(!etw_before)EventUnregister(provider);
    REGHANDLE other=0;
    auto etw_other=EventRegister(&other_provider,nullptr,nullptr,&other);
    std::cerr<<"Arbitrary native ETW registration before mapping: "<<etw_other<<'\n';
    if(!etw_other)EventUnregister(other);
    if(argc==2 && std::wstring(argv[1])==L"--etw-control")return etw_before?1:0;
    need(argc>=5,"policy handles, runtime, managed arguments required");
    HKEY lm=(HKEY)(uintptr_t)_wcstoui64(argv[1],nullptr,10), cu=(HKEY)(uintptr_t)_wcstoui64(argv[2],nullptr,10);
    need(RegOverridePredefKey(HKEY_LOCAL_MACHINE,lm)==ERROR_SUCCESS,"HKLM projection");
    need(RegOverridePredefKey(HKEY_CURRENT_USER,cu)==ERROR_SUCCESS,"HKCU projection");
    provider=0;auto etw_after=EventRegister(&ps_provider,nullptr,nullptr,&provider);
    std::cerr<<"PowerShell native ETW registration after mapping: "<<etw_after<<'\n';
    if(!etw_after)EventUnregister(provider);
    other=0;auto etw_other_after=EventRegister(&other_provider,nullptr,nullptr,&other);
    std::cerr<<"Arbitrary native ETW registration after mapping: "<<etw_other_after<<'\n';
    if(!etw_other_after)EventUnregister(other);
    HKEY write=nullptr;
    auto status=RegCreateKeyExW(HKEY_LOCAL_MACHINE,L"ForbiddenWrite",0,nullptr,0,KEY_WRITE,nullptr,&write,nullptr);
    if(write)RegCloseKey(write);
    need(status==ERROR_ACCESS_DENIED,"projected policy must deny write");
    std::cerr<<"Read-only per-process registry mappings installed; write denied\n";
    const fs::path runtime=argv[3];
    auto dll=LoadLibraryExW((runtime/L"coreclr.dll").c_str(),nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
    need(dll!=nullptr,"CoreCLR load");
    using initialize_t=int (__stdcall *)(const char*,const char*,int,const char**,const char**,void**,unsigned*);
    using execute_t=int (__stdcall *)(void*,unsigned,int,const char**,const char*,unsigned*);
    auto init=(initialize_t)GetProcAddress(dll,"coreclr_initialize"); auto execute=(execute_t)GetProcAddress(dll,"coreclr_execute_assembly");
    need(init&&execute,"CoreCLR exports");
    std::string tpa; for(const auto& f:fs::directory_iterator(runtime)) if(f.path().extension()==L".dll") {if(!tpa.empty())tpa+=';';tpa+=utf8(f.path().wstring());}
    auto app=utf8(runtime.wstring()); auto entry=utf8((runtime/L"pwsh.dll").wstring());
    const char* keys[]={"TRUSTED_PLATFORM_ASSEMBLIES","APP_PATHS","APP_NI_PATHS","NATIVE_DLL_SEARCH_DIRECTORIES","APP_CONTEXT_BASE_DIRECTORY"};
    const char* vals[]={tpa.c_str(),app.c_str(),app.c_str(),app.c_str(),app.c_str()};
    void* host=nullptr;unsigned domain=0; int hr=init(entry.c_str(),"BeePowerShellQualification",5,keys,vals,&host,&domain);
    if(hr<0)throw std::runtime_error("CoreCLR initialize HRESULT "+std::to_string((unsigned)hr));
    std::vector<std::string> args;for(int i=4;i<argc;i++)args.push_back(utf8(argv[i])); std::vector<const char*> ptrs;for(auto& a:args)ptrs.push_back(a.c_str());
    unsigned code=0;hr=execute(host,domain,(int)ptrs.size(),ptrs.data(),entry.c_str(),&code);
    if(hr<0)throw std::runtime_error("CoreCLR execute HRESULT "+std::to_string((unsigned)hr));
    return (int)code;
  } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 125;}
}
