#pragma once
// Exploratory fixture, intentionally separate from production launcher.
// This narrow snapshot only establishes whether Windows accepts the mapping.
// It does not establish completeness of PowerShell/Windows security policy.
#include <windows.h>
#include <aclapi.h>
#include <string>
#include <stdexcept>
struct ps7_projection_fixture {
    HKEY root=nullptr, lm=nullptr, cu=nullptr;
    std::wstring name;
    static void ck(LSTATUS s,const char* what) { if(s)throw std::runtime_error(std::string(what)+": "+std::to_string(s)); }
    static void snapshot(HKEY src,HKEY dest,const wchar_t* path) {
        HKEY from=nullptr,to=nullptr;
        auto s=RegOpenKeyExW(src,path,0,KEY_READ|KEY_WOW64_64KEY,&from);
        if(s==ERROR_FILE_NOT_FOUND || s==ERROR_PATH_NOT_FOUND)return;
        ck(s,"authoritative policy read");
        s=RegCreateKeyExW(dest,path,0,nullptr,REG_OPTION_VOLATILE,KEY_ALL_ACCESS,nullptr,&to,nullptr);
        if(!s)s=RegCopyTreeW(from,nullptr,to);
        if(to)RegCloseKey(to);RegCloseKey(from);ck(s,"authoritative policy copy");
    }
    ps7_projection_fixture(PSID user,PSID package) {
        name=L"Software\\BeePowerShellPolicyQualification-"+std::to_wstring(GetCurrentProcessId())+L"-"+std::to_wstring(GetTickCount64());
        EXPLICIT_ACCESSW ea[2]={};PSID sids[]={user,package};
        for(int i=0;i<2;i++){ea[i].grfAccessPermissions=i?KEY_READ:KEY_ALL_ACCESS;ea[i].grfAccessMode=SET_ACCESS;ea[i].grfInheritance=SUB_CONTAINERS_AND_OBJECTS_INHERIT;ea[i].Trustee.TrusteeForm=TRUSTEE_IS_SID;ea[i].Trustee.ptstrName=(LPWSTR)sids[i];}
        PACL acl=nullptr;ck(SetEntriesInAclW(2,ea,nullptr,&acl),"private registry DACL");
        SECURITY_DESCRIPTOR sd;InitializeSecurityDescriptor(&sd,SECURITY_DESCRIPTOR_REVISION);SetSecurityDescriptorDacl(&sd,TRUE,acl,FALSE);
        SetSecurityDescriptorControl(&sd,SE_DACL_PROTECTED,SE_DACL_PROTECTED);
        SECURITY_ATTRIBUTES sa={sizeof(sa),&sd,FALSE};
        auto s=RegCreateKeyExW(HKEY_CURRENT_USER,name.c_str(),0,nullptr,REG_OPTION_VOLATILE,KEY_ALL_ACCESS,&sa,&root,nullptr);LocalFree(acl);ck(s,"private volatile root");
        for(auto hive:{L"LM",L"CU"}) {
            HKEY h=nullptr;ck(RegCreateKeyExW(root,hive,0,nullptr,REG_OPTION_VOLATILE,KEY_ALL_ACCESS,nullptr,&h,nullptr),"private hive");
            HKEY software=nullptr;ck(RegCreateKeyExW(h,L"Software\\Policies\\Microsoft",0,nullptr,REG_OPTION_VOLATILE,KEY_ALL_ACCESS,nullptr,&software,nullptr),"private policy parents");RegCloseKey(software);
            auto src=std::wstring(hive)==L"LM"?HKEY_LOCAL_MACHINE:HKEY_CURRENT_USER;
            for(auto path:{L"SOFTWARE\\Policies\\Microsoft\\PowerShellCore",L"SOFTWARE\\Policies\\Microsoft\\Windows\\PowerShell",L"SOFTWARE\\Policies\\Microsoft\\Windows\\EventLog\\ProtectedEventLogging"}) snapshot(src,h,path);
            RegCloseKey(h);
        }
        HKEY readonly=nullptr;
        for(auto hive:{L"LM",L"CU"}) {
            ck(RegOpenKeyExW(root,hive,0,KEY_READ,&readonly),"private read-only handle");
            HANDLE dup=nullptr;
            if(!DuplicateHandle(GetCurrentProcess(),readonly,GetCurrentProcess(),&dup,0,TRUE,DUPLICATE_SAME_ACCESS)) {RegCloseKey(readonly);throw std::runtime_error("registry handle inheritance: "+std::to_string(GetLastError()));}
            RegCloseKey(readonly);(std::wstring(hive)==L"LM"?lm:cu)=(HKEY)dup;
        }
    }
    ~ps7_projection_fixture() {if(lm)RegCloseKey(lm);if(cu)RegCloseKey(cu);if(root){RegDeleteTreeW(root,nullptr);RegCloseKey(root);RegDeleteKeyW(HKEY_CURRENT_USER,name.c_str());}}
};
