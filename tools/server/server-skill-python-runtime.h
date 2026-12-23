#pragma once
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "nlohmann/json.hpp"
#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#endif

// CPython's DLL carries a process/UI activation-context manifest. Windows SxS
// consults an LPAC-inaccessible machine registry key before loading that DLL.
// Only the byte-exact reviewed CPython manifest is removable, only from the
// invocation's private copy. Never grant registry access or modify an install.
namespace server_skill_python_runtime {
#ifdef _WIN32
inline std::string digest(const void * bytes, size_t size) {
    BCRYPT_ALG_HANDLE a=nullptr; BCRYPT_HASH_HANDLE h=nullptr; unsigned char d[32];
    bool ok=BCryptOpenAlgorithmProvider(&a,BCRYPT_SHA256_ALGORITHM,nullptr,0)>=0;
    if(ok) ok=BCryptCreateHash(a,&h,nullptr,0,nullptr,0,0)>=0;
    if(ok) ok=size<=0xffffffffULL && BCryptHashData(h,(PUCHAR)bytes,(ULONG)size,0)>=0 && BCryptFinishHash(h,d,32,0)>=0;
    if(h) BCryptDestroyHash(h); if(a) BCryptCloseAlgorithmProvider(a,0);
    if(!ok) throw std::runtime_error("Python manifest digest failed");
    const char * hex="0123456789abcdef"; std::string s;
    for(auto b:d) {s+=hex[b>>4];s+=hex[b&15];} return s;
}
inline BOOL CALLBACK languages(HMODULE,LPCWSTR,LPCWSTR,WORD language,LONG_PTR out) {
    reinterpret_cast<std::vector<WORD>*>(out)->push_back(language); return TRUE;
}
inline nlohmann::json executable_sections(const std::filesystem::path & file) {
    std::ifstream stream(file,std::ios::binary);
    auto read=[&](void * out,size_t size) { if(!stream.read((char*)out,size)) throw std::runtime_error("Python PE inspection failed"); };
    IMAGE_DOS_HEADER dos{}; read(&dos,sizeof(dos));
    if(dos.e_magic!=IMAGE_DOS_SIGNATURE || dos.e_lfanew<0) throw std::runtime_error("invalid Python PE header");
    stream.seekg(dos.e_lfanew); DWORD signature=0; read(&signature,sizeof(signature));
    IMAGE_FILE_HEADER header{}; read(&header,sizeof(header));
    if(signature!=IMAGE_NT_SIGNATURE || !header.NumberOfSections || header.NumberOfSections>96) throw std::runtime_error("invalid Python PE sections");
    const auto section_table=(uint64_t)dos.e_lfanew+sizeof(DWORD)+sizeof(header)+header.SizeOfOptionalHeader;
    const auto file_size=std::filesystem::file_size(file);
    nlohmann::json result=nlohmann::json::array();
    for(unsigned i=0;i<header.NumberOfSections;++i) {
        stream.seekg(section_table+i*sizeof(IMAGE_SECTION_HEADER)); IMAGE_SECTION_HEADER section{}; read(&section,sizeof(section));
        if(!(section.Characteristics&IMAGE_SCN_MEM_EXECUTE)) continue;
        if(!section.SizeOfRawData || section.PointerToRawData>file_size || section.SizeOfRawData>file_size-section.PointerToRawData)
            throw std::runtime_error("invalid Python executable section bounds");
        std::vector<char> data(section.SizeOfRawData); stream.seekg(section.PointerToRawData); read(data.data(),data.size());
        std::string name((const char*)section.Name,8); name.resize(name.find('\0')==std::string::npos?8:name.find('\0'));
        result.push_back({{"name",name},{"bytes",data.size()},{"sha256",digest(data.data(),data.size())}});
    }
    return result;
}
inline bool prepare_dll(const std::filesystem::path & file) {
    HMODULE m=LoadLibraryExW(file.c_str(),nullptr,LOAD_LIBRARY_AS_DATAFILE_EXCLUSIVE|LOAD_LIBRARY_AS_IMAGE_RESOURCE);
    if(!m) throw std::runtime_error("Python manifest inspection failed");
    std::vector<WORD> langs;
    const bool enumerated=EnumResourceLanguagesW(m,MAKEINTRESOURCEW(24),MAKEINTRESOURCEW(2),languages,(LONG_PTR)&langs)!=FALSE;
    if(!enumerated) {
        auto error=GetLastError(); FreeLibrary(m);
        if(error==ERROR_RESOURCE_TYPE_NOT_FOUND || error==ERROR_RESOURCE_NAME_NOT_FOUND) return false;
        throw std::runtime_error("Python manifest language inspection failed");
    }
    bool approved=!langs.empty();
    for(auto lang:langs) {
        HRSRC r=FindResourceExW(m,MAKEINTRESOURCEW(24),MAKEINTRESOURCEW(2),lang);
        auto size=r?SizeofResource(m,r):0;
        auto data=r?LockResource(LoadResource(m,r)):nullptr;
        // Official installed CPython 3.15 manifest, 1499 bytes: asInvoker,
        // OS compatibility, longPathAware, Windows Common-Controls 6 only.
        approved=approved && data && size==1499 && digest(data,size)=="a6bfbf8d5bca6033c9eac8aa511bf4d7d6655f6c9a6046e63c3dc57b10ff3902";
    }
    FreeLibrary(m);
    if(!approved) throw std::runtime_error("unreviewed Python DLL activation-context manifest; LPAC execution refused");
    HANDLE update=BeginUpdateResourceW(file.c_str(),FALSE);
    if(!update) throw std::runtime_error("private Python DLL resource update failed");
    for(auto lang:langs) if(!UpdateResourceW(update,MAKEINTRESOURCEW(24),MAKEINTRESOURCEW(2),lang,nullptr,0)) {
        EndUpdateResourceW(update,TRUE); throw std::runtime_error("private Python DLL manifest removal failed");
    }
    if(!EndUpdateResourceW(update,FALSE)) throw std::runtime_error("private Python DLL manifest commit failed");
    m=LoadLibraryExW(file.c_str(),nullptr,LOAD_LIBRARY_AS_DATAFILE_EXCLUSIVE|LOAD_LIBRARY_AS_IMAGE_RESOURCE);
    if(!m) throw std::runtime_error("private Python DLL post-update inspection failed");
    const bool absent=FindResourceW(m,MAKEINTRESOURCEW(2),MAKEINTRESOURCEW(24))==nullptr;
    FreeLibrary(m);
    if(!absent) throw std::runtime_error("private Python DLL manifest still present");
    return true;
}
template<class Copier> inline void prepare(const std::filesystem::path & runtime, Copier & copy) {
    for(auto & entry:copy.manifest) {
        auto file=std::filesystem::u8path(entry.at("staged").template get<std::string>());
        auto name=file.filename().u8string();
        const bool python_dll=file.parent_path()==runtime && name.rfind("python3",0)==0 && file.extension()==L".dll";
        const bool extension=file.parent_path()==runtime/"DLLs" && file.extension()==L".pyd";
        if(!python_dll && !extension) continue;
        const auto code_before=executable_sections(file);
        if(prepare_dll(file)) {
            const auto code_after=executable_sections(file);
            if(code_before!=code_after) throw std::runtime_error("private Python DLL executable sections changed");
            entry["source_sha256"]=entry.at("sha256");
            entry["source_bytes"]=entry.at("bytes");
            entry["sha256"]=Copier::sha256(file); entry["bytes"]=std::filesystem::file_size(file);
            entry["transformation"]="remove-reviewed-cpython-dll-activation-context-v1";
            entry["removed_manifest_sha256"]="a6bfbf8d5bca6033c9eac8aa511bf4d7d6655f6c9a6046e63c3dc57b10ff3902";
            entry["verified_unchanged_executable_sections"]=code_after;
        }
    }
}
#else
template<class Copier> inline void prepare(const std::filesystem::path &, Copier &) {
    throw std::runtime_error("Python LPAC preparation requires Windows");
}
#endif
}
