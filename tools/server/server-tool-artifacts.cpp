#include "server-tool-artifacts.h"
#include "server-tool-isolation.h"
#include "server-tool-plan.h"
#include "hash/hash.h"
#include <algorithm>
#include <atomic>
#include <fstream>
#include <stdexcept>
#include <cctype>
#include <cstdlib>
#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#include <wincrypt.h>
#include <bcrypt.h>
#endif

namespace server_tool_artifacts {
namespace {
namespace fs = std::filesystem;
using json = nlohmann::json;
using namespace server_tool_evolution;
std::atomic<uint64_t> sequence{0};
std::string sha(const std::string & s) { return hash_sha256_hex(s.data(), s.size()); }
std::string nonce() {
#if defined(_WIN32)
    std::string data(16,'\0');
    if(BCryptGenRandom(nullptr,reinterpret_cast<PUCHAR>(&data[0]),static_cast<ULONG>(data.size()),BCRYPT_USE_SYSTEM_PREFERRED_RNG)<0) throw std::runtime_error("private build entropy unavailable");
    return sha(data).substr(0,32);
#else
    return std::to_string(++sequence);
#endif
}
std::string mac(const std::string & key,const std::string & data) {
    std::string inner(64,'\x36'),outer(64,'\x5c');
    for(size_t i=0;i<key.size();++i) {inner[i]^=key[i];outer[i]^=key[i];}
    const auto digest=hash_sha256((inner+data).data(),inner.size()+data.size());
    outer.append(reinterpret_cast<const char *>(digest.data()),digest.size()); return sha(outer);
}
bool hex(const std::string & s) { return s.size()==64 && std::all_of(s.begin(),s.end(),[](char c){return (c>='0'&&c<='9')||(c>='a'&&c<='f');}); }
bool fail(std::string & e, const std::string & s) { e=s; return false; }
bool contains_path(const fs::path & parent,const fs::path & child) {
    auto a=parent.lexically_normal().u8string(),b=child.lexically_normal().u8string();
    std::replace(a.begin(),a.end(),'\\','/'); std::replace(b.begin(),b.end(),'\\','/');
    std::transform(a.begin(),a.end(),a.begin(),[](unsigned char c){return static_cast<char>(std::tolower(c));});
    std::transform(b.begin(),b.end(),b.begin(),[](unsigned char c){return static_cast<char>(std::tolower(c));});
    return a==b || (b.size()>a.size() && b.compare(0,a.size(),a)==0 && b[a.size()]=='/');
}
void plain(const fs::path & p) {
    if (!p.is_absolute()) throw std::runtime_error("artifact path must be absolute");
    for (auto q=p; !q.empty(); q=q.parent_path()) {
#if defined(_WIN32)
        const auto a=GetFileAttributesW(q.c_str());
        if(a!=INVALID_FILE_ATTRIBUTES && (a&FILE_ATTRIBUTE_REPARSE_POINT)) throw std::runtime_error("artifact path traverses a reparse point");
#else
        if(fs::is_symlink(fs::symlink_status(q))) throw std::runtime_error("artifact path traverses a symlink");
#endif
        if(q==q.parent_path()) break;
    }
}
std::string bytes(const fs::path & p) {
    plain(p);
    const auto n=fs::file_size(p);
    if(n>256ULL*1024*1024) throw std::runtime_error("artifact input exceeds file limit");
    std::ifstream f(p,std::ios::binary); std::string s(static_cast<size_t>(n),'\0');
    if(!f || (n && !f.read(&s[0],static_cast<std::streamsize>(n)))) throw std::runtime_error("artifact input read failed");
    return s;
}
std::string file_sha(const fs::path & p) { return sha(bytes(p)); }
void write_new(const fs::path & p,const std::string & s) {
    plain(p); fs::create_directories(p.parent_path()); plain(p.parent_path());
#if defined(_WIN32)
    HANDLE h=CreateFileW(p.c_str(),GENERIC_WRITE,0,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);
    if(h==INVALID_HANDLE_VALUE) throw std::runtime_error("exclusive artifact write failed");
    DWORD n=0; const bool ok=s.size()<=MAXDWORD && WriteFile(h,s.data(),static_cast<DWORD>(s.size()),&n,nullptr) && n==s.size() && FlushFileBuffers(h);
    CloseHandle(h); if(!ok) throw std::runtime_error("artifact write failed");
#else
    if(fs::exists(p)) throw std::runtime_error("artifact already exists");
    std::ofstream f(p,std::ios::binary); f.write(s.data(),s.size()); if(!f) throw std::runtime_error("artifact write failed");
#endif
}
void pin_copy(const fs::path & src,const fs::path & dst,std::map<std::string,std::string> & pins) {
    const auto data=bytes(src), digest=sha(data);
    plain(dst); fs::create_directories(dst.parent_path());
    if(fs::exists(dst)) { if(file_sha(dst)!=digest) throw std::runtime_error("trusted staging identity mismatch"); }
    else write_new(dst,data);
    if(file_sha(src)!=digest || file_sha(dst)!=digest) throw std::runtime_error("trusted staging changed during copy");
    pins[dst.u8string()]=digest;
}
void tree(const fs::path & src,const fs::path & dst,std::map<std::string,std::string> & pins) {
    plain(src);
    for(const auto & ent:fs::recursive_directory_iterator(src)) {
        plain(ent.path());
        if(ent.is_regular_file()) pin_copy(ent.path(),dst/fs::relative(ent.path(),src),pins);
    }
}
bool source_valid(const candidate & c,std::string & e) {
    if(c.source.empty() || c.source.size()>256*1024 || c.source.find('\0')!=std::string::npos || !hex(c.content_sha256) ||
       sha(c.source)!=c.source_sha256) return fail(e,"source or candidate binding is invalid");
    std::string low=c.source; std::transform(low.begin(),low.end(),low.begin(),[](unsigned char c){return static_cast<char>(std::tolower(c));});
    // Same destructive sequence gate as validate_code_ast. Syntax parsing must
    // remain inside isolation; that legacy helper starts a host parser.
    for(const char * pattern:{"rm -rf /","rm -rf /*","format c:","remove-item -recurse -force c:\\","del /f /s /q c:\\",":(){ :|:& };:","dd if=/dev/zero of=/dev/"})
        if(low.find(pattern)!=std::string::npos) return fail(e,"source contains a forbidden destructive sequence");
    if(c.capability!="read_only" && !server_tool_plan::capability(c.capability)) return fail(e,"undeclared or unsupported native planner capability");
    return true;
}
}

bool discover_trusted_options(options & o,std::string & error) {
    try {
        auto env=[](const char * name){const auto p=std::getenv(name);return p?std::string(p):std::string();};
        for(auto pair:{std::make_pair(&o.llvm_root,"LLAMA_TOOL_LLVM_ROOT"),{&o.msvc_root,"LLAMA_TOOL_MSVC_ROOT"},{&o.sdk_root,"LLAMA_TOOL_SDK_ROOT"},{&o.sdk_version,"LLAMA_TOOL_SDK_VERSION"},{&o.nlohmann_header,"LLAMA_TOOL_JSON_HEADER"}})
            if(pair.first->empty()) *pair.first=env(pair.second);
#if defined(_WIN32)
        if(o.llvm_root.empty()) {
            wchar_t buf[32768]; const DWORD n=GetModuleFileNameW(nullptr,buf,32768);
            if(n && n<32768) for(auto p=fs::path(std::wstring(buf,n)).parent_path(); !p.empty(); p=p.parent_path()) {
                for(const auto & candidate:{p/"llvm",p/"lib"/"llvm"})
                    if(fs::exists(candidate/"bin"/"clang.exe")) {o.llvm_root=candidate.u8string();break;}
                if(!o.llvm_root.empty() || p==p.parent_path()) break;
            }
        }
        const auto pf=env("ProgramFiles(x86)");
        if(o.msvc_root.empty() && !pf.empty()) {
            const auto vs=fs::u8path(pf)/"Microsoft Visual Studio";
            if(fs::exists(vs)) for(const auto & version:fs::directory_iterator(vs)) if(version.is_directory())
                for(const auto & edition:fs::directory_iterator(version.path())) if(edition.is_directory()) {
                    const auto tools=edition.path()/"VC"/"Tools"/"MSVC";
                    if(fs::exists(tools)) for(const auto & tool:fs::directory_iterator(tools))
                        if(fs::exists(tool.path()/"include"/"vector") && tool.path().u8string()>o.msvc_root) o.msvc_root=tool.path().u8string();
                }
        }
        if(o.sdk_root.empty() && !pf.empty()) o.sdk_root=(fs::u8path(pf)/"Windows Kits"/"10").u8string();
#endif
        if(o.sdk_version.empty() && fs::exists(fs::u8path(o.sdk_root)/"Include"))
            for(const auto & v:fs::directory_iterator(fs::u8path(o.sdk_root)/"Include"))
                if(fs::exists(v.path()/"ucrt"/"stdio.h") && v.path().filename().u8string()>o.sdk_version) o.sdk_version=v.path().filename().u8string();
        if(o.llvm_root.empty() || o.msvc_root.empty() || o.sdk_root.empty() || o.sdk_version.empty() || o.nlohmann_header.empty())
            return fail(error,"trusted toolchain/header location unresolved; configure LLAMA_TOOL_* operator paths");
        for(const auto & p:{fs::u8path(o.llvm_root)/"bin"/"clang.exe",fs::u8path(o.llvm_root)/"bin"/"lld.exe",fs::u8path(o.msvc_root)/"include"/"vector",fs::u8path(o.sdk_root)/"Include"/o.sdk_version/"ucrt"/"stdio.h",fs::u8path(o.nlohmann_header)})
            if(!fs::is_regular_file(p)) return fail(error,"trusted toolchain input does not exist"); else plain(p);
        return true;
    } catch(const std::exception & ex) { return fail(error,ex.what()); }
}

manager::manager(options config):config_(std::move(config)) {
    root_=fs::u8path(config_.private_root).lexically_normal();
    if(!root_.is_absolute() || root_.u8string().size()<4 || root_==root_.root_path() || root_.u8string().find("..")!=std::string::npos)
        throw std::runtime_error("private artifact root must be a dedicated absolute local directory");
#if defined(_WIN32)
    if(root_.native().size()<3 || root_.native()[1]!=L':' || GetDriveTypeW(root_.root_path().c_str())!=DRIVE_FIXED)
        throw std::runtime_error("private artifact root must use a local fixed volume");
#endif
    plain(root_); fs::create_directories(root_); plain(root_);
#if defined(_WIN32)
    root_lock_=CreateFileW((root_/"parent.lock").c_str(),GENERIC_READ|GENERIC_WRITE,0,nullptr,OPEN_ALWAYS,FILE_ATTRIBUTE_NORMAL,nullptr);
    if(root_lock_==INVALID_HANDLE_VALUE) {root_lock_=nullptr;throw std::runtime_error("private artifact root already has an active owner");}
#endif
    try {
        // Keep the sandbox name short: fixture/user roots are already deep,
        // and CreateProcessW fails (ERROR_DIRECTORY) once the compiler's
        // working directory crosses MAX_PATH.
        sandbox_=config_.isolation_root.empty() ? root_.parent_path()/(".ri-"+sha(root_.u8string()).substr(0,8)) : fs::u8path(config_.isolation_root).lexically_normal();
        if(!sandbox_.is_absolute() || sandbox_==sandbox_.root_path() || contains_path(sandbox_,root_) || contains_path(root_,sandbox_) || sandbox_.root_path()!=root_.root_path())
            throw std::runtime_error("native isolation stage must be a separate dedicated directory on the configured data volume");
        plain(sandbox_);
        const auto marker=sandbox_/"rdna2-stage-owner.json";
        const auto ownership=json{{"purpose","rdna2-native-isolation-stage-v1"},{"scope_sha256",sha(root_.u8string())},{"durable_root",root_.u8string()}}.dump();
        if(fs::exists(sandbox_)) {
            if(!fs::is_regular_file(marker) || bytes(marker)!=ownership) throw std::runtime_error("existing isolation directory lacks this durable scope's exact ownership marker");
        } else {fs::create_directories(sandbox_);plain(sandbox_);write_new(marker,ownership);}
        staging_=sandbox_/"trusted"; worker_=staging_/"worker"/"llama-tool-worker.exe";
        std::string error; if(!load_proofs(error)) throw std::runtime_error(error);
    } catch(...) {
#if defined(_WIN32)
        CloseHandle(root_lock_); root_lock_=nullptr;
#endif
        throw;
    }
}
manager::~manager() {
#if defined(_WIN32)
    if(root_lock_) CloseHandle(root_lock_);
    if(!proof_key_.empty()) SecureZeroMemory(&proof_key_[0],proof_key_.size());
#endif
}
bool manager::load_proofs(std::string & error) {
#if defined(_WIN32)
    try {
        const auto dir=root_/"parent-proofs"; fs::create_directories(dir); plain(dir);
        const auto path=dir/"key.dpapi";
        if(fs::exists(path)) {
            auto data=bytes(path); DATA_BLOB in{static_cast<DWORD>(data.size()),reinterpret_cast<BYTE *>(&data[0])},out{};
            if(!CryptUnprotectData(&in,nullptr,nullptr,nullptr,nullptr,CRYPTPROTECT_UI_FORBIDDEN,&out)) return fail(error,"parent proof key cannot be decrypted");
            proof_key_.assign(reinterpret_cast<const char *>(out.pbData),out.cbData); LocalFree(out.pbData);
        } else {
            proof_key_.resize(32); if(BCryptGenRandom(nullptr,reinterpret_cast<PUCHAR>(&proof_key_[0]),32,BCRYPT_USE_SYSTEM_PREFERRED_RNG)<0) return fail(error,"parent proof entropy unavailable");
            DATA_BLOB in{32,reinterpret_cast<BYTE *>(&proof_key_[0])},out{};
            if(!CryptProtectData(&in,L"RDNA2 native tool receipts",nullptr,nullptr,nullptr,CRYPTPROTECT_UI_FORBIDDEN,&out)) return fail(error,"parent proof key protection failed");
            std::string protected_key(reinterpret_cast<const char *>(out.pbData),out.cbData); LocalFree(out.pbData); write_new(path,protected_key);
        }
        if(proof_key_.size()!=32) return fail(error,"invalid parent proof key");
        for(const auto & entry:fs::directory_iterator(dir)) if(entry.path().extension()==".json") {
            const auto envelope=json::parse(bytes(entry.path())); const auto payload=envelope.at("payload");
            if(envelope.at("mac")!=mac(proof_key_,root_.u8string()+"\n"+payload.dump())) return fail(error,"durable parent proof authentication failed");
            const auto kind=payload.at("kind").get<std::string>();
            if(kind=="artifact") {
                artifact a; a.path=fs::u8path(payload.at("path").get<std::string>()); a.hash=payload.at("hash"); a.compiler_hash=payload.at("compiler_hash"); a.worker_hash=payload.at("worker_hash"); a.build=payload.at("build");
                if(a.path!=root_/"artifacts"/a.hash/"extension.dll") return fail(error,"durable artifact path differs from content address");
                artifacts_[payload.at("candidate").get<std::string>()]=std::move(a);
            } else if(kind=="replay") { const auto r=payload.at("receipt"); authenticated_replays_[sha(r.dump())]=r; }
            else if(kind=="promotion") { const auto r=payload.at("receipt"); authenticated_promotions_[sha(r.dump())]=r; }
            else if(kind=="reservation") { reservations_[payload.at("reservation_id").get<std::string>()]=payload; }
            else if(kind=="completion" || kind=="recovery" || kind=="invocation") { /* authenticated audit only; fresh OS recovery is mandatory */ }
            else return fail(error,"unknown durable parent proof kind");
        }
        return true;
    } catch(const std::exception & ex) { return fail(error,ex.what()); }
#else
    return fail(error,"native artifact proof store requires Windows DPAPI");
#endif
}
void manager::save_proof(const std::string & kind,const json & value) {
    json payload=value; payload["kind"]=kind;
    const auto envelope=json{{"payload",payload},{"mac",mac(proof_key_,root_.u8string()+"\n"+payload.dump())}}.dump();
    const auto path=root_/"parent-proofs"/(sha(envelope)+".json");
    if(fs::exists(path)) {if(bytes(path)!=envelope) throw std::runtime_error("parent proof identity collision"); return;}
    const auto temp=root_/"parent-proofs"/(sha(envelope)+".tmp"); write_new(temp,envelope);
    fs::rename(temp,path);
}
server_tool_isolation::Result manager::launch(const candidate & c,const server_tool_isolation::Request & request) {
    server_tool_isolation::Result result;
    try {
        const auto job=server_tool_isolation::named_job_for_root(sandbox_.u8string());
        json reservation={{"reservation_id",nonce()},{"candidate_sha256",c.content_sha256},{"fixtures_sha256",c.fixtures_sha256},
            {"candidate_id",c.id},{"candidate_version",c.version},
            {"scope_sha256",sha(root_.u8string())},{"sandbox",sandbox_.u8string()},{"job_name",job},{"policy","creation-time-job-list-v1"},
            {"profile_name",server_tool_isolation::named_profile_for_root(sandbox_.u8string())},
            {"executable_sha256",file_sha(fs::u8path(request.exe))},{"argv_sha256",sha(json(request.argv).dump())}};
        save_proof("reservation",reservation); reservation["kind"]="reservation";
        reservations_[reservation.at("reservation_id").get<std::string>()]=reservation;
        result=server_tool_isolation::run(request);
        const auto cleanup=server_tool_isolation::recover(sandbox_.u8string());
        if(!cleanup.ok) {result.ok=false;result.error="isolated job cleanup could not be verified: "+cleanup.error;return result;}
        result.receipt["job_cleanup"]=cleanup.receipt;
        result.receipt["reservation_sha256"]=sha(reservation.dump());
        save_proof("completion",{{"reservation_id",reservation.at("reservation_id")},{"cleanup",cleanup.receipt}});
        return result;
    } catch(const std::exception & ex) { result.ok=false;result.error=ex.what();return result; }
}
bool manager::stage(std::string & error) {
    try {
        if(staged_) {
            for(const auto & p:trusted_files_) if(file_sha(fs::u8path(p.first))!=p.second) return fail(error,"trusted staging hash mismatch");
            return true;
        }
        if(!discover_trusted_options(config_,error)) return false;
        const auto llvm=fs::u8path(config_.llvm_root), msvc=fs::u8path(config_.msvc_root), sdk=fs::u8path(config_.sdk_root);
        for(const auto * name:{"clang.exe","lld.exe"}) pin_copy(llvm/"bin"/name,staging_/"bin"/name,trusted_files_);
#if defined(_WIN32)
        wchar_t sys[MAX_PATH]; if(!GetSystemDirectoryW(sys,MAX_PATH)) return fail(error,"system runtime directory unavailable");
        for(const auto * name:{"msvcp140.dll","vcruntime140.dll","vcruntime140_1.dll"}) pin_copy(fs::path(sys)/name,staging_/"bin"/name,trusted_files_);
#endif
        tree(msvc/"include",staging_/"include"/"msvc",trusted_files_);
        tree(sdk/"Include"/config_.sdk_version/"ucrt",staging_/"include"/"ucrt",trusted_files_);
        fs::path resource;
        for(const auto & v:fs::directory_iterator(llvm/"lib"/"clang")) if(fs::exists(v.path()/"include"/"stddef.h") && v.path()>resource) resource=v.path();
        if(resource.empty()) return fail(error,"clang builtin headers unavailable");
        tree(resource/"include",staging_/"include"/"clang",trusted_files_);
        if(config_.nlohmann_header.empty()) return fail(error,"trusted nlohmann header path is required");
        pin_copy(fs::u8path(config_.nlohmann_header),staging_/"include"/"vendor"/"nlohmann"/"json.hpp",trusted_files_);
        for(const auto * name:{"libcmt.lib","libcpmt.lib","libvcruntime.lib","oldnames.lib"}) pin_copy(msvc/"lib"/"x64"/name,staging_/"lib"/name,trusted_files_);
        pin_copy(sdk/"Lib"/config_.sdk_version/"ucrt"/"x64"/"libucrt.lib",staging_/"lib"/"libucrt.lib",trusted_files_);
        pin_copy(sdk/"Lib"/config_.sdk_version/"um"/"x64"/"kernel32.lib",staging_/"lib"/"kernel32.lib",trusted_files_);
        pin_copy(fs::u8path(config_.worker_exe),worker_,trusted_files_);
        staged_=true; return true;
    } catch(const std::exception & ex) { return fail(error,ex.what()); }
}
bool manager::prepare_locked(const candidate & c,std::string & error) {
    if(!source_valid(c,error) || !stage(error)) return false;
    auto known=artifacts_.find(c.content_sha256);
    if(known!=artifacts_.end()) return (file_sha(known->second.path)==known->second.hash && file_sha(staging_/"bin"/"clang.exe")==known->second.compiler_hash && file_sha(worker_)==known->second.worker_hash) || fail(error,"compiled artifact or trusted executable hash changed");
    try {
        const auto work=sandbox_/"b"/(c.content_sha256.substr(0,8)+"-"+nonce().substr(0,16));
        fs::create_directories(work); plain(work);
        const auto src=work/"extension.cpp", dll=work/"extension.dll", obj=work/"extension.obj";
        write_new(src,c.source);
        server_tool_isolation::Request r;
        r.exe=(staging_/"bin"/"clang.exe").u8string(); r.private_root=sandbox_.u8string(); r.cwd=work.u8string();
        r.read_only_paths={staging_.u8string()}; r.writable_paths={work.u8string()};
        // All driver, include, linker and CRT search paths are explicit. No
        // caller flags, PATH discovery, registry toolchain discovery or plugins.
        // Invoke the compiler frontend directly: the Windows driver attempts
        // host toolchain probing/subprocess checks even with integrated cc1.
        r.argv={"-cc1","-triple","x86_64-pc-windows-msvc19.40","-emit-obj","-std=c++17","-O2","-mrelocation-model","pic","-pic-level","2","-fms-extensions","-fms-compatibility","-fms-compatibility-version=19.40","-fdelayed-template-parsing","-fno-use-cxa-atexit","-fexceptions","-fcxx-exceptions","-D_MT","-nostdsysteminc","-nobuiltininc","-x","c++"};
        for(const auto * name:{"msvc","ucrt","clang","vendor"}) { r.argv.push_back("-isystem"); r.argv.push_back((staging_/"include"/name).u8string()); }
        r.argv.insert(r.argv.end(),{src.u8string(),"-o",obj.u8string()});
        r.limits.max_processes=1; r.limits.max_memory_bytes=config_.compiler_memory_bytes; r.limits.timeout_ms=60000;
        if(config_.memory_admission && !config_.memory_admission(r.limits.max_memory_bytes,error)) return false;
        const auto built=launch(c,r);
        if(!built.ok || built.exit_code!=0) return fail(error,"isolated compiler failed: "+built.error+" "+built.stderr_text+" "+built.stdout_text);
        server_tool_isolation::Request link=r;
        link.exe=(staging_/"bin"/"lld.exe").u8string();
        link.argv={"-flavor","link","/dll","/machine:x64","/entry:_DllMainCRTStartup","/nodefaultlib","/incremental:no","/out:"+dll.u8string(),obj.u8string()};
        for(const auto * name:{"libcmt.lib","libcpmt.lib","libvcruntime.lib","libucrt.lib","oldnames.lib","kernel32.lib"}) link.argv.push_back((staging_/"lib"/name).u8string());
        if(config_.memory_admission && !config_.memory_admission(link.limits.max_memory_bytes,error)) return false;
        const auto linked=launch(c,link);
        if(!linked.ok || linked.exit_code!=0) return fail(error,"isolated linker failed: "+linked.error+" "+linked.stderr_text+" "+linked.stdout_text);
        if(file_sha(src)!=c.source_sha256) return fail(error,"source changed during compilation");
        const auto hash=file_sha(dll);
        // Parent copies only bytes; generated code is never loaded here.
        const auto dest=root_/"artifacts"/hash/"extension.dll";
        plain(dest); fs::create_directories(dest.parent_path());
        if(fs::exists(dest)) {if(file_sha(dest)!=hash) return fail(error,"immutable artifact address collision");}
        else {
            const auto temp=dest.parent_path()/("install-"+nonce()+".tmp");
            write_new(temp,bytes(dll));
            if(file_sha(temp)!=hash) return fail(error,"immutable artifact copy changed");
            fs::rename(temp,dest);
        }
        artifact a; a.path=dest; a.hash=hash; a.compiler_hash=trusted_files_.at(r.exe); a.worker_hash=trusted_files_.at(worker_.u8string());
        a.build={{"compiler",built.receipt},{"linker",linked.receipt},{"linker_sha256",trusted_files_.at(link.exe)},
            {"compiler_argv_sha256",sha(json(r.argv).dump())},{"linker_argv_sha256",sha(json(link.argv).dump())},{"toolchain_manifest_sha256",sha(json(trusted_files_).dump())}};
        save_proof("artifact",{{"candidate",c.content_sha256},{"path",a.path.u8string()},{"hash",a.hash},{"compiler_hash",a.compiler_hash},{"worker_hash",a.worker_hash},{"build",a.build}});
        artifacts_.emplace(c.content_sha256,std::move(a)); return true;
    } catch(const std::exception & ex) { return fail(error,ex.what()); }
}
bool manager::prepare(const candidate & c,std::string & e) { std::lock_guard<std::mutex> lock(mutex_); return prepare_locked(c,e); }

bool manager::execute_locked(const candidate & c,const json & args,json & out,json & isolation,std::string & e) {
    if(!source_valid(c,e) || !stage(e)) return false;
    auto it=artifacts_.find(c.content_sha256); if(it==artifacts_.end()) return fail(e,"candidate has no compiled immutable artifact");
    try {
        const auto & a=it->second;
        if(file_sha(a.path)!=a.hash || file_sha(worker_)!=a.worker_hash || file_sha(staging_/"bin"/"clang.exe")!=a.compiler_hash || file_sha(staging_/"bin"/"lld.exe")!=a.build.value("linker_sha256",std::string())) return fail(e,"artifact, compiler or worker identity mismatch");
        const auto input=args.dump(); if(input.empty() || input.size()>1024*1024) return fail(e,"worker input exceeds limit");
        const auto run_artifact=sandbox_/"a"/a.hash.substr(0,16)/"extension.dll";
        std::map<std::string,std::string> pin; pin_copy(a.path,run_artifact,pin);
        server_tool_isolation::Request r; r.exe=worker_.u8string(); r.private_root=sandbox_.u8string(); r.cwd=run_artifact.parent_path().u8string();
        r.read_only_paths={worker_.parent_path().u8string(),run_artifact.parent_path().u8string()};
        r.argv={"--dll",run_artifact.u8string(),"--sha256",a.hash,"--input-bytes",std::to_string(input.size())}; r.input=input;
        r.limits.max_memory_bytes=config_.worker_memory_bytes;
        if(config_.memory_admission && !config_.memory_admission(r.limits.max_memory_bytes,e)) return false;
        const auto result=launch(c,r);
        if(!result.ok || result.exit_code!=0) return fail(e,"isolated worker failed: "+result.error+" "+result.stderr_text);
        if(result.stdout_text.size()>65535) return fail(e,"worker result exceeds ABI output limit");
        out=c.capability=="read_only" ? json::parse(result.stdout_text) : server_tool_plan::parse(result.stdout_text); isolation=result.receipt;
        isolation["input_sha256"]=sha(input); isolation["stdout_sha256"]=sha(result.stdout_text); isolation["worker_argv_sha256"]=sha(json(r.argv).dump()); return true;
    } catch(const std::exception & ex) { return fail(e,ex.what()); }
}
bool manager::replay(const candidate & c,const replay_fixture & f,execution_result & out,std::string & e) {
    std::lock_guard<std::mutex> lock(mutex_);
    if(!prepare_locked(c,e)) return false;
    json isolation;
    if(!execute_locked(c,f.args,out.result,isolation,e)) return false;
    json plan;
    if(c.capability!="read_only") {
        try {
            if(f.provenance.at("source_kind")!="runtime_executed_tool_v1" || f.provenance.at("capability")!=c.capability)
                throw std::runtime_error("planner requires authenticated completed mutation provenance for its capability");
            server_tool_plan::match(out.result,f.args,f.provenance);
        }
        catch(const std::exception & ex) {out={};return fail(e,ex.what());}
        plan=out.result;
        // Fixtures reach this API only after the trusted archive verifier.
        // Return its exact historical result without executing the operation.
        out.result=f.expected_result;
    }
    const auto & a=artifacts_.at(c.content_sha256);
    out.receipt={{"candidate_sha256",c.content_sha256},{"source_sha256",c.source_sha256},{"fixtures_sha256",c.fixtures_sha256},
        {"fixture_sha256",evolution_loop::fixture_hash(f)},{"result_sha256",sha(out.result.dump())},{"artifact_sha256",a.hash},
        {"compiler_sha256",a.compiler_hash},{"runner_identity",a.worker_hash},{"isolation",isolation},{"build_isolation",a.build},{"policy","read_only_private_json"},{"scope_sha256",sha(root_.u8string())}};
    if(c.capability!="read_only") {
        out.receipt["policy"]="mediated_plan_private_json_v1";
        out.receipt["capability"]=c.capability;
        out.receipt["plan"]=plan;
        out.receipt["plan_sha256"]=sha(plan.dump());
    }
    if(out.receipt.dump().size()>16*1024) return fail(e,"isolation receipt exceeds replay receipt limit");
    try {save_proof("replay",{{"receipt",out.receipt}});} catch(const std::exception & ex){return fail(e,ex.what());}
    authenticated_replays_[sha(out.receipt.dump())]=out.receipt; return true;
}
bool manager::verify_replay(const candidate & c,const replay_fixture & f,const execution_result & r,std::string & e) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it=authenticated_replays_.find(sha(r.receipt.dump()));
    if(it==authenticated_replays_.end() || it->second!=r.receipt || r.receipt.value("candidate_sha256","")!=c.content_sha256 ||
       r.receipt.value("fixtures_sha256","")!=c.fixtures_sha256 || r.receipt.value("fixture_sha256","")!=evolution_loop::fixture_hash(f) ||
       r.receipt.value("result_sha256","")!=sha(r.result.dump())) return fail(e,"replay receipt was not authenticated by this live trusted host");
    if(c.capability!="read_only") {
        try {
            if(!server_tool_plan::capability(c.capability) || r.receipt.at("policy")!="mediated_plan_private_json_v1" ||
               r.receipt.at("capability")!=c.capability || r.receipt.at("plan_sha256")!=sha(r.receipt.at("plan").dump()) ||
               f.provenance.at("source_kind")!="runtime_executed_tool_v1" || f.provenance.at("capability")!=c.capability ||
               r.result!=f.expected_result || r.receipt.at("isolation").at("input_sha256")!=sha(f.args.dump()))
                return fail(e,"mediated replay policy, capability or plan binding differs");
            server_tool_plan::match(r.receipt.at("plan"),f.args,f.provenance);
        } catch(const std::exception & ex) {return fail(e,ex.what());}
    } else if(r.receipt.value("policy","")!="read_only_private_json") return fail(e,"replay policy differs from declared capability");
    const auto a=artifacts_.find(c.content_sha256);
    if(a==artifacts_.end() || r.receipt.value("artifact_sha256","")!=a->second.hash || r.receipt.value("source_sha256","")!=c.source_sha256 ||
       r.receipt.value("scope_sha256","")!=sha(root_.u8string())) return fail(e,"replay artifact binding differs");
    try {
        if(file_sha(a->second.path)!=a->second.hash || file_sha(worker_)!=a->second.worker_hash || file_sha(staging_/"bin"/"clang.exe")!=a->second.compiler_hash || file_sha(staging_/"bin"/"lld.exe")!=a->second.build.value("linker_sha256",std::string()))
            return fail(e,"replay artifact, compiler or worker changed");
        return true;
    } catch(const std::exception & ex) {return fail(e,ex.what());}
}
bool manager::register_artifact(const candidate & c,json & receipt,std::string & e) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it=artifacts_.find(c.content_sha256);
    if(it==artifacts_.end() || c.replay_receipts.empty()) return fail(e,"reviewed artifact is unavailable");
    try {
        if(file_sha(it->second.path)!=it->second.hash || c.replay_receipts.at(0).value("artifact_sha256","")!=it->second.hash) return fail(e,"reviewed artifact identity changed");
        if(c.capability!="read_only") {
            if(!server_tool_plan::capability(c.capability) || c.fixtures.size()!=c.replay_receipts.size()) return fail(e,"planner registration lacks exact replay coverage");
            for(size_t i=0;i<c.replay_receipts.size();++i) {
                const auto & r=c.replay_receipts[i]; const auto known=authenticated_replays_.find(sha(r.dump()));
                if(known==authenticated_replays_.end() || known->second!=r || r.at("capability")!=c.capability ||
                   r.at("policy")!="mediated_plan_private_json_v1" || r.at("candidate_sha256")!=c.content_sha256 ||
                   r.at("fixture_sha256")!=evolution_loop::fixture_hash(c.fixtures[i])) return fail(e,"planner registration replay binding differs");
            }
        }
        receipt={{"candidate_sha256",c.content_sha256},{"fixtures_sha256",c.fixtures_sha256},{"artifact_sha256",it->second.hash},
          {"replay_receipts_sha256",evolution_loop::replay_receipts_hash(c)},{"review_receipt_sha256",sha(c.review_receipt.dump())},
          {"artifact_path",it->second.path.u8string()},{"registration","immutable-content-addressed"}};
        if(c.capability!="read_only") {receipt["capability"]=c.capability;receipt["policy"]="mediated_plan_private_json_v1";}
        save_proof("promotion",{{"receipt",receipt}}); authenticated_promotions_[sha(receipt.dump())]=receipt; return true;
    } catch(const std::exception & ex) { return fail(e,ex.what()); }
}
bool manager::verify_promotion(const candidate & c,const json & r,std::string & e) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it=authenticated_promotions_.find(sha(r.dump())); const auto a=artifacts_.find(c.content_sha256);
    if(it==authenticated_promotions_.end() || it->second!=r || a==artifacts_.end() || r.value("candidate_sha256","")!=c.content_sha256) return fail(e,"artifact registration was not authenticated by this live trusted host");
    if(c.capability!="read_only" && (!server_tool_plan::capability(c.capability) || r.value("capability","")!=c.capability || r.value("policy","")!="mediated_plan_private_json_v1")) return fail(e,"planner registration capability differs");
    if(c.capability=="read_only" && r.contains("capability")) return fail(e,"planner registration cannot become direct computation");
    try { return (file_sha(a->second.path)==a->second.hash && file_sha(worker_)==a->second.worker_hash && file_sha(staging_/"bin"/"clang.exe")==a->second.compiler_hash && file_sha(staging_/"bin"/"lld.exe")==a->second.build.value("linker_sha256",std::string())) || fail(e,"registered artifact, compiler or worker changed"); }
    catch(const std::exception & ex) { return fail(e,ex.what()); }
}
bool manager::invoke(const candidate & c,const json & args,json & out,std::string & e,json * execution_receipt) {
    if(execution_receipt) *execution_receipt=json::object();
    if(c.state!=candidate_state::promoted || !verify_promotion(c,c.promotion_receipt,e)) return fail(e,e.empty()?"candidate is not promoted":e);
    std::lock_guard<std::mutex> lock(mutex_); json isolation;
    if(!execute_locked(c,args,out,isolation,e)) return false;
    if(execution_receipt) {
        try {
            const auto & a=artifacts_.at(c.content_sha256);
            json receipt={{"candidate_sha256",c.content_sha256},{"source_sha256",c.source_sha256},{"fixtures_sha256",c.fixtures_sha256},
                {"artifact_sha256",a.hash},{"compiler_sha256",a.compiler_hash},{"runner_identity",a.worker_hash},
                {"isolation",isolation},{"build_isolation",a.build},{"scope_sha256",sha(root_.u8string())},
                {"input_sha256",sha(args.dump())},{"result_sha256",sha(out.dump())},
                {"capability",c.capability},{"policy",c.capability=="read_only"?"read_only_private_json":"mediated_plan_private_json_v1"}};
            if(c.capability!="read_only") {receipt["plan"]=out;receipt["plan_sha256"]=sha(out.dump());}
            save_proof("invocation",{{"receipt",receipt}});
            *execution_receipt=std::move(receipt);
        } catch(const std::exception & ex) {return fail(e,ex.what());}
    }
    return true;
}
bool manager::run_direct(const std::string & name,const std::string & source,const json & input,json & result,std::string & e,json * execution_receipt) {
    candidate c; c.name=name; c.source=source; c.capability="read_only"; c.source_sha256=sha(source); c.content_sha256=sha(json{{"name",name},{"source",source},{"direct",true}}.dump());
    std::lock_guard<std::mutex> lock(mutex_); json isolation;
    if(!prepare_locked(c,e) || !execute_locked(c,input,result,isolation,e)) return false;
    if(execution_receipt) {
        const auto & a=artifacts_.at(c.content_sha256);
        *execution_receipt={{"candidate_sha256",c.content_sha256},{"source_sha256",c.source_sha256},{"artifact_sha256",a.hash},{"artifact_path",a.path.u8string()},
            {"compiler_sha256",a.compiler_hash},{"runner_identity",a.worker_hash},{"build_isolation",a.build},{"isolation",isolation},{"result_sha256",sha(result.dump())},{"scope_sha256",sha(root_.u8string())}};
    }
    return true;
}
bool manager::recover_interrupted(const candidate & c,json & receipt,std::string & e) {
    std::lock_guard<std::mutex> lock(mutex_);
    try {
        const auto expected=server_tool_isolation::named_job_for_root(sandbox_.u8string());
        json matches=json::array();
        for(const auto & entry:reservations_) {
            const auto & r=entry.second;
            if(r.value("candidate_sha256","")==c.content_sha256 && r.value("fixtures_sha256","")==c.fixtures_sha256 &&
               r.value("candidate_id","")==c.id && r.value("candidate_version",uint64_t(0))==c.version &&
               r.value("scope_sha256","")==sha(root_.u8string()) && r.value("sandbox","")==sandbox_.u8string() &&
               r.value("job_name","")==expected && r.value("profile_name","")==server_tool_isolation::named_profile_for_root(sandbox_.u8string()) && r.value("policy","")=="creation-time-job-list-v1") matches.push_back(sha(r.dump()));
        }
        if(matches.empty()) return fail(e,"interrupted legacy worker has no authenticated creation-time job reservation; stopped state is unprovable");
        const auto recovery=server_tool_isolation::recover(sandbox_.u8string());
        if(!recovery.ok || recovery.active_processes!=0) return fail(e,"interrupted worker termination could not be verified: "+recovery.error);
        receipt={{"candidate_sha256",c.content_sha256},{"fixtures_sha256",c.fixtures_sha256},{"scope_sha256",sha(root_.u8string())},
            {"interrupted_state",state_name(c.state)},{"worker_stopped",true},{"reservation_sha256",sha(matches.dump())},{"recovery",recovery.receipt}};
        save_proof("recovery",{{"receipt",receipt}}); authenticated_recoveries_[sha(receipt.dump())]=receipt; return true;
    } catch(const std::exception & ex) {return fail(e,ex.what());}
}
bool manager::reserve_transition(const candidate & c,std::string & e) {
    std::lock_guard<std::mutex> lock(mutex_);
    try {
        json r={{"reservation_id",nonce()},{"candidate_sha256",c.content_sha256},{"fixtures_sha256",c.fixtures_sha256},
            {"candidate_id",c.id},{"candidate_version",c.version},{"scope_sha256",sha(root_.u8string())},{"sandbox",sandbox_.u8string()},
            {"job_name",server_tool_isolation::named_job_for_root(sandbox_.u8string())},
            {"profile_name",server_tool_isolation::named_profile_for_root(sandbox_.u8string())},
            {"policy","creation-time-job-list-v1"},{"phase","transition-before-busy-state"}};
        save_proof("reservation",r);r["kind"]="reservation";reservations_[r.at("reservation_id").get<std::string>()]=r;return true;
    } catch(const std::exception & ex) {return fail(e,ex.what());}
}
bool manager::verify_recovery(const candidate & c,const json & r,std::string & e) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it=authenticated_recoveries_.find(sha(r.dump()));
    return (it!=authenticated_recoveries_.end() && it->second==r && r.value("candidate_sha256","")==c.content_sha256 &&
       r.value("fixtures_sha256","")==c.fixtures_sha256 && r.value("scope_sha256","")==sha(root_.u8string()) &&
       r.value("interrupted_state","")==state_name(c.state) && r.value("worker_stopped",false)) || fail(e,"recovery lacks this live host's fresh OS job-stop proof");
}
}
