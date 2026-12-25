#pragma once
#include "server-auto-ssd-restore-attempt.h"
#include "server-media-cache.h"
#include "../common/environment-lock.h"
// Private server-only persistence; no common/llama/HIP ABI or parameter changes.
#include "hash/hash.h"
#include "nlohmann/json.hpp"
#include "../../src/llama-storage-stream.h"
#include "../../src/llama-storage-chain.h"
extern "C" {
#include "hash/sha256/sha256.h"
}
#include <array>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <atomic>
#include <memory>
#include <mutex>
#include <vector>
#include <set>
#include <sstream>
#include <stdexcept>
#include <cstring>
#include <limits>
#include <cmath>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <bcrypt.h>
#include <psapi.h>
#endif

namespace server_auto_ssd {
using json = nlohmann::json;
namespace fs = std::filesystem;
// Structural format ceiling: file offsets are represented by signed 64-bit
// offsets throughout the storage readers/writers. Policy quotas are separate.
constexpr uint64_t max_file_limit = llama_storage::maximum_file_offset;
// Legacy fixture/source compatibility only; configure() never applies this
// as a universal quota. New generic policies use 0 (disk admitted).
constexpr uint64_t max_model_limit = 80000000000ull;
constexpr uint64_t disk_reserve = 20000000000ull;
constexpr uint64_t disk_commit_margin = 1024ull*1024;
inline uint64_t disk_admitted_limit(uint64_t configured,uint64_t fallback) {
 return configured==0?fallback:configured;
}
inline bool bounded_add_fits(uint64_t current,uint64_t addition,uint64_t limit) {
 return current<=limit && addition<=limit-current;
}
inline bool disk_admit(uint64_t bytes,uint64_t available,uint64_t reserve=0ull) {
 const uint64_t margin=reserve>0?disk_commit_margin:0ull;
 return bytes>0 && bytes<=available && reserve<=UINT64_MAX-margin &&
  available-bytes>=reserve+margin;
}
inline bool has_disk_floor(uint64_t available,uint64_t reserve) {
 const uint64_t margin=reserve>0?disk_commit_margin:0ull;
 return reserve<=UINT64_MAX-margin && available>=reserve+margin;
}
// Keep a 512 MiB emergency free-RAM floor. The bounded transfer workspace is
// accounted separately so an otherwise eligible snapshot is not refused by
// the former 2.5 GiB reserve when the runtime is still within its 14 GB cap.
constexpr uint64_t ram_reserve = 512ull*1024*1024;
constexpr uint64_t legacy_ram_reserve = 2560ull*1024*1024;
// Bound the actual restore workspace: 32 MiB transfer descriptors, 16 MiB
// token envelope, 8 MiB transfer buffer, 1 MiB spool buffer, plus allocator
// and parser headroom. Keep this separate from the 512 MiB emergency floor.
constexpr uint64_t stream_workspace = 96ull*1024*1024;
constexpr uint64_t max_token_envelope_bytes = 16ull*1024*1024;
constexpr uint64_t process_ram_limit = 0ull; // 0 = uncapped (opt-in via LLAMA_RAM_CEILING_BYTES)
inline uint64_t ram_env_u64(const char * name, uint64_t fallback = 0ull) noexcept {
 const char * raw = std::getenv(name);
 if (!raw || !*raw) return fallback;
 uint64_t val = 0;
 for (const unsigned char * p = reinterpret_cast<const unsigned char *>(raw); *p; ++p) {
  if (*p < '0' || *p > '9') return fallback;
  const uint64_t digit = uint64_t(*p - '0');
  if (val > (UINT64_MAX - digit) / 10ull) return fallback;
  val = val * 10ull + digit;
 }
 return val;
}
inline uint64_t effective_ram_ceiling() noexcept { return ram_env_u64("LLAMA_RAM_CEILING_BYTES", process_ram_limit); }
inline uint64_t effective_ram_floor() noexcept { return ram_env_u64("LLAMA_RAM_FLOOR_BYTES", 0ull); }
constexpr size_t max_policy_entries = 256;
constexpr uint64_t policy_schema = 4;
constexpr size_t max_prefix_count = 1000000;
constexpr const char * prefix_mode = "incremental_pre_prompt_v1";
constexpr const char * formatter_prefix_mode = "full_pre_prompt_v1";
inline std::string lower(std::string v) { for (auto & c:v) c=char(std::tolower(static_cast<unsigned char>(c))); return v; }
inline std::string canonical(const std::string & p) { return lower(fs::canonical(fs::u8path(p)).generic_u8string()); }
inline bool hex64(const std::string & s) { return s.size()==64 && s.find_first_not_of("0123456789abcdef")==std::string::npos; }
inline std::string digest(const std::string & s) { return hash_sha256_hex(s.data(),s.size()); }
inline std::string storage_hex(const llama_storage::digest32 & bytes) {
 static constexpr char digits[]="0123456789abcdef";std::string out;out.reserve(64);
 for(auto value:bytes){out+=digits[value>>4];out+=digits[value&15];}return out;
}
inline json storage_json(const llama_storage::stream_result & value) {
 return {{"format_version",value.format_version},{"integrity_algorithm",value.integrity_algorithm},
  {"alignment_bytes",value.alignment_bytes},{"logical_bytes",value.logical_bytes},{"physical_bytes",value.physical_bytes},
  {"chunk_bytes",value.chunk_bytes},{"leaf_count",value.leaf_count},{"root",storage_hex(value.root)}};
}
inline uint64_t storage_integer(const json & value,const char * key) {
 const auto & number=value.at(key);if(number.is_number_unsigned())return number.get<uint64_t>();
 if(number.is_number_integer()){const auto n=number.get<int64_t>();if(n>=0)return uint64_t(n);}
 throw std::runtime_error(std::string("invalid storage integer: ")+key);
}
inline llama_storage::stream_result storage_descriptor(const json & value) {
 if(!value.is_object() || value.size()!=8 || storage_integer(value,"format_version")!=1 ||
    storage_integer(value,"integrity_algorithm")!=1)throw std::runtime_error("unsupported snapshot integrity format");
 llama_storage::stream_result result;
 const auto alignment=storage_integer(value,"alignment_bytes");result.logical_bytes=storage_integer(value,"logical_bytes");
 result.physical_bytes=storage_integer(value,"physical_bytes");result.chunk_bytes=storage_integer(value,"chunk_bytes");
 result.leaf_count=storage_integer(value,"leaf_count");const auto root=value.at("root").get<std::string>();
 if(!alignment || alignment>65536 || (alignment&(alignment-1)) || !result.logical_bytes ||
    result.logical_bytes>max_file_limit || result.physical_bytes<result.logical_bytes || result.physical_bytes>max_file_limit ||
    result.chunk_bytes<65536 || result.chunk_bytes>64ull*1024*1024 || (result.chunk_bytes&(result.chunk_bytes-1)) ||
    result.leaf_count!=result.logical_bytes/result.chunk_bytes+(result.logical_bytes%result.chunk_bytes!=0) || !hex64(root))
  throw std::runtime_error("snapshot storage descriptor exceeds bounds");
 result.alignment_bytes=uint32_t(alignment);
 const auto digit=[](char c){return c<='9'?unsigned(c-'0'):unsigned(c-'a'+10);};
 for(size_t i=0;i<32;++i)result.root[i]=static_cast<unsigned char>((digit(root[2*i])<<4)|digit(root[2*i+1]));
 return result;
}
inline bool storage_generation_name(const std::string & name,const std::string & slot,const std::string & root) {
 const auto prefix="auto-v4-"+slot+"-"+root+"-";
 return hex64(slot) && hex64(root) && name.size()==prefix.size()+16+4 && name.rfind(prefix,0)==0 &&
  name.compare(name.size()-4,4,".bin")==0 && name.substr(prefix.size(),16).find_first_not_of("0123456789abcdef")==std::string::npos;
}
// Per-model folders add a full SHA-256 component. Preserve the same physical
// namespace and generation names when a user's chosen path exceeds MAX_PATH.
inline fs::path cache_io_path(const fs::path &p) {
#if defined(_WIN32)
 auto absolute=fs::absolute(p);absolute.make_preferred();const auto value=absolute.native();
 if(value.rfind(L"\\\\?\\",0)==0)return absolute;
 if(value.rfind(L"\\\\",0)==0)return fs::path(std::wstring(L"\\\\?\\UNC\\")+value.substr(2));
 return fs::path(std::wstring(L"\\\\?\\")+value);
#else
 return p;
#endif
}
inline uint64_t available_ram() {
#if defined(_WIN32)
 MEMORYSTATUSEX m{};m.dwLength=sizeof(m);return GlobalMemoryStatusEx(&m)?m.ullAvailPhys:0;
#else
 return 0;
#endif
}
inline uint64_t process_ram() {
#if defined(_WIN32)
 using query_type=BOOL (WINAPI *)(HANDLE,PPROCESS_MEMORY_COUNTERS,DWORD);
 static const auto query=reinterpret_cast<query_type>(GetProcAddress(GetModuleHandleW(L"kernel32.dll"),"K32GetProcessMemoryInfo"));
 PROCESS_MEMORY_COUNTERS counters{};counters.cb=sizeof(counters);
 return query && query(GetCurrentProcess(),&counters,sizeof(counters))?uint64_t(counters.WorkingSetSize):UINT64_MAX;
#else
 return 0;
#endif
}
inline fs::path default_policy_file(std::string &reason) {
#if defined(_WIN32)
 std::array<wchar_t,32768> local{};const DWORD n=GetEnvironmentVariableW(L"LOCALAPPDATA",local.data(),DWORD(local.size()));
 fs::path base;
 if(n>0 && n<local.size())base=fs::path(std::wstring(local.data(),n));
 if(base.empty()) {
  std::array<wchar_t,32768> user{};const DWORD u=GetEnvironmentVariableW(L"USERPROFILE",user.data(),DWORD(user.size()));
  if(u>0 && u<user.size())base=fs::path(std::wstring(user.data(),u))/L"AppData"/L"Local";
 }
 if(base.empty()){reason="LOCALAPPDATA and USERPROFILE are unavailable";return {};}
 try {
  const auto root=cache_io_path(base/L"llama.cpp"/L"auto-ssd-cache");
  const auto data=root/L"data";fs::create_directories(data);
  const auto policy=root/L"policy.json";
  const json initial={{"schema",policy_schema},{"prefix_mode",prefix_mode},
      {"cache_dir",data.u8string()},{"max_file_bytes",0},
      {"max_model_bytes",0},{"reserve_disk_bytes",0},{"reserve_ram_bytes",ram_reserve},{"entries",json::array()}};
  const auto bytes=initial.dump(2);
  HANDLE file=CreateFileW(policy.c_str(),GENERIC_WRITE,FILE_SHARE_READ,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);
  if(file==INVALID_HANDLE_VALUE){if(GetLastError()==ERROR_FILE_EXISTS || GetLastError()==ERROR_ALREADY_EXISTS)return policy;throw std::runtime_error("could not create default SSD policy");}
  DWORD written=0;const bool ok=WriteFile(file,bytes.data(),DWORD(bytes.size()),&written,nullptr)!=0 && written==bytes.size() && FlushFileBuffers(file)!=0;
  CloseHandle(file);
  if(!ok){DeleteFileW(policy.c_str());throw std::runtime_error("could not flush default SSD policy");}
  reason.clear();return policy;
 }catch(const std::exception &e){reason=e.what();return {};}
#else
 (void)reason;reason="native SSD policy is Windows-only";return {};
#endif
}
inline std::string runtime_policy_path(std::string &reason) {
 const char *configured=std::getenv("LLAMA_AUTO_SSD_CACHE_POLICY");
 if(configured && *configured){reason.clear();return configured;}
 // Backward compatibility for previously packaged launchers; the runtime
 // itself no longer depends on an Msty-specific environment variable.
 configured=std::getenv("MSTY_AUTO_SSD_CACHE_POLICY");
 if(configured && *configured){reason.clear();return configured;}
 return default_policy_file(reason).u8string();
}
inline const char * admission_reason(uint64_t bytes,uint64_t free_ram,uint64_t resident=0,
  uint64_t ceiling=effective_ram_ceiling(),uint64_t floor=effective_ram_floor()) {
 if(bytes==0 || bytes>max_file_limit)return "snapshot exceeds the signed file-offset bound or is empty";
 if(floor>0 && (floor>UINT64_MAX-stream_workspace || free_ram<stream_workspace+floor))return "bounded SSD workspace would violate the available-RAM reserve";
 if(ceiling>0 && (ceiling<=stream_workspace || resident>ceiling-stream_workspace))return "bounded SSD workspace would exceed the process RAM allowance";
 return nullptr;
}
inline std::string admission_detail(uint64_t bytes,uint64_t free_ram,uint64_t resident=0,
  uint64_t ceiling=effective_ram_ceiling(),uint64_t floor=effective_ram_floor()) {
 const auto *reason=admission_reason(bytes,free_ram,resident,ceiling,floor);if(!reason)return {};
 const uint64_t req_free=floor>0?(floor>UINT64_MAX-stream_workspace?UINT64_MAX:floor+stream_workspace):0;
 const uint64_t proc_allow=(ceiling>stream_workspace)?(ceiling-stream_workspace):0;
 return std::string(reason)+" (snapshot_bytes="+std::to_string(bytes)+
  ", available_ram_bytes="+std::to_string(free_ram)+
  ", required_available_ram_bytes="+std::to_string(req_free)+
  ", process_working_set_bytes="+std::to_string(resident)+
  ", process_allowance_bytes="+std::to_string(proc_allow)+")";
}
inline bool admit(uint64_t bytes,uint64_t free_ram,uint64_t resident=0,
  uint64_t ceiling=effective_ram_ceiling(),uint64_t floor=effective_ram_floor()) { return admission_reason(bytes,free_ram,resident,ceiling,floor)==nullptr; }
inline bool saved_size_matches(uint64_t wrote,uint64_t bytes,uint64_t estimated) { return wrote>0 && bytes==wrote && bytes<=estimated && bytes<=max_file_limit; }
inline bool post_save_admit(uint64_t free_ram,uint64_t resident=0,
  uint64_t ceiling=effective_ram_ceiling(),uint64_t floor=effective_ram_floor()) {
 return (floor==0 || free_ram>=floor) && (ceiling==0 || resident<=ceiling);
}
inline bool valid_policy_ram_reserve(uint64_t configured) { return configured==ram_reserve || configured==legacy_ram_reserve; }
inline size_t uncached_tokens(size_t incoming,size_t reused) { return reused<=incoming?incoming-reused:incoming; }
inline bool exact_prefix(size_t incoming,size_t saved,size_t common) { return saved>0 && saved<=max_prefix_count && incoming>saved && common==saved; }
enum class restore_outcome { cold_start, cache_miss, restore_failed, live_reuse, restored };
struct restore_decision {
 restore_outcome outcome=restore_outcome::cold_start;
 bool fail_closed=false;
 std::string reason;
};
inline const char * restore_outcome_name(restore_outcome outcome) {
 switch(outcome) {
  case restore_outcome::cold_start:return "cold_start";
  case restore_outcome::cache_miss:return "cache_miss";
  case restore_outcome::restore_failed:return "restore_failed";
  case restore_outcome::live_reuse:return "live_reuse";
  case restore_outcome::restored:return "restored";
 }
 return "unknown";
}
inline restore_decision decide_restore(bool saw_generation,size_t expected_prefix_tokens,
        size_t committed_prefix_tokens,size_t live_prefix_tokens,std::string reason={},
        bool generation_lookup_failed=false) {
 restore_decision result;
 const size_t covered=std::max(committed_prefix_tokens,live_prefix_tokens);
 if(generation_lookup_failed) {
  result.outcome=restore_outcome::restore_failed;
  result.fail_closed=true;
  result.reason=reason.empty()?"scoped snapshot generation could not be inspected":std::move(reason);
 } else if(expected_prefix_tokens>covered) {
  result.outcome=restore_outcome::restore_failed;
  result.fail_closed=true;
  result.reason=reason.empty()?"known reusable prefix was not restored or retained live":std::move(reason);
 } else if(committed_prefix_tokens>0) {
  result.outcome=restore_outcome::restored;
  result.reason=reason.empty()?"compatible SSD prefix restored":std::move(reason);
 } else if(live_prefix_tokens>0) {
  result.outcome=restore_outcome::live_reuse;
  result.reason=reason.empty()?"existing live prompt prefix remains reusable":std::move(reason);
 } else if(saw_generation) {
  result.outcome=restore_outcome::cache_miss;
  result.reason=reason.empty()?"no saved prefix matches this request":std::move(reason);
 } else {
  result.outcome=restore_outcome::cold_start;
  result.reason=reason.empty()?"no prior snapshot generation exists":std::move(reason);
 }
 return result;
}
inline bool generation_present(bool flat_manifest_exists,bool chain_head_exists) {
 return flat_manifest_exists || chain_head_exists;
}
inline bool can_restore(bool enabled,bool processing,bool selected,bool same_task,bool generating,size_t live,size_t processed,size_t queued) { (void)live;return enabled && !generating && queued==0 && (!processing || (selected && same_task && processed==0)); }
// 1124 - experiment isolation: suppress auto-SSD restore while capture stays
// on, so the RAM prompt cache is the only restore source. Unset or empty keeps
// the default behavior; 0/false/off/no disables it.
inline bool restore_enabled_from_env(const char * value) {
 if(value==nullptr||*value=='\0')return true;
 const std::string text(value);
 return !(text=="0"||text=="false"||text=="off"||text=="no");
}
// The disk cache may be more useful than an unrelated warm auxiliary request.
// Compare causal prefix lengths, never total live-token counts or tool hashes.
inline bool prefer_restore(size_t saved,size_t live_common,size_t incoming) { return incoming>1 && saved>0 && saved<incoming && saved<=max_prefix_count && saved>std::min(live_common,incoming-1); }
inline size_t safe_lcp_keep(size_t lcp,size_t incoming,size_t alignment,bool dense) {
 if(!dense || incoming<2 || alignment==0 || alignment>128)return 0;
 const auto bound=std::min(lcp,incoming-1);const auto keep=bound-bound%alignment;return bound-keep<=127?keep:0;
}
inline bool should_split(bool pending,size_t count,size_t target) { return pending && target>0 && count==target; }
inline std::string sha_file_legacy(const fs::path & p,uint64_t limit=UINT64_MAX) {
 std::ifstream f(p,std::ios::binary);if(!f)throw std::runtime_error("cannot hash file");
 sha256_t h;sha256_init(&h);std::array<char,64*1024> b{};uint64_t n=0;
 while(n<limit && f){const auto want=size_t(std::min<uint64_t>(b.size(),limit-n));f.read(b.data(),std::streamsize(want));const size_t got=size_t(f.gcount());if(!got)break;sha256_update(&h,reinterpret_cast<const unsigned char *>(b.data()),got);n+=got;}
 if(limit!=UINT64_MAX && n!=limit)throw std::runtime_error("short fingerprint input");
 if(f.bad())throw std::runtime_error("fingerprint read failed");unsigned char out[32];sha256_final(&h,out);static const char x[]="0123456789abcdef";std::string r;for(auto c:out){r+=x[c>>4];r+=x[c&15];}return r;
}
// Windows chooses its accelerated SHA-256 implementation. Resolve dynamically
// so this private server change adds no import-library or runtime ABI dependency.
// If CNG is unavailable, retain the identical portable digest implementation.
inline bool sha_file_cng(const fs::path &p,uint64_t limit,std::string &result) {
#if defined(_WIN32)
 struct api {
  HMODULE module=LoadLibraryW(L"bcrypt.dll");
  decltype(&BCryptOpenAlgorithmProvider) open=nullptr;
  decltype(&BCryptCloseAlgorithmProvider) close=nullptr;
  decltype(&BCryptGetProperty) property=nullptr;
  decltype(&BCryptCreateHash) create=nullptr;
  decltype(&BCryptHashData) update=nullptr;
  decltype(&BCryptFinishHash) finish=nullptr;
  decltype(&BCryptDestroyHash) destroy=nullptr;
  api(){if(!module)return;
   open=reinterpret_cast<decltype(open)>(GetProcAddress(module,"BCryptOpenAlgorithmProvider"));
   close=reinterpret_cast<decltype(close)>(GetProcAddress(module,"BCryptCloseAlgorithmProvider"));
   property=reinterpret_cast<decltype(property)>(GetProcAddress(module,"BCryptGetProperty"));
   create=reinterpret_cast<decltype(create)>(GetProcAddress(module,"BCryptCreateHash"));
   update=reinterpret_cast<decltype(update)>(GetProcAddress(module,"BCryptHashData"));
   finish=reinterpret_cast<decltype(finish)>(GetProcAddress(module,"BCryptFinishHash"));
   destroy=reinterpret_cast<decltype(destroy)>(GetProcAddress(module,"BCryptDestroyHash"));
  }
 };
 static const api cng;
 if(!cng.open || !cng.close || !cng.property || !cng.create || !cng.update || !cng.finish || !cng.destroy)return false;
 std::array<unsigned char,4096> object{};
 struct handles {
  const api &functions;BCRYPT_ALG_HANDLE algorithm=nullptr;BCRYPT_HASH_HANDLE hash=nullptr;
  ~handles(){if(hash)functions.destroy(hash);if(algorithm)functions.close(algorithm,0);}
 } owned{cng};
 if(cng.open(&owned.algorithm,BCRYPT_SHA256_ALGORITHM,nullptr,0)<0)return false;
 ULONG object_bytes=0,digest_bytes=0,copied=0;
 if(cng.property(owned.algorithm,BCRYPT_OBJECT_LENGTH,reinterpret_cast<PUCHAR>(&object_bytes),sizeof(object_bytes),&copied,0)<0 || copied!=sizeof(object_bytes))return false;
 if(cng.property(owned.algorithm,BCRYPT_HASH_LENGTH,reinterpret_cast<PUCHAR>(&digest_bytes),sizeof(digest_bytes),&copied,0)<0 || copied!=sizeof(digest_bytes) || digest_bytes!=32)return false;
 if(object_bytes>object.size() || cng.create(owned.algorithm,&owned.hash,object.data(),object_bytes,nullptr,0,0)<0)return false;
 std::ifstream stream(p,std::ios::binary);if(!stream)throw std::runtime_error("cannot hash file");
 std::array<char,64*1024> buffer{};uint64_t count=0;
 while(count<limit && stream){const auto want=size_t(std::min<uint64_t>(buffer.size(),limit-count));stream.read(buffer.data(),std::streamsize(want));const auto got=size_t(stream.gcount());if(!got)break;
  if(cng.update(owned.hash,reinterpret_cast<PUCHAR>(buffer.data()),ULONG(got),0)<0)return false;count+=got;
 }
 if(limit!=UINT64_MAX && count!=limit)throw std::runtime_error("short fingerprint input");
 if(stream.bad())throw std::runtime_error("fingerprint read failed");
 std::array<unsigned char,32> digest{};if(cng.finish(owned.hash,digest.data(),ULONG(digest.size()),0)<0)return false;
 static const char hex[]="0123456789abcdef";result.clear();result.reserve(64);
 for(const auto value:digest){result+=hex[value>>4];result+=hex[value&15];}return true;
#else
 (void)p;(void)limit;(void)result;return false;
#endif
}
inline std::string sha_file(const fs::path &p,uint64_t limit=UINT64_MAX) {
 std::string result;if(sha_file_cng(p,limit,result))return result;return sha_file_legacy(p,limit);
}

// 1262 - portable KV "cartridges". A cartridge is a named, model-bound copy of
// the shared setup-prefix generation (the "trained KV cache" payload a trainer
// or a previous run produced): manifest.json plus the exact logical payload.
// Importing it into another cache root recreates the generation there, and the
// ordinary setup-prefix restore path consumes it by prefix_sha256. The runtime
// never trains a cartridge; it only moves and validates one.
inline constexpr uint64_t cartridge_schema = 1;
inline constexpr uint64_t max_cartridge_manifest_bytes = 256ull * 1024;

inline bool cartridge_identity_matches(const json & manifest, const llama_storage_chain::identity & id) {
 return manifest.is_object() && manifest.value("profile_id",std::string())==id.profile_id &&
        manifest.value("model_id",std::string())==id.model_id &&
        manifest.value("config_id",std::string())==id.config_id;
}

// Reads the shared setup generation of `root` and writes the cartridge. Returns
// false with a reason when there is no generation or it cannot be copied.
inline bool export_cartridge(const std::string &root, const llama_storage_chain::identity &id,
        const std::string &branch, const fs::path &directory, std::string &reason) {
 reason.clear();
 try {
  llama_storage_chain::options options;
  auto source=llama_storage_chain::reader::try_open_head(root,id,branch,options);
  if(!source){reason="no setup-prefix generation to export";return false;}
  const auto info=source->info();
  if(!info.logical_bytes || info.logical_bytes>llama_storage::maximum_file_offset){
   reason="setup-prefix generation is empty or not representable";return false;
  }
  std::error_code ec;fs::create_directories(directory,ec);
  if(ec){reason="cartridge directory cannot be created";return false;}
  const auto payload=directory/"payload.bin";
  {
   std::ofstream out(payload,std::ios::binary|std::ios::trunc);
   if(!out){reason="cartridge payload cannot be created";return false;}
   source->visit_verified(0,info.logical_bytes,[&](uint64_t,const unsigned char *data,size_t bytes){
    out.write(reinterpret_cast<const char *>(data),std::streamsize(bytes));
   });
   if(!out){reason="cartridge payload write failed";return false;}
  }
  const auto payload_sha=sha_file(payload);
  if(!hex64(payload_sha)){reason="cartridge payload hash failed";return false;}
  const json manifest{{"schema",cartridge_schema},{"kind","kv_cartridge_v1"},
   {"profile_id",id.profile_id},{"model_id",id.model_id},{"config_id",id.config_id},
   {"prefix_sha256",info.prefix_hash},{"logical_bytes",info.logical_bytes},
   {"block_bytes",info.block_bytes},{"user_metadata",info.user_metadata},
   {"user_metadata_sha256",digest(info.user_metadata)},
   {"payload_file","payload.bin"},{"payload_sha256",payload_sha}};
  const auto text=manifest.dump(2)+"\n";
  if(text.size()>max_cartridge_manifest_bytes){reason="cartridge manifest exceeds bound";return false;}
  std::ofstream out(directory/"manifest.json",std::ios::binary|std::ios::trunc);
  out<<text;
  if(!out){reason="cartridge manifest write failed";return false;}
  return true;
 } catch(const std::exception &ex){reason=ex.what();return false;}
}

// Validates the manifest against `id` and recreates the shared setup generation
// under `root`. An identical existing prefix is accepted; a different one is
// refused. On success `prefix` receives the cartridge prefix.
inline bool import_cartridge(const std::string &root, const llama_storage_chain::identity &id,
        const std::string &branch, const fs::path &directory, std::string &prefix, std::string &reason) {
 reason.clear();prefix.clear();
 try {
  std::ifstream in(directory/"manifest.json",std::ios::binary);
  if(!in){reason="cartridge manifest is missing";return false;}
  const std::string text((std::istreambuf_iterator<char>(in)),std::istreambuf_iterator<char>());
  if(text.empty() || text.size()>max_cartridge_manifest_bytes){reason="cartridge manifest is empty or exceeds bound";return false;}
  const json manifest=json::parse(text);
  if(storage_integer(manifest,"schema")!=cartridge_schema || manifest.value("kind",std::string())!="kv_cartridge_v1"){
   reason="unsupported cartridge format";return false;
  }
  if(!cartridge_identity_matches(manifest,id)){reason="cartridge belongs to another model identity";return false;}
  const auto prefix_sha=manifest.value("prefix_sha256",std::string());
  const auto payload_sha=manifest.value("payload_sha256",std::string());
  const auto metadata=manifest.value("user_metadata",std::string());
  const uint64_t logical=storage_integer(manifest,"logical_bytes");
  const uint64_t block=storage_integer(manifest,"block_bytes");
  if(!hex64(prefix_sha) || !hex64(payload_sha)){reason="cartridge identity is not a SHA-256";return false;}
  if(!logical || logical>llama_storage::maximum_file_offset || block<65536 || block>64ull*1024*1024 || (block&(block-1))){
   reason="cartridge geometry is outside bounds";return false;
  }
  if(metadata.size()>64*1024 || digest(metadata)!=manifest.value("user_metadata_sha256",std::string())){
   reason="cartridge metadata hash differs";return false;
  }
  const auto payload_name=manifest.value("payload_file",std::string());
  if(payload_name.empty() || payload_name.find("..")!=std::string::npos ||
          payload_name.find('/')!=std::string::npos || payload_name.find('\\')!=std::string::npos){
   reason="cartridge payload name is invalid";return false;
  }
  const auto payload=directory/fs::u8path(payload_name);
  if(!fs::is_regular_file(payload) || fs::file_size(payload)!=logical){reason="cartridge payload size differs";return false;}
  if(sha_file(payload)!=payload_sha){reason="cartridge payload hash differs";return false;}
  {
   llama_storage_chain::options existing_options;
   auto existing=llama_storage_chain::reader::try_open_head(root,id,branch,existing_options);
   if(existing){
    if(existing->info().prefix_hash!=prefix_sha){reason="another setup-prefix generation already owns this branch";return false;}
    prefix=prefix_sha;return true;
   }
  }
  llama_storage_chain::options options;
  options.block_bytes=block;
  auto writer=llama_storage_chain::writer::create(root,id,branch,std::string(),std::string(),std::string(),
   prefix_sha,logical,options,true,metadata);
  std::ifstream payload_in(payload,std::ios::binary);
  std::vector<char> buffer(1024*1024);
  while(payload_in){
   payload_in.read(buffer.data(),std::streamsize(buffer.size()));
   const auto bytes=size_t(payload_in.gcount());
   if(!bytes)break;
   writer->append(buffer.data(),bytes);
  }
  if(payload_in.bad()){writer->cancel_and_drain();reason="cartridge payload read failed";return false;}
  const auto node=writer->finish_and_publish();
  if(node.prefix_hash!=prefix_sha){reason="imported cartridge prefix changed";return false;}
  prefix=prefix_sha;return true;
 } catch(const std::exception &ex){reason=ex.what();return false;}
}
inline json facts(const std::string & path) {
 const auto name=canonical(path);
#if defined(_WIN32)
 WIN32_FILE_ATTRIBUTE_DATA d{};if(!GetFileAttributesExW(fs::u8path(name).c_str(),GetFileExInfoStandard,&d) || (d.dwFileAttributes&FILE_ATTRIBUTE_DIRECTORY))throw std::runtime_error("identity file is unavailable");
 const uint64_t size=(uint64_t(d.nFileSizeHigh)<<32)|d.nFileSizeLow;const uint64_t t=(uint64_t(d.ftLastWriteTime.dwHighDateTime)<<32)|d.ftLastWriteTime.dwLowDateTime;
 return {{"path",name},{"size",size},{"mtime",std::to_string(t)}};
#else
 return {}; // Native SSD policy is Windows-only; callers degrade via policy_unavailable.
#endif
}
// The native loader and its copied cache policies share the read pin.
struct input_generation {
 std::string path;
 json identity;
#if defined(_WIN32)
 HANDLE handle=INVALID_HANDLE_VALUE;
 BY_HANDLE_FILE_INFORMATION info{};
 ~input_generation(){if(handle!=INVALID_HANDLE_VALUE)CloseHandle(handle);}
#endif
 input_generation()=default;
 input_generation(const input_generation &)=delete;
 input_generation &operator=(const input_generation &)=delete;

 void validate() const {
#if defined(_WIN32)
  const auto same=[](const BY_HANDLE_FILE_INFORMATION &a,const BY_HANDLE_FILE_INFORMATION &b) {
   return a.dwVolumeSerialNumber==b.dwVolumeSerialNumber && a.nFileIndexHigh==b.nFileIndexHigh && a.nFileIndexLow==b.nFileIndexLow &&
    a.nFileSizeHigh==b.nFileSizeHigh && a.nFileSizeLow==b.nFileSizeLow &&
    a.ftLastWriteTime.dwHighDateTime==b.ftLastWriteTime.dwHighDateTime && a.ftLastWriteTime.dwLowDateTime==b.ftLastWriteTime.dwLowDateTime;
  };
  BY_HANDLE_FILE_INFORMATION held{},current{};
  HANDLE probe=CreateFileW(fs::u8path(path).c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_FLAG_SEQUENTIAL_SCAN,nullptr);
  if(probe==INVALID_HANDLE_VALUE)throw std::runtime_error("model input generation is unavailable");
  const bool ok=GetFileInformationByHandle(handle,&held) && GetFileInformationByHandle(probe,&current) && same(info,held) && same(info,current);
  CloseHandle(probe);
  if(!ok)throw std::runtime_error("model input generation changed; reload model before SSD reuse");
#endif
 }

 static std::shared_ptr<const input_generation> prepare(const std::string &name) {
#if defined(_WIN32)
  auto file=std::make_shared<input_generation>();
  file->path=canonical(name);
  file->handle=CreateFileW(fs::u8path(file->path).c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_FLAG_SEQUENTIAL_SCAN,nullptr);
  if(file->handle==INVALID_HANDLE_VALUE || !GetFileInformationByHandle(file->handle,&file->info) || (file->info.dwFileAttributes&FILE_ATTRIBUTE_DIRECTORY))
   throw std::runtime_error("cannot pin model input generation");
  file->identity=facts(file->path);
  file->identity["sha256"]=sha_file(fs::u8path(file->path),file->identity.at("size").get<uint64_t>());
  file->validate();
  return file;
#else
  (void)name;
  return {};
#endif
 }
};

// Native-owned external shard generations. No launcher-supplied hash is trusted.
struct auxiliary_inputs {
 json manifest;
 std::vector<std::shared_ptr<const input_generation>> files;
 void validate() const {
  for(const auto & file:files)file->validate();
 }

 static std::shared_ptr<auxiliary_inputs> prepare(std::vector<std::string> &paths,int lazy_mode,const json &speculation=json::object()) {
  if(paths.size()<2 && speculation.empty())return {};
#if defined(_WIN32)
  auto result=std::make_shared<auxiliary_inputs>();json rows=json::array();std::set<std::string> seen{canonical(paths.front())};
  for(size_t i=1;i<paths.size();++i){
   const auto name=canonical(paths[i]);if(!seen.insert(name).second)continue;
   auto file=input_generation::prepare(name);
   auto row=file->identity;
   row["volume_serial"]=file->info.dwVolumeSerialNumber;
   row["file_index"]=(uint64_t(file->info.nFileIndexHigh)<<32)|file->info.nFileIndexLow;
   rows.push_back(std::move(row));result->files.push_back(std::move(file));paths[i]=name;
  }
  if(rows.empty() && speculation.empty())return {};
  result->manifest={{"version",1},{"lazy_mode",lazy_mode},{"files",rows}};if(!speculation.empty())result->manifest["speculation"]=speculation;result->validate();return result;
#else
  (void)lazy_mode;(void)speculation;return {}; // Native automatic SSD policy is Windows-only.
#endif
 }
};
inline void bind_auxiliary(json &identity,const std::shared_ptr<const auxiliary_inputs> &actual,bool supplied) {
 if(actual){actual->validate();if(supplied && (!identity.contains("auxiliary_inputs") || identity.at("auxiliary_inputs")!=actual->manifest))throw std::runtime_error("external shard identity missing or mismatched; legacy PLE snapshot is incompatible");identity["auxiliary_inputs"]=actual->manifest;}
 else if(identity.contains("auxiliary_inputs"))throw std::runtime_error("policy external shards are absent from loaded model");
}

// An owned sibling is used only as a streaming bridge to the native sequence
// file APIs. Never stage an entire owned draft KV state in a RAM vector.
struct draft_file {
 fs::path path;
 explicit draft_file(const fs::path &base) {
  static std::atomic<uint64_t> sequence{0};
  for(unsigned attempt=0;attempt<16;++attempt) {
   path=cache_io_path(fs::path(base.u8string()+".draft-"+std::to_string(
#if defined(_WIN32)
    GetCurrentProcessId()
#else
    0
#endif
   )+"-"+std::to_string(++sequence)));
#if defined(_WIN32)
   HANDLE h=CreateFileW(path.c_str(),GENERIC_WRITE,0,nullptr,CREATE_NEW,FILE_ATTRIBUTE_TEMPORARY,nullptr);
   if(h!=INVALID_HANDLE_VALUE){CloseHandle(h);return;}
   if(GetLastError()!=ERROR_FILE_EXISTS && GetLastError()!=ERROR_ALREADY_EXISTS)break;
#else
   if(!fs::exists(path)){std::ofstream f(path,std::ios::binary);if(f)return;}
#endif
  }
  path.clear();throw std::runtime_error("could not create owned draft state bridge");
 }
 ~draft_file(){if(!path.empty()){std::error_code ignored;fs::remove(path,ignored);}}
 draft_file(const draft_file&)=delete;draft_file&operator=(const draft_file&)=delete;
};
inline void copy_range(std::istream &in,std::ostream &out,uint64_t bytes) {
 std::array<char,64*1024> buffer{};
 while(bytes){const auto n=size_t(std::min<uint64_t>(bytes,buffer.size()));in.read(buffer.data(),std::streamsize(n));if(!in)throw std::runtime_error("truncated draft state range");out.write(buffer.data(),std::streamsize(n));if(!out)throw std::runtime_error("draft state range write failed");bytes-=n;}
}
constexpr uint32_t draft_magic=0x54464453,draft_stream_version=2;
constexpr uint64_t max_spec_state=16ull*1024*1024;
inline size_t append_draft_file(const fs::path &file,const fs::path &draft,const std::vector<uint8_t> &spec,
        uint64_t reserve=0ull,uint64_t per_file_limit=max_file_limit) {
 const uint64_t bytes=draft.empty()?0:fs::file_size(draft);if(spec.size()>max_spec_state)throw std::runtime_error("speculative appendix exceeds bounded workspace");
 if(per_file_limit>max_file_limit || per_file_limit<24 || spec.size()>per_file_limit-24 ||
    bytes>per_file_limit-24-spec.size() || fs::file_size(file)>per_file_limit-24-bytes-spec.size())
  throw std::runtime_error("speculative snapshot exceeds file limit");
 if(bytes && !disk_admit(bytes,fs::space(file.parent_path()).available,reserve))throw std::runtime_error("draft append would cross disk reserve");
 std::ofstream out(file,std::ios::binary|std::ios::app);if(!out)throw std::runtime_error("cannot append speculative state");
 const uint32_t magic=draft_magic,version=draft_stream_version;const uint64_t n_spec=spec.size();
 out.write(reinterpret_cast<const char*>(&magic),4);out.write(reinterpret_cast<const char*>(&version),4);out.write(reinterpret_cast<const char*>(&bytes),8);
 if(bytes){std::ifstream in(draft,std::ios::binary);copy_range(in,out,bytes);}
 out.write(reinterpret_cast<const char*>(&n_spec),8);if(n_spec)out.write(reinterpret_cast<const char*>(spec.data()),std::streamsize(n_spec));out.flush();if(!out)throw std::runtime_error("incomplete speculative appendix");return size_t(24+bytes+n_spec);
}
struct draft_appendix {std::unique_ptr<draft_file> native;std::vector<uint8_t> spec;size_t bytes=0;};
inline draft_appendix read_draft_file(const fs::path &file,size_t offset,uint64_t reserve=0ull,uint64_t per_file_limit=max_file_limit) {
 draft_appendix result;if(per_file_limit>max_file_limit || per_file_limit<24)throw std::runtime_error("invalid draft file limit");
 const uint64_t size=fs::file_size(file);if(size>per_file_limit || offset>size)throw std::runtime_error("draft appendix offset/file exceeds limit");if(offset==size)return result;
 std::ifstream in(file,std::ios::binary);in.seekg(std::streamoff(offset));uint32_t magic=0,version=0;uint64_t bytes=0,n_spec=0;
 in.read(reinterpret_cast<char*>(&magic),4);in.read(reinterpret_cast<char*>(&version),4);in.read(reinterpret_cast<char*>(&bytes),8);
 if(!in || magic!=draft_magic || version!=draft_stream_version || size-offset<24 || bytes>size-offset-24 || bytes>per_file_limit)throw std::runtime_error("invalid streamed draft appendix");
 if(bytes && !disk_admit(bytes,fs::space(file.parent_path()).available,reserve))throw std::runtime_error("draft extraction would cross disk reserve");
 if(bytes){result.native=std::make_unique<draft_file>(file);std::ofstream out(result.native->path,std::ios::binary|std::ios::trunc);copy_range(in,out,bytes);out.flush();if(!out)throw std::runtime_error("incomplete extracted draft state");}
 in.read(reinterpret_cast<char*>(&n_spec),8);if(!in || n_spec>max_spec_state || n_spec!=size-offset-24-bytes)throw std::runtime_error("invalid speculative state length");
 result.spec.resize(size_t(n_spec));if(n_spec)in.read(reinterpret_cast<char*>(result.spec.data()),std::streamsize(n_spec));if(!in)throw std::runtime_error("truncated speculative state");result.bytes=size_t(24+bytes+n_spec);return result;
}

inline std::string module_path(const std::string & name) {
#if defined(_WIN32)
 std::wstring w(name.begin(),name.end());HMODULE m=name=="llama-server.exe"?nullptr:GetModuleHandleW(w.c_str());if(!m && name!="llama-server.exe")throw std::runtime_error("identity module is not loaded");
 std::array<wchar_t,32768> b{};const auto n=GetModuleFileNameW(m,b.data(),DWORD(b.size()));if(!n || n>=b.size())throw std::runtime_error("module path unavailable");return fs::path(std::wstring(b.data(),n)).u8string();
#else
 (void)name;return {}; // Native SSD policy is Windows-only; callers degrade via policy_unavailable.
#endif
}
// The identity must describe the runtime that is actually executing. A
// statically linked build legitimately loads fewer shared modules than the
// packaged ROCm build, and hardcoding the packaged set made the SSD feature
// unreachable there. Every module present in this process is pinned; none is
// invented and none that exists is skipped.
inline std::vector<std::string> loaded_runtime_modules() {
#if defined(_WIN32)
 static const char * known[]={"llama-server.exe","llama-server-impl.dll","llama-common.dll","llama.dll","ggml-hip.dll","ggml-cpu.dll","ggml.dll"};
 std::vector<std::string> out;
 for(const char * n:known){
  const std::string name(n);
  if(name=="llama-server.exe"){out.push_back(name);continue;}
  std::wstring w(name.begin(),name.end());
  if(GetModuleHandleW(w.c_str())!=nullptr)out.push_back(name);
 }
 return out;
#else
 return {};
#endif
}
inline bool allowed_model(const std::string & id) {
 static const std::set<std::string> a={
  "glm-4-9b-chat-1m-Q4_K_M.gguf","glm-4-9b-chat-1m.i1-Q4_K_S.gguf",
  "Huihui-Qwythos-9B-Claude-Mythos-5-1M-abliterated-Q4_K.gguf",
  "PINQWEN-3.5-9B-1M-BF16.i1-Q4_K_S.gguf","Qwen2.5-7B-Instruct-1M-Q4_K_S.gguf",
  "Qwythos-9B-Claude-Mythos-5-1M-heretic-abliterated.i1-Q4_K_S.gguf","Qwythos-9B-Claude-Mythos-5-1M-Q4_K_M.gguf"};return a.count(id)!=0;
}
inline bool valid_policy_model_id(const std::string &id) {
 if(id.empty() || id.size()>1024 || id=="." || id=="..")return false;
 size_t segment_start=0;
 for(size_t i=0;i<id.size();++i){
  const auto c=static_cast<unsigned char>(id[i]);
  if(c=='/'){
   const auto segment=id.substr(segment_start,i-segment_start);
   if(segment.empty() || segment=="." || segment=="..")return false;
   segment_start=i+1;continue;
  }
  if(c<0x20 || c==0x7f || c=='\\' || c==':' || c=='<' || c=='>' || c=='"' || c=='|' || c=='?' || c=='*')return false;
 }
 const auto tail=id.substr(segment_start);
 if(tail.empty() || tail=="." || tail=="..")return false;
 return true;
}
inline bool valid_policy_entries(const json &root,std::set<std::string> *out=nullptr) {
 try {
  const auto schema=root.at("schema").get<uint64_t>();
  if(schema!=3 && schema!=policy_schema)return false;
  const auto &entries=root.at("entries");if(!entries.is_array())return false;
  const auto count=entries.size();if((schema==3 && count!=6 && count!=7) || (schema==policy_schema && count>max_policy_entries))return false;
  std::set<std::string> ids;
  for(const auto &entry:entries) {
   const auto id=entry.at("model_id").get<std::string>();
   if((schema==3?!allowed_model(id):!valid_policy_model_id(id)) || !ids.insert(id).second || entry.at("identity").at("model_id")!=id || !hex64(entry.at("fingerprint").get<std::string>()))return false;
  }
  if(schema==3 && ids.size()==6 && ids.count("glm-4-9b-chat-1m-Q4_K_M.gguf"))return false;
  if(out)*out=std::move(ids);return true;
 }catch(...){return false;}
}
inline bool allowed_kind(const std::string &k) {
 if(k=="setup" || k=="turn" || k=="tools_append")return true;
 if(k.rfind("rolling_",0)==0)return hex64(k.substr(8));
 if(k.rfind("checkpoint_",0)!=0)return false;
 const auto n=k.substr(11);if(n.empty() || n.find_first_not_of("0123456789")!=std::string::npos)return false;
 try{const auto v=std::stoull(n);return v>=4096 && v<=9*4096 && v%4096==0;}catch(...){return false;}
}
// A separate durable generation for each model/conversation. The namespace is
// only a lookup hint; restore still validates the actual causal token prefix.
// Never infer identity from prompt text: clients without a stable conversation
// ID, a stable chat identity can create the first rolling checkpoint as soon
// as the first user request arrives. Never infer identity from prompt text.
template<class Json> inline std::string rolling_kind(const Json &request,const std::string &chat_id={}) {
 if(!request.contains("messages") || !request.at("messages").is_array())return {};
 bool have_user=false;
 for(const auto &message:request.at("messages")) {
  if(!message.is_object())continue;
  const auto role=message.value("role",std::string());
  if(role=="system" || role=="developer") {
   if(message.contains("content") && message.at("content").is_string()) {
    std::string content=message.at("content").template get<std::string>();
    std::transform(content.begin(),content.end(),content.begin(),[](unsigned char c){return char(std::tolower(c));});
    if(content.find("generate a chat title")!=std::string::npos || content.find("generate a title for this conversation")!=std::string::npos)return {};
   }
  }
  if(role=="user")have_user=true;
 }
 if(!have_user)return {};
 std::string identity;
 if(!chat_id.empty() && chat_id.size()<=1024)identity="chat-id:"+chat_id;
 if(identity.empty() && request.contains("metadata") && request.at("metadata").is_object()) {
  const auto &meta=request.at("metadata");
  for(const auto *key:{"cache_chat_id","chat_id","conversation_id"}) {
   if(meta.contains(key) && meta.at(key).is_string()) {
    const auto value=meta.at(key).template get<std::string>();
    if(!value.empty() && value.size()<=1024){identity="chat-id:"+value;break;}
   }
  }
 }
 if(identity.empty())return {};
 // Without a stable chat identity, only exact ordinary prompt-prefix reuse is available.
 return "rolling_"+digest(identity);
}
inline json read_json(const fs::path & p,size_t cap=1024*1024) { if(fs::file_size(p)>cap)throw std::runtime_error("JSON exceeds limit");std::ifstream f(p,std::ios::binary);if(!f)throw std::runtime_error("JSON unavailable");json j;f>>j;return j; }
class lock {
#if defined(_WIN32)
 HANDLE h=INVALID_HANDLE_VALUE;
#endif
public:
 explicit lock(const fs::path & p) {
#if defined(_WIN32)
 // CREATE_NEW establishes ownership before DELETE_ON_CLOSE is allowed. A
 // pre-existing regular/reparse/foreign lock is busy and remains untouched.
 h=CreateFileW(p.c_str(),GENERIC_READ|GENERIC_WRITE|DELETE,0,nullptr,CREATE_NEW,
  FILE_ATTRIBUTE_TEMPORARY|FILE_FLAG_DELETE_ON_CLOSE|FILE_FLAG_OPEN_REPARSE_POINT,nullptr);
#else
 (void)p;
#endif
 }
 lock(const lock &)=delete;lock &operator=(const lock &)=delete;
 ~lock(){
#if defined(_WIN32)
 if(h!=INVALID_HANDLE_VALUE)CloseHandle(h);
#endif
 }
 explicit operator bool() const {
#if defined(_WIN32)
 return h!=INVALID_HANDLE_VALUE;
#else
 return false;
#endif
 }
};
inline void flush_file(const fs::path & p) {
#if defined(_WIN32)
 HANDLE h=CreateFileW(p.c_str(),GENERIC_READ|GENERIC_WRITE,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);if(h==INVALID_HANDLE_VALUE)throw std::runtime_error("cannot flush cache");const bool ok=FlushFileBuffers(h)!=0;CloseHandle(h);if(!ok)throw std::runtime_error("cache flush failed");
#else
 (void)p; // Native SSD policy is Windows-only; callers degrade via policy_unavailable.
#endif
}
inline void replace(const fs::path & from,const fs::path & to) {
#if defined(_WIN32)
 if(!MoveFileExW(from.c_str(),to.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH))throw std::runtime_error("cache publish failed");
#else
 (void)from;(void)to; // Native SSD policy is Windows-only; callers degrade via policy_unavailable.
#endif
}

inline std::string publication_nonce() {
 static std::atomic<uint64_t> sequence{0};
 const auto now=std::chrono::high_resolution_clock::now().time_since_epoch().count();
 return digest(std::to_string(now)+":"+std::to_string(++sequence)
#if defined(_WIN32)
  +":"+std::to_string(GetCurrentProcessId())
#endif
 ).substr(0,16);
}

#if defined(_WIN32)
// All new publication operations use held objects. Directory pins prevent
// ancestor replacement; a fixed pointer still assumes a private cache namespace
// and cooperating clients, not authentication against arbitrary same-user code.
struct cache_handle {
 HANDLE value=INVALID_HANDLE_VALUE;
 explicit cache_handle(HANDLE value=INVALID_HANDLE_VALUE):value(value){}
 ~cache_handle(){if(value!=INVALID_HANDLE_VALUE)CloseHandle(value);}
 cache_handle(const cache_handle&)=delete;cache_handle&operator=(const cache_handle&)=delete;
};
inline void cache_require(bool value,const char *reason){if(!value)throw std::runtime_error(reason);}
inline bool cache_same_prefix(const std::wstring &value,const std::wstring &prefix) {
 return value.size()>=prefix.size() && CompareStringOrdinal(value.data(),int(prefix.size()),prefix.data(),int(prefix.size()),TRUE)==CSTR_EQUAL;
}
struct cache_directory_pin {
 std::vector<std::unique_ptr<cache_handle>> ancestors;std::wstring name;
 explicit cache_directory_pin(const fs::path &input) {
  std::vector<wchar_t> full(32768);
  const DWORD n=GetFullPathNameW(input.c_str(),DWORD(full.size()),full.data(),nullptr);
  cache_require(n && n<full.size(),"cannot resolve cache publication directory");
  std::wstring path(full.data(),n);std::replace(path.begin(),path.end(),L'/',L'\\');
  if(path.rfind(L"\\\\?\\",0)==0 && path.size()>6 && path[5]==L':')path.erase(0,4);
  while(path.size()>3 && path.back()==L'\\')path.pop_back();
  cache_require(path.size()>=3 && path[1]==L':' && path[2]==L'\\',"cache publication requires a local absolute volume");
  for(size_t end=3;;) {
   const auto component=std::wstring(L"\\\\?\\")+path.substr(0,end);
   auto h=std::make_unique<cache_handle>(CreateFileW(component.c_str(),FILE_READ_ATTRIBUTES,
    FILE_SHARE_READ|FILE_SHARE_WRITE,nullptr,OPEN_EXISTING,FILE_FLAG_BACKUP_SEMANTICS|FILE_FLAG_OPEN_REPARSE_POINT,nullptr));
   FILE_ATTRIBUTE_TAG_INFO tag={};
   cache_require(h->value!=INVALID_HANDLE_VALUE && GetFileInformationByHandleEx(h->value,FileAttributeTagInfo,&tag,sizeof(tag)) &&
    (tag.FileAttributes&FILE_ATTRIBUTE_DIRECTORY) && !(tag.FileAttributes&FILE_ATTRIBUTE_REPARSE_POINT),"cache publication ancestor is unavailable or a reparse point");
   ancestors.push_back(std::move(h));if(end==path.size())break;
   const auto next=path.find(L'\\',end+(end==3?0:1));end=next==std::wstring::npos?path.size():next;
  }
  const DWORD count=GetFinalPathNameByHandleW(ancestors.back()->value,full.data(),DWORD(full.size()),FILE_NAME_NORMALIZED|VOLUME_NAME_GUID);
  cache_require(count && count<full.size(),"cache publication volume identity unavailable");
  name.assign(full.data(),count);if(name.back()!=L'\\')name+=L'\\';
 }
 void validate(HANDLE file) const {
  FILE_ATTRIBUTE_TAG_INFO tag={};std::vector<wchar_t> full(32768);
  const DWORD n=GetFinalPathNameByHandleW(file,full.data(),DWORD(full.size()),FILE_NAME_NORMALIZED|VOLUME_NAME_GUID);
  cache_require(n && n<full.size() && GetFileInformationByHandleEx(file,FileAttributeTagInfo,&tag,sizeof(tag)) &&
   !(tag.FileAttributes&(FILE_ATTRIBUTE_DIRECTORY|FILE_ATTRIBUTE_REPARSE_POINT)),"cache publication object is not a regular held file");
  const std::wstring actual(full.data(),n);
  cache_require(cache_same_prefix(actual,name) && actual.find(L'\\',name.size())==std::wstring::npos,"cache publication object escaped pinned directory");
 }
};
struct legacy_cache_pin {
 llama_storage::workspace_ticket metadata;
 cache_directory_pin parent;
 cache_handle file;
 static llama_storage::workspace_ticket reserve_metadata() {
  // Bounded 32768-wide-character paths, ancestor handle holders and their
  // growth/padding; held until the ancestor pins and file have closed.
  auto ticket=llama_storage::shared_workspace().try_acquire(2ull*1024*1024);
  if(!ticket)throw std::runtime_error("legacy snapshot pin metadata workspace is busy");
  return ticket;
 }
 explicit legacy_cache_pin(const fs::path &path):metadata(reserve_metadata()),parent(path.parent_path()),
  file(CreateFileW((parent.name+path.filename().wstring()).c_str(),GENERIC_READ|FILE_READ_ATTRIBUTES,
   FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_FLAG_OPEN_REPARSE_POINT|FILE_FLAG_SEQUENTIAL_SCAN,nullptr)) {
  cache_require(file.value!=INVALID_HANDLE_VALUE,"cannot pin legacy snapshot against writes/replacement");
  parent.validate(file.value);
 }
};
inline void cache_dispose(HANDLE file) noexcept {
 if(file!=INVALID_HANDLE_VALUE){FILE_DISPOSITION_INFO info={TRUE};SetFileInformationByHandle(file,FileDispositionInfo,&info,sizeof(info));}
}
inline void cache_rename(HANDLE file,std::wstring name,bool replace_existing) {
 if(name.rfind(L"\\\\?\\",0)==0)name[1]=L'?'; // native NT volume spelling for FileRenameInfo
 std::vector<unsigned char> data(sizeof(FILE_RENAME_INFO)+(name.size()+1)*sizeof(wchar_t));
 auto *info=reinterpret_cast<FILE_RENAME_INFO*>(data.data());
 info->ReplaceIfExists=replace_existing?TRUE:FALSE;info->RootDirectory=nullptr;
 info->FileNameLength=DWORD(name.size()*sizeof(wchar_t));std::memcpy(info->FileName,name.data(),info->FileNameLength);
 cache_require(SetFileInformationByHandle(file,FileRenameInfo,info,DWORD(data.size()))!=FALSE,"cache held manifest publication failed");
}
inline void publish_cache_manifest(const cache_directory_pin &parent,const fs::path &manifest,const json &meta) {
 const auto leaf=manifest.filename().wstring();
 cache_require(leaf.rfind(L"auto-v3-",0)==0 && leaf.size()==8+64+5 && leaf.substr(leaf.size()-5)==L".json","invalid native manifest basename");
 // Refuse foreign links/directories before the final object rename. Same-user
 // replacement after this check is outside the cooperating-cache boundary.
 const DWORD attrs=GetFileAttributesW((parent.name+leaf).c_str());
 if(attrs!=INVALID_FILE_ATTRIBUTES)cache_require(!(attrs&(FILE_ATTRIBUTE_DIRECTORY|FILE_ATTRIBUTE_REPARSE_POINT)),"cache manifest is a reparse point or directory");
 else cache_require(GetLastError()==ERROR_FILE_NOT_FOUND,"cache manifest attributes unavailable");
 const auto bytes=meta.dump();cache_require(!bytes.empty() && bytes.size()<=1024*1024,"cache manifest exceeds bounded JSON limit");
 const auto temporary=parent.name+L"auto-v4-manifest-"+fs::u8path(publication_nonce()).wstring()+L".pending";
 cache_handle file(CreateFileW(temporary.c_str(),GENERIC_WRITE|DELETE|FILE_READ_ATTRIBUTES,FILE_SHARE_READ,nullptr,CREATE_NEW,
  FILE_ATTRIBUTE_TEMPORARY|FILE_FLAG_OPEN_REPARSE_POINT,nullptr));
 cache_require(file.value!=INVALID_HANDLE_VALUE,"cache manifest CREATE_NEW failed");
 bool renamed=false;
 try {
  parent.validate(file.value);DWORD wrote=0;
  cache_require(WriteFile(file.value,bytes.data(),DWORD(bytes.size()),&wrote,nullptr) && wrote==bytes.size() && FlushFileBuffers(file.value),"cache manifest write/flush failed");
  cache_rename(file.value,parent.name+leaf,true);renamed=true;
 }catch(...){if(!renamed)cache_dispose(file.value);throw;}
}
#endif

inline json storage_metrics_json(const llama_storage::stream_metrics &metrics) {
 const auto &profile=metrics.profile;
 const auto finite=[](double value)->json{return std::isfinite(value)?json(value):json(nullptr);};
 const auto tuning=[](const llama_storage_tuning &v){return json{{"mode",v.mode},{"block_bytes",v.block_bytes},{"queue_depth",v.queue_depth},{"calibration_bytes_per_second",v.bytes_per_second}};};
 const std::pair<const char*,double> stages[]={{"setup",metrics.setup_ms},{"read_io",metrics.read_io_ms},{"write_io",metrics.write_io_ms},
  {"hash_wait",metrics.hash_wait_ms},{"flush",metrics.flush_ms},{"verification",metrics.verify_ms},{"copy",metrics.copy_ms}};
 auto largest=stages[0];for(const auto &stage:stages)if(std::isfinite(stage.second) && stage.second>largest.second)largest=stage;
 return {{"logical_bytes",metrics.logical_bytes},{"physical_bytes",metrics.physical_bytes},{"read_bytes",metrics.read_bytes},{"written_bytes",metrics.written_bytes},
  {"workspace_peak_bytes",metrics.workspace_peak_bytes},{"io_mode",metrics.io_mode},{"io_block_bytes",metrics.io_block_bytes},{"io_queue_depth",metrics.io_queue_depth},
  {"metadata_buffered_attempted",metrics.metadata_buffered_attempted},{"metadata_buffered_succeeded",metrics.metadata_buffered_succeeded},
  {"metadata_buffered_reopen_error",metrics.metadata_buffered_reopen_error},{"metadata_io_mode",metrics.metadata_io_mode},
  {"metadata_buffered_read_bytes",metrics.metadata_buffered_read_bytes},
  {"staging_pin_attempted",metrics.staging_pin_attempted},{"staging_pin_succeeded",metrics.staging_pin_succeeded},
  {"staging_pin_fallback",metrics.staging_pin_fallback},{"staging_pinned_bytes",metrics.staging_pinned_bytes},{"staging_pin_ms",metrics.staging_pin_ms},
  {"normal_io_priority_set_succeeded",metrics.normal_io_priority_set_succeeded},{"normal_io_priority_error",metrics.normal_io_priority_error},
  {"normal_io_priority_scope","per-file SET result; underlying driver honor is not independently proven"},
  {"total_ms",metrics.total_ms},{"setup_ms",metrics.setup_ms},{"read_io_ms",metrics.read_io_ms},{"write_io_ms",metrics.write_io_ms},
  {"setup_path_pin_ms",metrics.setup_path_pin_ms},{"setup_profile_lookup_ms",metrics.setup_profile_lookup_ms},
  {"setup_pool_metadata_ms",metrics.setup_pool_metadata_ms},{"setup_open_validate_ms",metrics.setup_open_validate_ms},
  {"setup_queue_create_ms",metrics.setup_queue_create_ms},{"setup_frame_io_ms",metrics.setup_frame_io_ms},
  {"setup_table_verify_ms",metrics.setup_table_verify_ms},{"setup_worker_start_ms",metrics.setup_worker_start_ms},
  {"setup_phase_definition","coarse disjoint constructor wall intervals; minor geometry/bookkeeping is outside these subintervals"},
  {"authentication_tail_ms",finite(metrics.authentication_tail_ms)},
  {"authentication_tail_definition","reader wall gap from final payload completion-packet processing to final leaf authentication; null while unavailable, not CPU or a worker sum"},
  {"logical_MB_per_second",metrics.total_ms>0?metrics.logical_bytes/(metrics.total_ms*1000.0):0.0},
  {"physical_MB_per_second",metrics.total_ms>0?metrics.physical_bytes/(metrics.total_ms*1000.0):0.0},
  {"hash_cpu_ms",metrics.hash_cpu_ms},{"hash_wait_ms",metrics.hash_wait_ms},{"flush_ms",metrics.flush_ms},{"verify_ms",metrics.verify_ms},{"copy_ms",metrics.copy_ms},
  {"hash_leaf_work_wall_sum_ms",metrics.hash_leaf_work_wall_sum_ms},
  {"hash_leaf_work_definition","sum of active leaf-hashing wall intervals across overlapping workers; not CPU or critical-path time"},
  {"read_unique_bytes",metrics.read_unique_bytes},{"read_reread_bytes",metrics.read_reread_bytes},
  {"read_at_calls",metrics.read_at_calls},{"visit_verified_calls",metrics.visit_verified_calls},
  {"trace",{{"io_requests",metrics.io_requests},{"peak_outstanding",metrics.io_peak_outstanding},{"mean_outstanding",metrics.io_mean_outstanding},
    {"guard_checks",metrics.guard_checks},{"guard_query_ms",metrics.guard_query_ms},{"io_submit_api_ms",metrics.io_submit_api_ms},
    {"io_completion_wait_ms",metrics.io_completion_wait_ms},{"io_queue_holes_ms",metrics.io_qd_holes_ms},{"io_ready_holes_ms",metrics.io_ready_holes_ms},
    {"io_empty_ms",metrics.io_empty_ms},{"chunk_to_submit_mean_ms",metrics.chunk_to_submit_mean_ms},{"chunk_to_submit_max_ms",metrics.chunk_to_submit_max_ms},
    {"submission_start_span_ms",metrics.io_submission_start_span_ms},{"submit_mutex_wait_ms",metrics.io_submit_mutex_wait_ms},
    {"submit_mutex_wait_max_ms",metrics.io_submit_mutex_wait_max_ms},{"submit_mutex_acquisitions",metrics.io_submit_mutex_acquisitions},
    {"error_mutex_wait_ms",metrics.io_error_mutex_wait_ms},{"error_mutex_wait_max_ms",metrics.io_error_mutex_wait_max_ms},
    {"error_mutex_acquisitions",metrics.io_error_mutex_acquisitions},{"io_relock_wait_ms",metrics.io_relock_wait_ms},
    {"sync_failed_requests",metrics.io_sync_failed_requests},{"completion_packets",metrics.io_completion_packets},
    {"pending_requests",metrics.io_pending_requests},{"submitting_requests",metrics.io_submitting_requests},
    {"sync_accepted_requests",metrics.io_sync_accepted_requests},{"async_accepted_requests",metrics.io_async_accepted_requests},
    {"job_callbacks",metrics.io_job_callbacks},{"cancel_during_submit",metrics.io_cancel_during_submit},
    {"post_accept_cancelled",metrics.io_post_accept_cancelled},{"peak_submitting",metrics.io_peak_submitting},
    {"hash_completion_mean_ms",metrics.hash_completion_mean_ms},{"hash_completion_max_ms",metrics.hash_completion_max_ms},
    {"slot_wait_ms",metrics.slot_wait_ms},{"slot_wait_events",metrics.slot_wait_events},
    {"verified_leaf_wait_ms",metrics.verified_leaf_wait_ms},{"verified_leaf_wait_events",metrics.verified_leaf_wait_events},
    {"prefetch_no_slot_events",metrics.prefetch_no_slot_events},{"prefetch_scheduled_leaves",metrics.prefetch_scheduled_leaves},
    {"prefetch_busy_at_refusal_max",metrics.prefetch_busy_at_refusal_max},{"prime_no_slot_events",metrics.prime_no_slot_events},
    {"prefetch_view_reclaimed_slots",metrics.prefetch_view_reclaimed_slots},
    {"mean_outstanding_scope","software requests in flight; not physical device queue depth"},
    {"hash_backpressure_events",metrics.hash_backpressure_events},{"hash_backpressure_wait_ms",metrics.hash_backpressure_wait_ms},
    {"producer_wait_ms",metrics.producer_wait_ms},{"producer_wait_hash_ms",metrics.producer_wait_hash_ms},{"producer_wait_io_ms",metrics.producer_wait_io_ms},
    {"metadata_write_count",metrics.metadata_write_count},{"metadata_table_write_bytes",metrics.metadata_table_write_bytes},{"metadata_footer_write_bytes",metrics.metadata_footer_write_bytes}}},
  {"largest_observed_stage",largest.first},{"stage_intervals_overlap",true},
  {"profile",{{"status",profile.status},{"revision",profile.profile_revision},{"volume_id",profile.volume_id},{"filesystem",profile.filesystem},
    {"alignment_bytes",profile.alignment_bytes},{"logical_sector_bytes",profile.logical_sector_bytes},{"physical_sector_bytes",profile.physical_sector_bytes},
    {"read",tuning(profile.read)},{"write",tuning(profile.write)}}}};
}
struct policy {
 bool enabled=false;bool capture_pending=false;
 fs::path dir,state,manifest,storage_profile_root;std::string model_id,fingerprint,model_slot,kind="setup",prefix_hash,last_capture,last_tool_hash;
 std::shared_ptr<llama_storage::verified_reader> storage_reader;
 std::string chain_profile,chain_chat,chain_branch,chain_setup_prefix,chain_restore_parent,chain_restore_prior,chain_restore_chat;
 // Borrowed only during a synchronous idle export; producer destruction must
 // drain all I/O/hash workers before the caller clears this callback context.
 llama_storage_abort_callback transient_abort=nullptr;
 void *transient_abort_data=nullptr;
 std::shared_ptr<void> legacy_reader_pin;
 llama_storage::stream_result storage_state;
 bool framed_state=false;
 json last_stream_metrics=json::object();
 std::shared_ptr<const auxiliary_inputs> auxiliary;
 std::shared_ptr<const input_generation> projector;
 json identity;uint64_t max_model=UINT64_MAX,max_file=max_file_limit;
 // 1159 - environment lock. The components the policy does not own are set by
 // the runtime before configure(); the key is derived from the validated
 // identity plus those facts and becomes part of the in-memory fingerprint
 // (the host launcher keeps owning the policy file's own fingerprint).
 // Guards the environment-lock fields below. refresh_environment_lock() writes
 // them on the main loop while /props reads them from an HTTP thread; policy
 // copies share the mutex because they describe the same environment.
 mutable std::shared_ptr<std::mutex> environment_mutex = std::make_shared<std::mutex>();
 std::string environment_tool_manifest;
 std::vector<std::string> environment_adapters;
 std::map<std::string,std::string> environment_extras;
 std::string environment_lock_key;
 common_environment_manifest environment_manifest;
 // True when the live adapter stack or steering generation differs from the
 // one this policy was configured with. A change retires the environment
 // identity: the next configure derives a new lock, so old snapshots fail
 // their environment check as a validated miss instead of being restored.
 bool environment_changed(const std::vector<std::string> & adapters, const std::string & steering) const {
  if (adapters != environment_adapters) return true;
  return steering != steering_generation;
 }
 // A snapshot must carry the environment lock whenever the live environment
 // can differ from the byte-identical unadapted/unsteered runtime. With an
 // adapter or steering active, a snapshot without the field cannot be
 // validated, so it is refused as a miss - never restored. With neither
 // active the identity is byte-identical to the old runtime and the field
 // stays optional for old snapshots.
 bool environment_lock_required() const {
  return !environment_adapters.empty() || !steering_generation.empty();
 }
 bool environment_lock_mismatch(const json & metadata) const {
  std::lock_guard<std::mutex> lock(*environment_mutex);
  if (metadata.contains("environment_lock")) {
   return metadata.at("environment_lock") != environment_lock_key;
  }
  return environment_lock_required();
 }
 static json environment_manifest_json(const common_environment_manifest & manifest) {
  json out=json::object();
  out["model"]=manifest.model;out["chat_template"]=manifest.chat_template;
  out["tool_manifest"]=manifest.tool_manifest;out["adapters"]=manifest.adapters;
  out["runtime"]=manifest.runtime;json extras=json::object();
  for(const auto &kv:manifest.extras)extras[kv.first]=kv.second;
  out["extras"]=std::move(extras);
  return out;
 }
 json environment_status() const {
  std::lock_guard<std::mutex> lock(*environment_mutex);
  return {{"key",environment_lock_key},{"schema",common_environment_lock::schema_version},
          {"manifest",environment_manifest_json(environment_manifest)}};
 }
 void refresh_environment_lock(const json & templates) {
  common_environment_manifest manifest;
  manifest.model = common_environment_identity("model",
          identity.contains("model") ? identity.at("model").dump() : std::string());
  manifest.chat_template = common_environment_identity("chat-template",
          templates.value("default_sha256", std::string()) + ":" +
          templates.value("tool_use_sha256", std::string()));
  manifest.tool_manifest = common_environment_identity("tool-manifest",
          environment_tool_manifest.empty() ? std::string("unannotated") : environment_tool_manifest);
  manifest.adapters = environment_adapters;
  manifest.runtime = common_environment_identity("runtime",
          (identity.contains("runtime_files") ? identity.at("runtime_files").dump() : std::string()) + "\n" +
          (identity.contains("config") ? identity.at("config").dump() : std::string()) + "\n" +
          (identity.contains("env") ? identity.at("env").dump() : std::string()));
  for(const auto &extra:environment_extras) manifest.extras[extra.first]=extra.second;
  manifest.extras["prefix_mode"]=prefix_mode;
  manifest.extras["steering_generation"]=steering_generation.empty()?std::string("none"):steering_generation;
  manifest.extras["media_cache_dir"]=(storage_profile_root/"media").u8string();
  if(!environment_media_schema.empty()) manifest.extras["media_cache_schema"]=environment_media_schema;
  const std::string key=common_environment_lock_key(manifest);
  std::lock_guard<std::mutex> lock(*environment_mutex);
  environment_manifest=manifest;
  environment_lock_key=key;
 }
 std::string environment_media_schema;
 // Absent policy field preserves the historic 20 GB reserve. New generic
 // policies write zero, retaining only the commit margin.
 uint64_t reserve_disk_bytes=0ull;
 // 1263 - optional compressed setup prefix. Off by default: the on-disk node
 // format only changes when an operator enables it, and every reader accepts
 // both the legacy and the compressed format.
 bool compress_chain_prefix=false;
 double last_export_ms=0,last_hash_ms=0,last_prior_validation_ms=0,last_commit_ms=0;
 void disable(){enabled=false;capture_pending=false;storage_reader.reset();legacy_reader_pin.reset();framed_state=false;}
 static void verify_file(json & expected,const std::string & actual,bool header) {
  const auto got=facts(actual);for(const auto *k:{"path","size","mtime"})if(expected.at(k)!=got.at(k))throw std::runtime_error(std::string("identity mismatch: ")+k);
  if(header){const auto n=expected.at("header_bytes").get<uint64_t>();if(n<24 || n>64ull*1024*1024 || n>got.at("size").get<uint64_t>())throw std::runtime_error("GGUF header limit");std::ifstream f(fs::u8path(actual),std::ios::binary);char magic[4]{};f.read(magic,4);if(std::string(magic,4)!="GGUF" || sha_file(fs::u8path(actual),n)!=expected.at("header_sha256"))throw std::runtime_error("GGUF header mismatch");}
 }
 bool configure(const std::string & path,const std::string & model,const std::string & mmproj,const json & config,const json & templates,std::string & reason,const std::function<std::string(const std::string&)> & resolve_module=module_path,const std::shared_ptr<const auxiliary_inputs> &actual_auxiliary={},
        const std::shared_ptr<const input_generation> &actual_projector={}) {
   // SSD prompt reuse is a required runtime feature. The legacy
   // MSTY_AUTO_SSD_CACHE_DISABLED variable is intentionally ignored so an
   // application setting cannot silently turn capture/restore off.
   disable();auxiliary=actual_auxiliary;projector=actual_projector;try {
   if(mmproj.empty() != (projector == nullptr) || (projector && projector->path!=canonical(mmproj)))
    throw std::runtime_error("loaded projector generation is missing or mismatched");
   if(projector){
    projector->validate();
    std::ifstream file(fs::u8path(projector->path),std::ios::binary);
    char magic[4]{};
    if(projector->identity.at("size").get<uint64_t>()<24 || !file.read(magic,4) || std::string_view(magic,4)!="GGUF")
     throw std::runtime_error("invalid GGUF projector header");
   }
   const auto policy_path=canonical(path);const auto root=read_json(fs::u8path(policy_path));
   const uint64_t configured_file=root.contains("max_file_bytes")?storage_integer(root,"max_file_bytes"):0;
   const uint64_t configured_model=root.contains("max_model_bytes")?storage_integer(root,"max_model_bytes"):0;
   max_file=disk_admitted_limit(configured_file,max_file_limit);
   reserve_disk_bytes=root.contains("reserve_disk_bytes")
     ? storage_integer(root,"reserve_disk_bytes") : 0ull;
   if(root.contains("compress_prefix_chain") && !root.at("compress_prefix_chain").is_boolean())
    throw std::runtime_error("compress_prefix_chain must be a boolean");
   compress_chain_prefix=root.contains("compress_prefix_chain") && root.at("compress_prefix_chain").get<bool>();
   const uint64_t reserve_margin=reserve_disk_bytes>0?disk_commit_margin:0ull;
    if(!valid_policy_entries(root) || root.at("prefix_mode")!=prefix_mode || max_file>max_file_limit ||
       reserve_disk_bytes>UINT64_MAX-reserve_margin || !valid_policy_ram_reserve(root.at("reserve_ram_bytes").get<uint64_t>()))throw std::runtime_error("policy schema/limits/count");
   const uint64_t root_model_limit=disk_admitted_limit(configured_model,UINT64_MAX);
   dir=fs::u8path(canonical(cache_io_path(fs::u8path(root.at("cache_dir").get<std::string>())).u8string()));if(!fs::is_directory(dir))throw std::runtime_error("cache directory unavailable");storage_profile_root=dir;
   std::set<std::string> ids;const json *entry=nullptr;
   for(const auto &e:root.at("entries")){const auto id=e.at("model_id").get<std::string>();ids.insert(id);if(e.at("identity").at("model").at("path")==canonical(model)){entry=&e;model_id=id;}}
   if(!entry){
    if(root.at("schema")!=policy_schema)throw std::runtime_error("model not admitted");
    const auto canonical_model=canonical(model);
    auto model_facts=facts(canonical_model);
    const auto header_bytes=std::min<uint64_t>(64ull*1024*1024,model_facts.at("size").get<uint64_t>());
    if(header_bytes<24)throw std::runtime_error("GGUF header limit");
    {std::ifstream mf(fs::u8path(canonical_model),std::ios::binary);char magic[4]{};mf.read(magic,4);if(std::string(magic,4)!="GGUF")throw std::runtime_error("invalid GGUF header");}
    model_facts["header_bytes"]=header_bytes;model_facts["header_sha256"]=sha_file(fs::u8path(canonical_model),header_bytes);
    const json mm_facts=projector ? projector->identity : json(nullptr);
    json runtime_files=json::array(),env_json=json::object();
    static const std::set<std::string> allowed_env={"GGML_CUDA_ENABLE_UNIFIED_MEMORY","GGML_CUDA_NO_PINNED","GGML_KVARN_RDNA2_WINDOW","GGML_KVARN_RDNA2_WINDOW_DECODE","HIP_VISIBLE_DEVICES","HSA_OVERRIDE_GFX_VERSION","LLAMA_ARG_CONTEXT_SHIFT","LLAMA_QWEN2_K_CENTER_PREFIX","ROCBLAS_USE_HIPBLASLT"};
    if(!root.at("entries").empty()){
     const auto &ref_identity=root.at("entries").at(0).at("identity");
     runtime_files=ref_identity.at("runtime_files");
     for(const auto &kv:ref_identity.at("env").items()){const auto &key=kv.key();if(allowed_env.count(key)==0)throw std::runtime_error("unsupported identity environment key");const char *v=std::getenv(key.c_str());env_json[key]=v?v:"";}
    }else{
     for(const auto & n:loaded_runtime_modules()){auto f=facts(resolve_module(n));f["name"]=n;f["sha256"]=sha_file(fs::u8path(f.at("path").get<std::string>()));runtime_files.push_back(std::move(f));}
     for(const auto &key:allowed_env){const char *v=std::getenv(key.c_str());env_json[key]=v?v:"";}
    }
    model_id="unlisted-"+digest(canonical_model).substr(0,16)+".gguf";
    identity={{"model_id",model_id},{"model",model_facts},{"mmproj",mm_facts},{"runtime_files",runtime_files},{"config",config},{"env",env_json},{"prefix_mode",prefix_mode}};
    bind_auxiliary(identity,auxiliary,false);
    fingerprint=digest(identity.dump());
    max_model=root_model_limit;
   }else{
    identity=entry->at("identity");if(identity.at("model_id")!=model_id)throw std::runtime_error("model id mismatch");fingerprint=entry->at("fingerprint").get<std::string>();if(!hex64(fingerprint) || digest(identity.dump())!=fingerprint || identity.at("prefix_mode")!=prefix_mode)throw std::runtime_error("identity fingerprint mismatch");
    // Legacy max_total_bytes is deliberately ignored: models never share a
    // logical allowance. Keep every generation, including orphans, model-local.
    max_model=entry->contains("max_model_bytes")
      ? disk_admitted_limit(storage_integer(*entry,"max_model_bytes"),UINT64_MAX)
      : root_model_limit;
    bind_auxiliary(identity,auxiliary,true);
    verify_file(identity.at("model"),model,true);
    auto & expected_projector=identity.at("mmproj");
    if(projector){
     // Old policies were verified against the header alone. Upgrade their
     // projector fingerprint in memory before looking up any state.
     const bool has_digest=expected_projector.contains("sha256");
     verify_file(expected_projector,mmproj,!has_digest || expected_projector.contains("header_sha256"));
     if(has_digest && expected_projector.at("sha256")!=projector->identity.at("sha256"))
      throw std::runtime_error("projector content hash mismatch");
     expected_projector=projector->identity;
     fingerprint=digest(identity.dump());
    }else if(!expected_projector.is_null())throw std::runtime_error("projector mismatch");
    for(const auto&v:identity.at("config").items())if(!config.contains(v.key()) || config.at(v.key())!=v.value())throw std::runtime_error("config mismatch: "+v.key()+" expected="+v.value().dump()+" actual="+(config.contains(v.key())?config.at(v.key()).dump():"missing"));if(identity.at("config").size()!=config.size())throw std::runtime_error("config key count mismatch");(void)templates; // Soft content signatures are validated by exact token prefix, not policy invalidation.
   }
   // 1159 - environment lock, computed after the host policy's own identity
   // checks passed. It joins the in-memory identity so every snapshot this
   // runtime writes is keyed by it and validated against it at restore.
   refresh_environment_lock(templates);
   identity["environment_lock"]=environment_lock_key;
   identity["environment_manifest"]=environment_manifest_json(environment_manifest);
   fingerprint=digest(identity.dump());
   if(max_model==0)throw std::runtime_error("per-model cache limit");
   std::set<std::string> modules;
   for(auto &f:identity.at("runtime_files")){const auto name=f.at("name").get<std::string>();if(!modules.insert(name).second)throw std::runtime_error("duplicate runtime module");std::string resolved;try{resolved=resolve_module(name);}catch(const std::exception &e){throw std::runtime_error("policy runtime module '"+name+"' is not part of this build: "+e.what());}verify_file(f,resolved,false);if(sha_file(fs::u8path(f.at("path").get<std::string>()))!=f.at("sha256"))throw std::runtime_error("runtime module hash mismatch");}
   for(const auto & n:loaded_runtime_modules())if(!modules.count(n))throw std::runtime_error("missing runtime identity");
   for(const auto &kv:identity.at("env").items()){const auto &key=kv.key();if(std::set<std::string>{"GGML_CUDA_ENABLE_UNIFIED_MEMORY","GGML_CUDA_NO_PINNED","GGML_KVARN_RDNA2_WINDOW","GGML_KVARN_RDNA2_WINDOW_DECODE","HIP_VISIBLE_DEVICES","HSA_OVERRIDE_GFX_VERSION","LLAMA_ARG_CONTEXT_SHIFT","LLAMA_QWEN2_K_CENTER_PREFIX","ROCBLAS_USE_HIPBLASLT"}.count(key)==0)throw std::runtime_error("unsupported identity environment key");const char *v=std::getenv(key.c_str());if(kv.value()!=(v?v:""))throw std::runtime_error("runtime environment mismatch");}
   dir=cache_io_path(dir/"models"/digest(model_id));fs::create_directories(dir);
   if(entry && entry->contains("cache_dir") && canonical(cache_io_path(fs::u8path(entry->at("cache_dir").get<std::string>())).u8string())!=canonical(dir.u8string()))throw std::runtime_error("per-model cache namespace mismatch");
   select_kind("setup");enabled=true;reason="enabled";return true;
  }catch(const std::exception &e){reason=e.what();return false;}
 }
 void select_kind(const std::string &k) {
  if(!allowed_kind(k))throw std::runtime_error("invalid cache kind");kind=k;model_slot=digest(model_id+":"+kind+(steering_generation.empty()?"":":"+steering_generation));manifest=dir/("auto-v3-"+model_slot+".json");state.clear();storage_reader.reset();legacy_reader_pin.reset();framed_state=false;
  try{
   const auto old=read_json(manifest);const auto n=old.at("state_file").get<std::string>();
   if(old.at("model_id")!=model_id || old.at("kind")!=kind)return;
   if(old.at("schema")==3){const auto h=old.at("state_sha256").get<std::string>();if(hex64(h) && n=="auto-v3-"+model_slot+"-"+h+".bin")state=dir/n;}
   else if(old.at("schema")==4){const auto value=storage_descriptor(old.at("storage"));if(storage_generation_name(n,model_slot,storage_hex(value.root)))state=dir/n;}
  }catch(...){}
 }
 // Activation steering generation. Empty means "no steering": the snapshot identity
 // is then byte-identical to the unsteered runtime, so an existing cache stays valid.
 std::string steering_generation;
 bool has_chain_scope() const {
  return !chain_profile.empty() && !chain_chat.empty() && !chain_branch.empty();
 }
 llama_storage_chain::identity chain_identity() const {
  // The steering generation is part of the chain identity: a snapshot that was
  // written under one steering configuration must never be restored for another.
  // With no steering the identity is byte-identical to the unsteered runtime.
  return {digest(chain_profile),model_id,steering_generation.empty()?fingerprint:(fingerprint+":"+steering_generation),kind=="setup"?std::string():digest(chain_chat)};
 }
 // The cross-chat restore hint (set only from a verified radix prefix match)
 // reuses another chat's chain for the prior-branch read. The snapshot metadata
 // and exact token prefix are still fully validated before any state is used.
 llama_storage_chain::identity chain_identity_for_restore() const {
  auto identity=chain_identity();
  if(kind!="setup" && !chain_restore_chat.empty())identity.conversation_id=digest(chain_restore_chat);
  return identity;
 }
 std::string chain_branch_key() const {
  return kind=="setup"?std::string("shared"):digest(chain_branch+":"+kind);
 }
 std::string chain_branch_key(const std::string &branch) const {
  return kind=="setup"?std::string("shared"):digest(branch+":"+kind);
 }
 fs::path chain_root() const { return dir/"prefix-chain-v1"; }
 bool has_snapshot_generation() const {
  std::error_code ec;
  const auto status=fs::symlink_status(manifest,ec);
  bool found=false;
  if(ec!=std::errc::no_such_file_or_directory && status.type()!=fs::file_type::not_found) {
   if(ec || fs::is_symlink(status) || !fs::is_regular_file(status))
    throw std::runtime_error("snapshot manifest path is not an owned regular file");
   found=true;
  }
  if(!has_chain_scope())return found;
  if(chain_restore_parent.size()>512 || chain_restore_prior.size()>512 || chain_restore_chat.size()>512)
   throw std::runtime_error("prefix-chain restore branch exceeds bound");
  const auto root=chain_root().u8string();
  if(llama_storage_chain::head_exists(root,chain_identity(),chain_branch_key()))found=true;
  if(kind!="setup") {
   if(!chain_restore_parent.empty() && chain_restore_parent!=chain_branch && chain_restore_parent.size()<=512 &&
      llama_storage_chain::head_exists(root,chain_identity(),chain_branch_key(chain_restore_parent)))found=true;
   if(!chain_restore_prior.empty() && chain_restore_prior!=chain_branch && chain_restore_prior!=chain_restore_parent &&
      llama_storage_chain::head_exists(root,chain_identity_for_restore(),chain_branch_key(chain_restore_prior)))found=true;
   auto shared=chain_identity();shared.conversation_id.clear();
   if(llama_storage_chain::head_exists(root,shared,"shared"))found=true;
  }
  return found;
 }
 llama_storage_chain::options chain_options() const {
  llama_storage_chain::options result;
  result.stream.cache_root=storage_profile_root.u8string();
  result.stream.reserve_disk_bytes=reserve_disk_bytes;
  result.stream.maximum_logical_bytes=max_file;
  result.stream.integrity_chunk_bytes=2ull*1024*1024;
  result.stream.abort=transient_abort;result.stream.abort_data=transient_abort_data;
  result.maximum_logical_bytes=max_file;
  uint64_t legacy=0;
  for(const auto &entry:fs::directory_iterator(dir)) {
   const auto name=entry.path().filename().u8string();
   if((name.rfind("auto-v3-",0)==0 || name.rfind("auto-v4-",0)==0) && entry.path().extension()==".bin") {
    const auto bytes=entry.file_size();
    if(!bounded_add_fits(legacy,bytes,max_model))throw std::runtime_error("legacy generations exhaust per-model chain allowance");
    legacy+=bytes;
   }
  }
  result.maximum_storage_bytes=max_model-legacy; // legacy <= max_model was checked above.
  result.compress_blocks=compress_chain_prefix;
  return result;
 }
 // 1262 - export/import a portable KV cartridge of the shared setup generation.
 // The manifest binds the model identity and the prefix identity; the ordinary
 // setup-prefix restore path consumes an imported cartridge by prefix_sha256.
 bool export_setup_cartridge(const std::string &directory, std::string &reason) const {
  auto shared=chain_identity();shared.conversation_id.clear();
  return export_cartridge(chain_root().u8string(),shared,"shared",fs::u8path(directory),reason);
 }
 bool import_setup_cartridge(const std::string &directory, std::string &reason) {
  auto shared=chain_identity();shared.conversation_id.clear();
  std::string prefix;
  if(!import_cartridge(chain_root().u8string(),shared,"shared",fs::u8path(directory),prefix,reason))return false;
  chain_setup_prefix=prefix;
  return true;
 }
 void validate_inputs() const {
  if(auxiliary)auxiliary->validate();
  if(projector)projector->validate();
 }
 bool cached_chain_metadata(json &meta,bool verify_payload,
        const llama_storage::stream_options *trace_options) {
  if(!has_chain_scope())return false;
  if(chain_restore_parent.size()>512 || chain_restore_prior.size()>512 || chain_restore_chat.size()>512)
   throw std::runtime_error("prefix-chain restore branch exceeds bound");
  auto options=chain_options();
  if(trace_options){options.stream.trace_sink=trace_options->trace_sink;options.stream.trace_data=trace_options->trace_data;}
  auto source=llama_storage_chain::reader::try_open_head(chain_root().u8string(),chain_identity(),chain_branch_key(),options);
  // A response branch starts with the immutable parent's durable prefix. Read
  // its head only when this child has no head; a corrupt child head is fatal
  // and must never be hidden by an older parent generation.
  if(!source && kind!="setup" && !chain_restore_parent.empty() && chain_restore_parent!=chain_branch) {
   source=llama_storage_chain::reader::try_open_head(chain_root().u8string(),chain_identity(),
       chain_branch_key(chain_restore_parent),options);
  }
  // Regeneration can fork from an input-only parent with no snapshot.
  // The prior response is still subject to token and model verification.
  if(!source && kind!="setup" && !chain_restore_prior.empty() &&
      chain_restore_prior!=chain_branch && chain_restore_prior!=chain_restore_parent) {
   source=llama_storage_chain::reader::try_open_head(chain_root().u8string(),chain_identity_for_restore(),
       chain_branch_key(chain_restore_prior),options);
  }
  if(!source)return false;
  validate_inputs();
  auto candidate=json::parse(source->info().user_metadata);
  const auto count=storage_integer(candidate,"tokens");
  if(candidate.at("schema")!=5 || candidate.at("model_id")!=model_id || candidate.at("kind")!=kind ||
     candidate.at("fingerprint")!=fingerprint || candidate.at("prefix_mode")!=prefix_mode ||
     environment_lock_mismatch(candidate) ||
     !count || count>max_prefix_count || candidate.at("prefix_sha256")!=source->info().prefix_hash)
   throw std::runtime_error("prefix-chain native metadata mismatch (environment lock stored=" +
           (candidate.contains("environment_lock")?candidate.at("environment_lock").get<std::string>():std::string("absent")) +
           " current=" + environment_lock_key + ")");
  const auto value=source->descriptor();
  if(value.logical_bytes>max_file)throw std::runtime_error("prefix-chain native length exceeds policy");
  if(const auto refusal=admission_detail(value.logical_bytes,available_ram(),process_ram());!refusal.empty())
   throw std::runtime_error(refusal);
  if(verify_payload)source->verify_all();
  candidate["storage"]=storage_json(value);
  candidate["state_bytes"]=value.physical_bytes;
  candidate["state_file"]="chain-"+source->info().node_id+".logical";
  state=chain_root()/candidate.at("state_file").get<std::string>();
  storage_state=value;storage_reader=std::move(source);framed_state=true;meta=std::move(candidate);
  return true;
 }
 bool cached_metadata(json &meta,std::string &reason,const std::string &tools="",bool verify_payload=true,
        const llama_storage::stream_options *trace_options=nullptr) {
  (void)tools; // Soft signature: unchanged causal prefixes remain reusable after tool edits.
  storage_reader.reset();legacy_reader_pin.reset();framed_state=false;
  try{
   if(cached_chain_metadata(meta,verify_payload,trace_options))return true;
   validate_inputs();
   meta=read_json(manifest);
   const auto schema=storage_integer(meta,"schema"),count=storage_integer(meta,"tokens");
   if((schema!=3 && schema!=4) || meta.at("model_id")!=model_id || meta.at("prefix_mode")!=prefix_mode ||
      meta.at("kind")!=kind || meta.at("fingerprint")!=fingerprint ||
      environment_lock_mismatch(meta) ||
      !count || count>max_prefix_count)
    throw std::runtime_error("snapshot header mismatch");
   const auto name=meta.at("state_file").get<std::string>();std::string legacy_hash;
   if(schema==3){legacy_hash=meta.at("state_sha256").get<std::string>();if(!hex64(legacy_hash) || name!="auto-v3-"+model_slot+"-"+legacy_hash+".bin")throw std::runtime_error("legacy snapshot generation name mismatch");}
   else{storage_state=storage_descriptor(meta.at("storage"));if(!storage_generation_name(name,model_slot,storage_hex(storage_state.root)) || meta.contains("state_sha256"))throw std::runtime_error("Merkle snapshot generation name/algorithm mismatch");}
   const auto owned=dir/name;
#if defined(_WIN32)
   // Pin the exact path generation AND its ancestors before hashing. This
   // closes legacy hash-close/reopen replacement races through final restore.
   if(schema==3)legacy_reader_pin=std::make_shared<legacy_cache_pin>(owned);
#endif
   const auto bytes=fs::file_size(owned);
   if(storage_integer(meta,"state_bytes")!=bytes || bytes>max_file || (schema==4 && storage_state.physical_bytes!=bytes))throw std::runtime_error("snapshot generation length mismatch");
   const auto refusal=admission_detail(bytes,available_ram(),process_ram());if(!refusal.empty())throw std::runtime_error(refusal);
   if(schema==3){if(sha_file(owned)!=legacy_hash)throw std::runtime_error("legacy snapshot hash mismatch");}
   else{
    llama_storage::stream_options options;options.cache_root=storage_profile_root.u8string();
    options.reserve_disk_bytes=reserve_disk_bytes;
    if(trace_options){options.trace_sink=trace_options->trace_sink;options.trace_data=trace_options->trace_data;}
    auto reader=llama_storage::stream_reader::open(owned.u8string(),storage_state,options);
    if(verify_payload)reader->verify_all();storage_reader=std::move(reader);framed_state=true;
   }
   state=owned;return true;
  }catch(const std::exception&e){storage_reader.reset();legacy_reader_pin.reset();framed_state=false;reason=e.what();return false;}
 }
 bool budget_model(uint64_t newbytes) const {
  uint64_t total=0;for(const auto &f:fs::directory_iterator(dir)){const auto n=f.path().filename().u8string();if((n.rfind("auto-v3-",0)==0 || n.rfind("auto-v4-",0)==0) && f.path().extension()==".bin" && f.path()!=state){const auto size=f.file_size();if(!bounded_add_fits(total,size,max_model))return false;total+=size;}}return bounded_add_fits(total,newbytes,max_model);
 }
 json storage_status() const { return last_stream_metrics; }

 template<class Save> bool publish_chain_stream(uint64_t logical_bytes,const json &frames,const std::string &prefix,
        size_t tokens,const std::string &tools,Save save,std::string &reason,bool preserve_longer_head,
        const json &extra=json::object()) {
  last_export_ms=last_hash_ms=last_prior_validation_ms=last_commit_ms=0;
  last_stream_metrics=json::object();
  try {
   validate_inputs();
   if(!enabled || !has_chain_scope() || chain_restore_parent.size()>512 || !tokens || tokens>max_prefix_count || !hex64(prefix) || !hex64(tools))
    throw std::runtime_error("prefix-chain save metadata refused");
   if(!frames.is_object() || frames.size()!=5 || !frames.at("has_spec").is_boolean())
    throw std::runtime_error("prefix-chain native frame schema mismatch");
   const auto target=storage_integer(frames,"target_bytes"),checkpoint=storage_integer(frames,"checkpoint_bytes"),
    draft=storage_integer(frames,"draft_bytes"),spec=storage_integer(frames,"spec_bytes");
   const bool has_spec=frames.at("has_spec").get<bool>();uint64_t total=target;
   const auto add=[&](uint64_t count){if(!bounded_add_fits(total,count,max_file_limit))throw std::runtime_error("prefix-chain frame length overflow");total+=count;};
   if(target<12 || target>max_file_limit || (draft && draft<12) || spec>max_spec_state || (!has_spec && (draft || spec)))
    throw std::runtime_error("invalid prefix-chain native frame lengths");
   add(checkpoint);if(has_spec){add(24);add(draft);add(spec);}
   if(total!=logical_bytes || !logical_bytes || logical_bytes>max_file)
    throw std::runtime_error("prefix-chain logical length mismatch");
   if(const auto refusal=admission_detail(logical_bytes,available_ram(),process_ram());!refusal.empty())throw std::runtime_error(refusal);
   auto control=llama_storage::shared_workspace().try_acquire(2ull*1024*1024);
   if(!control)throw std::runtime_error("prefix-chain publisher metadata workspace is busy");
   auto options=chain_options();
   if(!disk_admit(llama_storage::stream_physical_size_bound(logical_bytes,options.stream),fs::space(dir).available,reserve_disk_bytes))
    throw std::runtime_error("SSD free-space reserve refused before prefix-chain staging");
   auto previous=llama_storage_chain::reader::try_open_head(chain_root().u8string(),chain_identity(),chain_branch_key(),options);
   std::unique_ptr<llama_storage_chain::reader> restore_parent;
   std::string head_id,parent_id,parent_prefix;
   if(previous) {
    head_id=previous->info().node_id;
    const auto old=json::parse(previous->info().user_metadata);
    if(old.at("fingerprint")!=fingerprint || old.at("kind")!=kind)throw std::runtime_error("prefix-chain previous native identity mismatch");
    if(previous->info().prefix_hash==prefix && storage_integer(old,"tokens")==tokens && old.at("frames")==frames && old.at("tool_schema_sha256")==tools) {
     previous->verify_all();last_capture=prefix;last_tool_hash=tools;
     last_stream_metrics={{"operation","retained_verified_chain"}};reason="retained identical authenticated prefix-chain generation";return true;
    }
    if(preserve_longer_head && storage_integer(old,"tokens")>=tokens) {
     previous->verify_all();
     reason="retained existing valid same-branch head with token count >= requested";return false;
    }
    if((kind=="setup" || kind.rfind("rolling_",0)==0) && storage_integer(old,"tokens")>tokens && old.at("tool_schema_sha256")!=tools) {
     previous->verify_all();reason="retained larger complete prefix-chain setup for auxiliary request";return false;
    }
    if(kind!="setup"){parent_id=head_id;parent_prefix=previous->info().prefix_hash;}
   }
   // If this is a new child branch, retain its same-conversation parent as
   // immutable ancestry and publish only the child's head. A child head wins
   // above; an unreadable/corrupt parent is an error, not a cache miss.
   if(!previous && kind!="setup" && !chain_restore_parent.empty() &&
      chain_restore_parent!=chain_branch) {
    restore_parent=llama_storage_chain::reader::try_open_head(chain_root().u8string(),chain_identity(),
        chain_branch_key(chain_restore_parent),options);
    if(restore_parent) {
     const auto inherited=json::parse(restore_parent->info().user_metadata);
     const auto inherited_tokens=storage_integer(inherited,"tokens");
     if(inherited.at("schema")!=5 || inherited.at("model_id")!=model_id || inherited.at("kind")!=kind ||
        inherited.at("fingerprint")!=fingerprint || inherited.at("prefix_mode")!=prefix_mode ||
        !inherited_tokens || inherited_tokens>max_prefix_count ||
        inherited.at("prefix_sha256")!=restore_parent->info().prefix_hash)
      throw std::runtime_error("prefix-chain parent native metadata mismatch");
     // A compacted child prompt may be shorter than its immutable parent
     // snapshot. The parent is chain ancestry and a block-reuse source, not a
     // promise that its entire token sequence prefixes the child. Restore
     // still checks the child's exact token prefix and safe checkpoint before
     // using any recurrent state.
     parent_id=restore_parent->info().node_id;parent_prefix=restore_parent->info().prefix_hash;
    }
   }
   if(!previous && parent_id.empty() && kind!="setup" && hex64(chain_setup_prefix)) {
    auto shared=chain_identity();shared.conversation_id.clear();
    auto setup=llama_storage_chain::reader::try_open_head(chain_root().u8string(),shared,"shared",options);
    if(setup && setup->info().prefix_hash==chain_setup_prefix) {
     const auto setup_native=json::parse(setup->info().user_metadata);
     if(setup_native.at("kind")=="setup" && setup_native.at("fingerprint")==fingerprint &&
        storage_integer(setup_native,"tokens")<=tokens) {
      parent_id=setup->info().node_id;parent_prefix=chain_setup_prefix;
     }
    }
   }
   json native={{"schema",5},{"prefix_mode",prefix_mode},{"kind",kind},{"model_id",model_id},
    {"fingerprint",fingerprint},{"environment_lock",environment_lock_key},
    {"environment_manifest",environment_manifest_json(environment_manifest)},
    {"tokens",tokens},{"tool_schema_sha256",tools},{"prefix_sha256",prefix},{"frames",frames}};
   if(extra.is_object() && extra.size()<=8)for(const auto &item:extra.items())native[item.key()]=item.value();
   storage_reader.reset();legacy_reader_pin.reset();
   auto writer=llama_storage_chain::writer::create(chain_root().u8string(),chain_identity(),chain_branch_key(),
     parent_id,head_id,parent_prefix,prefix,logical_bytes,options,kind=="setup",native.dump());
   auto started=std::chrono::steady_clock::now();
   const auto wrote=save(*writer);
   last_export_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
   if(wrote!=logical_bytes)throw std::runtime_error("prefix-chain producer byte count mismatch");
   if(!post_save_admit(available_ram(),process_ram()) || !has_disk_floor(fs::space(dir).available,reserve_disk_bytes))
    throw std::runtime_error("post-save prefix-chain resource reserve refused; previous head preserved");
   started=std::chrono::steady_clock::now();const auto node=writer->finish_and_publish();
   last_commit_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
   last_capture=prefix;last_tool_hash=tools;
   // The authenticated node includes native frames. Its atomic head is the
   // sole authority; no second pointer/manifest transaction can become stale.
   last_stream_metrics=storage_metrics_json(node.pack_metrics);
   last_stream_metrics["operation"]="prefix_chain_publish";
   last_stream_metrics["metrics_scope"]="new_pack_io_only";
   last_stream_metrics["snapshot_logical_bytes"]=logical_bytes;
   last_stream_metrics["new_pack_physical_bytes"]=node.new_pack_bytes;
   last_stream_metrics["reachable_pack_bytes"]=node.reachable_pack_bytes;
   last_stream_metrics["node_id"]=node.node_id;
   last_stream_metrics["parent_node_id"]=node.parent_node_id;
   reason="saved prefix-chain generation";return true;
  }catch(const std::exception &error){reason=error.what();return false;}
 }

 template<class Save> bool publish_stream(uint64_t logical_bytes,const json &frames,const std::string &prefix,
        size_t tokens,const std::string &tools,Save save,std::string &reason,bool preserve_longer_head=false,
        const json &extra=json::object()) {
  if(preserve_longer_head && !has_chain_scope()) {
   reason="preserve_longer_head requires a same-branch prefix-chain scope";return false;
  }
  if(has_chain_scope())return publish_chain_stream(logical_bytes,frames,prefix,tokens,tools,save,reason,preserve_longer_head,extra);
  last_export_ms=last_hash_ms=last_prior_validation_ms=last_commit_ms=0;
  last_stream_metrics=json::object();
#if !defined(_WIN32)
  (void)logical_bytes;(void)frames;(void)prefix;(void)tokens;(void)tools;(void)save;
  reason="native streaming cache publication is Windows-only";return false;
#else
  struct timer {
   double &elapsed;std::chrono::steady_clock::time_point begin=std::chrono::steady_clock::now();
   ~timer(){elapsed+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();}
  };
  bool payload_published=false;
  try {
   validate_inputs();
   if(!enabled || !tokens || tokens>max_prefix_count || !hex64(prefix) || !hex64(tools) || !hex64(model_slot))
    throw std::runtime_error("stream save metadata refused");
   if(!frames.is_object() || frames.size()!=5 || !frames.at("has_spec").is_boolean())
    throw std::runtime_error("stream frame layout schema mismatch");
   const auto target=storage_integer(frames,"target_bytes"),checkpoint=storage_integer(frames,"checkpoint_bytes"),
    draft=storage_integer(frames,"draft_bytes"),spec=storage_integer(frames,"spec_bytes");
   const bool has_spec=frames.at("has_spec").get<bool>();
   uint64_t total=target;
   const auto add=[&](uint64_t count){if(!bounded_add_fits(total,count,max_file_limit))throw std::runtime_error("stream frame length overflow");total+=count;};
   if(target<12 || target>max_file_limit || (draft && draft<12) || spec>max_spec_state || (!has_spec && (draft || spec)))
    throw std::runtime_error("invalid stream frame lengths");
   add(checkpoint);if(has_spec){add(24);add(draft);add(spec);}
   if(total!=logical_bytes || logical_bytes>max_file)throw std::runtime_error("stream logical frame length mismatch");
   if(const auto refusal=admission_detail(logical_bytes,available_ram(),process_ram());!refusal.empty())throw std::runtime_error(refusal);
   // Pins/control JSON and rename descriptors count against the same 192 MiB
   // workspace pool as transfer/hash/restore metadata allocations.
   auto control=llama_storage::shared_workspace().try_acquire(2ull*1024*1024);
   if(!control)throw std::runtime_error("stream publisher metadata workspace is busy");
   cache_directory_pin parent(dir);
   cache_handle owned(CreateFileW((parent.name+L"auto-v3.lock").c_str(),GENERIC_READ|GENERIC_WRITE|DELETE,
    0,nullptr,CREATE_NEW,FILE_ATTRIBUTE_TEMPORARY|FILE_FLAG_DELETE_ON_CLOSE|FILE_FLAG_OPEN_REPARSE_POINT,nullptr));
   if(owned.value==INVALID_HANDLE_VALUE)throw std::runtime_error("cache I/O busy or unowned lock exists");
   parent.validate(owned.value);

   json prior;std::string previous_name,quarantine_reason;uint64_t previous_bytes=0;
   std::unique_ptr<cache_handle> corrupt_manifest;
   const DWORD attrs=GetFileAttributesW(manifest.c_str());
   if(attrs!=INVALID_FILE_ATTRIBUTES) {
    cache_require(!(attrs&(FILE_ATTRIBUTE_DIRECTORY|FILE_ATTRIBUTE_REPARSE_POINT)),"cache manifest is a foreign link or directory");
    // A corrupt regular pointer can self-heal without destroying its bytes.
    // Hold it now; quarantine only AFTER the replacement payload is complete.
    try {
    prior=read_json(manifest);
    cache_require(prior.at("model_id")==model_id && prior.at("kind")==kind,"cache manifest belongs to another native key");
    const auto schema=storage_integer(prior,"schema");previous_name=prior.at("state_file").get<std::string>();
    previous_bytes=storage_integer(prior,"state_bytes");
    if(schema==3) {
     const auto hash=prior.at("state_sha256").get<std::string>();
     cache_require(hex64(hash) && previous_name=="auto-v3-"+model_slot+"-"+hash+".bin","unrecognized previous legacy generation");
    }else if(schema==4) {
     const auto descriptor=storage_descriptor(prior.at("storage"));
     cache_require(storage_generation_name(previous_name,model_slot,storage_hex(descriptor.root)) && previous_bytes==descriptor.physical_bytes,
      "unrecognized previous Merkle generation");
    }else throw std::runtime_error("unrecognized previous cache manifest schema");
    cache_require(previous_bytes>0 && previous_bytes<=max_file_limit,"previous cache length exceeds bounds");
    if((kind=="setup" || kind.rfind("rolling_",0)==0) && prior.at("fingerprint")==fingerprint &&
       prior.at("prefix_mode")==prefix_mode && storage_integer(prior,"tokens")>tokens && prior.at("tool_schema_sha256")!=tools) {
     json committed;std::string ignored;bool valid=false;
     {timer clock{last_prior_validation_ms};valid=cached_metadata(committed,ignored);}
     if(valid){reason="retained larger complete setup; smaller different-tool-schema request was not published";return false;}
    }
    }catch(const std::exception &error) {
     quarantine_reason=error.what();previous_name.clear();previous_bytes=0;
     corrupt_manifest=std::make_unique<cache_handle>(CreateFileW(manifest.c_str(),FILE_READ_ATTRIBUTES|DELETE,
      FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_FLAG_OPEN_REPARSE_POINT,nullptr));
     cache_require(corrupt_manifest->value!=INVALID_HANDLE_VALUE,"corrupt cache pointer cannot be held for quarantine");
     parent.validate(corrupt_manifest->value);
    }
   }else cache_require(GetLastError()==ERROR_FILE_NOT_FOUND,"cache manifest attributes unavailable");

   // Hold a deletable regular prior generation before treating it as replaced
   // for quota purposes. An active reader/foreign replacement denies deletion;
   // in that case it stays included in the model's physical file allowance.
   storage_reader.reset();legacy_reader_pin.reset();
   std::unique_ptr<cache_handle> previous;
   if(!previous_name.empty()) {
    auto candidate=std::make_unique<cache_handle>(CreateFileW((parent.name+fs::u8path(previous_name).wstring()).c_str(),
     FILE_READ_ATTRIBUTES|DELETE,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_FLAG_OPEN_REPARSE_POINT,nullptr));
    if(candidate->value!=INVALID_HANDLE_VALUE) {
     try {parent.validate(candidate->value);LARGE_INTEGER size={};
      if(GetFileSizeEx(candidate->value,&size) && uint64_t(size.QuadPart)==previous_bytes)previous=std::move(candidate);
     }catch(const std::exception &){} // Unknown objects are never disposed.
    }
   }
   llama_storage::stream_options options;options.cache_root=storage_profile_root.u8string();
   options.reserve_disk_bytes=reserve_disk_bytes;
   options.abort=transient_abort;options.abort_data=transient_abort_data;
   // Smaller authenticated leaves bound sparse token/checkpoint discovery
   // over-read; the 48 MiB transfer ring and stored per-file geometry remain.
   options.integrity_chunk_bytes=2ull*1024*1024;
   options.logical_bytes=logical_bytes;options.maximum_logical_bytes=max_file;
   const uint64_t physical_bound=llama_storage::stream_physical_size_bound(logical_bytes,options);
   if(physical_bound>max_file)throw std::runtime_error("framed snapshot exceeds per-file policy limit");
   uint64_t occupied=0;
   for(const auto &entry:fs::directory_iterator(dir)) {
    const auto name=entry.path().filename().u8string();
    if((name.rfind("auto-v3-",0)==0 || name.rfind("auto-v4-",0)==0) && entry.path().extension()==".bin") {
     if(previous && name==previous_name)continue;
     const uint64_t bytes=entry.file_size();
     if(!bounded_add_fits(occupied,bytes,max_model))throw std::runtime_error("per-model cache budget refused");occupied+=bytes;
    }
   }
   if(!bounded_add_fits(occupied,physical_bound,max_model))throw std::runtime_error("per-model cache budget refused");
   if(!disk_admit(physical_bound,fs::space(dir).available,reserve_disk_bytes))throw std::runtime_error("SSD free-space reserve refused: configured disk reserve would be crossed");
   const auto temporary=dir/("auto-v4-pending-"+publication_nonce()+".bin");
   auto writer=llama_storage::stream_writer::create(temporary.u8string(),options);
   uint64_t wrote=0;
   {timer clock{last_export_ms};wrote=save(*writer);}
   if(wrote!=logical_bytes)throw std::runtime_error("stream producer byte count mismatch");
   const auto result=writer->finish();
   if(result.logical_bytes!=logical_bytes || result.physical_bytes>physical_bound || result.physical_bytes>max_file)
    throw std::runtime_error("finished stream descriptor length mismatch");
   if(!post_save_admit(available_ram(),process_ram()) || !has_disk_floor(fs::space(dir).available,reserve_disk_bytes))
    throw std::runtime_error("post-save resource reserve refused: previous snapshot preserved");
   // Stage every allocating value before replacing the pointer. There is no
   // exception/JSON allocation after successful pointer publication.
   const std::string name="auto-v4-"+model_slot+"-"+storage_hex(result.root)+"-"+publication_nonce()+".bin";
   fs::path generation=dir/name;std::string next_capture=prefix,next_tools=tools;
   auto metrics=storage_metrics_json(result.metrics);
   if(corrupt_manifest)metrics["manifest_recovery"]={{"action","quarantined_regular_pointer"},{"reason",quarantine_reason}};
   const auto quarantine=parent.name+manifest.stem().wstring()+L".corrupt-"+fs::u8path(publication_nonce()).wstring()+L".json";
   json meta={{"schema",4},{"prefix_mode",prefix_mode},{"kind",kind},{"model_id",model_id},
    {"fingerprint",fingerprint},{"environment_lock",environment_lock_key},
    {"environment_manifest",environment_manifest_json(environment_manifest)},
    {"tokens",tokens},{"tool_schema_sha256",tools},{"prefix_sha256",prefix},
    {"state_file",name},{"state_bytes",result.physical_bytes},{"storage",storage_json(result)},{"frames",frames}};
   if(extra.is_object() && extra.size()<=8)for(const auto &item:extra.items())meta[item.key()]=item.value();
   {
    timer clock{last_commit_ms};writer->publish_as(generation.u8string());payload_published=true;
    if(corrupt_manifest)cache_rename(corrupt_manifest->value,quarantine,false);
    publish_cache_manifest(parent,manifest,meta);
   }
   state.swap(generation);last_capture.swap(next_capture);last_tool_hash.swap(next_tools);
   last_stream_metrics.swap(metrics);storage_state=result;framed_state=true;
   if(previous)cache_dispose(previous->value);
   reason="saved";return true;
  }catch(const std::exception &error) {
   reason=error.what();if(payload_published)reason+="; completed unreferenced generation preserved and counted";
   return false;
  }
#endif
 }
 template<class Save> bool publish(uint64_t estimated,const std::string &prefix,size_t tokens,const std::string &tools,Save save,std::string &reason) {
  last_export_ms=last_hash_ms=last_prior_validation_ms=last_commit_ms=0;
  struct phase_timer {
   double &elapsed;std::chrono::steady_clock::time_point started=std::chrono::steady_clock::now();
   ~phase_timer(){elapsed+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();}
  };
  try{validate_inputs();}catch(const std::exception&e){reason=e.what();disable();return false;}
  if(!enabled || tokens==0 || tokens>max_prefix_count || !hex64(prefix) || !hex64(tools)){reason="save metadata refused";return false;}
  if(estimated>max_file){reason="snapshot exceeds this policy's per-file limit";return false;}
  if(const auto refusal=admission_detail(estimated,available_ram(),process_ram());!refusal.empty()){reason=refusal;return false;}
  lock owned(dir/"auto-v3.lock");if(!owned){reason="cache I/O busy";return false;}
  // Auxiliary requests (for example title generation without tools) must not
  // evict a larger complete setup belonging to the user's full tool schema.
  // Inspect the committed manifest while holding the publication lock: a
  // policy object's in-memory state may still refer to an older generation.
  if(kind=="setup" || kind.rfind("rolling_",0)==0) {
   // Only a smaller, different-tool-schema request can trigger retention.
   // Ordinary growing/same-schema saves need not hash the old full payload.
   try {
    const auto header=read_json(manifest);
    if(header.at("schema")==3 && header.at("model_id")==model_id && header.at("kind")==kind &&
       header.at("fingerprint")==fingerprint && header.at("prefix_mode")==prefix_mode &&
       header.at("tokens").get<uint64_t>()>tokens && header.at("tool_schema_sha256")!=tools) {
     json committed;std::string ignored;
     bool valid=false;{phase_timer timer{last_prior_validation_ms};valid=cached_metadata(committed,ignored);}
     if(valid) {
      reason="retained larger complete setup; smaller different-tool-schema request was not published";
      return false;
     }
    }
   }catch(const std::exception &){} // Missing/corrupt generations cannot block a valid replacement.
  }
  const auto tmp=dir/"auto-v3.pending.bin";const auto meta_tmp=dir/"auto-v3.pending.json";
  const auto previous=state;fs::path generation;bool published=false,created=false;
  try{
   if(!budget_model(estimated))throw std::runtime_error("per-model cache budget refused");
   if(!disk_admit(estimated,fs::space(dir).available,reserve_disk_bytes))throw std::runtime_error("SSD free-space reserve refused: configured disk reserve would be crossed");
   std::error_code stale;fs::remove(tmp,stale);if(stale)throw std::runtime_error("pending cache cannot be replaced");fs::remove(meta_tmp,stale);if(stale)throw std::runtime_error("pending metadata cannot be replaced");
   uint64_t wrote=0;{phase_timer timer{last_export_ms};wrote=save(tmp);}if(wrote==0 || !fs::exists(tmp))throw std::runtime_error("native save failed");const uint64_t bytes=fs::file_size(tmp);
   if(!saved_size_matches(wrote,bytes,estimated))throw std::runtime_error("saved size mismatch: wrote="+std::to_string(wrote)+" bytes="+std::to_string(bytes)+" estimate="+std::to_string(estimated));
   {phase_timer timer{last_commit_ms};flush_file(tmp);}
   // The payload is already written/accounted. Keep the operation reserve,
   // rather than charging that same payload again against available memory.
   const auto free_after_save=available_ram();if(!post_save_admit(free_after_save,process_ram()))throw std::runtime_error("post-save RAM reserve refused: available="+std::to_string(free_after_save)+" required="+std::to_string(ram_reserve));
   if(!has_disk_floor(fs::space(dir).available,reserve_disk_bytes))throw std::runtime_error("post-save SSD free-space reserve refused: previous snapshots preserved");
   std::string h;{phase_timer timer{last_hash_ms};h=sha_file(tmp);}const std::string name="auto-v3-"+model_slot+"-"+h+".bin";generation=dir/name;
   const json meta={{"schema",3},{"prefix_mode",prefix_mode},{"kind",kind},{"model_id",model_id},{"fingerprint",fingerprint},{"environment_lock",environment_lock_key},{"tokens",tokens},{"tool_schema_sha256",tools},{"prefix_sha256",prefix},{"state_file",name},{"state_bytes",bytes},{"state_sha256",h}};
   bool same_generation=false;if(fs::exists(generation)){phase_timer timer{last_hash_ms};same_generation=sha_file(generation)==h;}
   {
   phase_timer timer{last_commit_ms};
   {std::ofstream f(meta_tmp,std::ios::binary|std::ios::trunc);f<<meta.dump();f.flush();if(!f)throw std::runtime_error("metadata write failed");}flush_file(meta_tmp);
   if(same_generation){fs::remove(tmp);}else{replace(tmp,generation);created=true;}
   replace(meta_tmp,manifest);published=true;state=generation;last_capture=prefix;last_tool_hash=tools;
   // Only an exact same-model generation from its prior manifest is eligible for cleanup.
   if(!previous.empty() && previous!=generation && previous.parent_path()==dir){const auto n=previous.filename().u8string();const auto prefix_name="auto-v3-"+model_slot+"-";if(n.rfind(prefix_name,0)==0 && n.size()==prefix_name.size()+64+4 && n.substr(n.size()-4)==".bin" && hex64(n.substr(prefix_name.size(),64))){std::error_code ec;fs::remove(previous,ec);}}
   }
   reason="saved";return true;
  }catch(const std::exception&e){std::error_code ec;fs::remove(tmp,ec);fs::remove(meta_tmp,ec);if(!published && created && !generation.empty() && generation!=previous)fs::remove(generation,ec);reason=e.what();return false;}
 }

};
} // namespace server_auto_ssd
