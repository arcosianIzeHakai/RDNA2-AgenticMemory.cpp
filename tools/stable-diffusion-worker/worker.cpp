#define NOMINMAX
#include "stable-diffusion.h"
#include "rdna2_conditioning_store.h"
#include "rdna2_media_writer.h"
#include "rdna2_audiobook.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "model_io/gguf_reader_ext.h"
#include "dgl/interp/motion_interp.hpp"
#include <hip/hip_runtime_api.h>
#include "json.hpp"
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#include <windows.h>
#include <wincrypt.h>
#include <psapi.h>
#include <fcntl.h>
#include <io.h>
#include <filesystem>
#include <fstream>
#include <thread>
#include <future>
#include <map>
#include <mutex>
#include <atomic>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <random>
#include <limits>
#include <memory>
#include <vector>
namespace fs=std::filesystem;
using json=nlohmann::json;
static std::mutex state_mu, out_mu;
static sd_ctx_t* ctx=nullptr;
static json profile=nullptr;
static json model_identity=nullptr;
static std::string job,stage="idle";
static std::atomic<bool> busy{false}, cancelled{false};
static std::thread task;
static thread_local bool defer_result=false;
static thread_local json pending_result;
static json hip_memory_sample() {
 size_t free_bytes=0,total_bytes=0;
 const auto rc=hipMemGetInfo(&free_bytes,&total_bytes);
 if(rc!=hipSuccess)return {{"ok",false},{"rc",int(rc)}};
 return {{"ok",true},{"free_bytes",uint64_t(free_bytes)},{"total_bytes",uint64_t(total_bytes)},
         {"used_bytes",uint64_t(total_bytes-free_bytes)}};
}
static void emit(const json& j) { std::lock_guard<std::mutex> l(out_mu); std::cout<<j.dump()<<std::endl; }
static void result(const std::string& id,bool ok,json artifacts=json::array(),json metrics=json::object(),json error=nullptr) {
 json frame={{"protocol",1},{"id",id},{"event","result"},{"ok",ok},{"artifacts",artifacts},{"metrics",metrics},{"error",error}};
 if(defer_result)pending_result=std::move(frame);else emit(frame);
}
static void fail(const std::string& id,const std::string& code,const std::string& message) { result(id,false,json::array(),json::object(),{{"code",code},{"message",message}}); }
static void progress(const std::string& id,const std::string& s,int64_t n=0,int64_t total=1) {
 {std::lock_guard<std::mutex> l(state_mu); stage=s;}
 emit({{"protocol",1},{"id",id},{"event","progress"},{"stage",s},{"current",n},{"total",total}});
}
static void log_cb(sd_log_level_t,const char* t,void*) { if(t) fputs(t,stderr); }
static std::atomic<uint64_t> generation_peak_vram_used{0};
static std::atomic<uint64_t> generation_peak_private_bytes{0};
static std::atomic<uint64_t> generation_peak_rss_bytes{0};
static std::atomic<uint64_t> generation_step_read_deltas{0};
static std::atomic<uint64_t> generation_last_read_bytes{0};
static std::mutex step_io_mu;
static json step_io_samples = json::array();
static bool generation_cold_load = true;
static json process_io_and_mem_sample() {
 IO_COUNTERS io{};
 PROCESS_MEMORY_COUNTERS_EX proc{}; proc.cb = sizeof(proc);
 MEMORYSTATUSEX mem{}; mem.dwLength = sizeof(mem);
 const bool io_ok = GetProcessIoCounters(GetCurrentProcess(), &io) != 0;
 const bool mem_ok = GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&proc, sizeof(proc)) != 0;
 const bool sys_ok = GlobalMemoryStatusEx(&mem) != 0;
 return {
  {"read_bytes", io_ok ? uint64_t(io.ReadTransferCount) : uint64_t(0)},
  {"read_ops", io_ok ? uint64_t(io.ReadOperationCount) : uint64_t(0)},
  {"write_bytes", io_ok ? uint64_t(io.WriteTransferCount) : uint64_t(0)},
  {"write_ops", io_ok ? uint64_t(io.WriteOperationCount) : uint64_t(0)},
  {"working_set_bytes", mem_ok ? uint64_t(proc.WorkingSetSize) : uint64_t(0)},
  {"peak_working_set_bytes", mem_ok ? uint64_t(proc.PeakWorkingSetSize) : uint64_t(0)},
  {"private_bytes", mem_ok ? uint64_t(proc.PrivateUsage) : uint64_t(0)},
  {"avail_phys_bytes", sys_ok ? uint64_t(mem.ullAvailPhys) : uint64_t(0)},
  {"avail_pagefile_bytes", sys_ok ? uint64_t(mem.ullAvailPageFile) : uint64_t(0)},
  {"io_ok", io_ok},
  {"mem_ok", mem_ok}
 };
}
// Separate persistent cache of VAE-encoded reference-image latents for
// frozen first-frame video conditioning (Wan2.2 TI2V). Counters are exposed
// separately from the text conditioning cache.
static std::mutex vae_mu;
static bool vae_persistent=false;
static fs::path vae_dir;
static std::atomic<uint64_t> vae_hits{0},vae_misses{0},vae_writes{0},vae_errors{0};
static void progress_cb(const sd_generation_progress_t* p,void* data) {
 if(!p||!data)return;
 std::string s=p->stage?p->stage:"sampling";
 if(s!="loading"&&s!="encoding"&&s!="sampling"&&s!="decoding"&&s!="writing")return;
 size_t free_bytes=0,total_bytes=0;
 if(hipMemGetInfo(&free_bytes,&total_bytes)==hipSuccess) {
  const uint64_t used=uint64_t(total_bytes-free_bytes);
  uint64_t seen=generation_peak_vram_used.load();
  while(used>seen&&!generation_peak_vram_used.compare_exchange_weak(seen,used)){}
 }
 PROCESS_MEMORY_COUNTERS_EX proc{}; proc.cb = sizeof(proc);
 if(GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&proc, sizeof(proc))) {
  uint64_t priv=uint64_t(proc.PrivateUsage), rss=uint64_t(proc.WorkingSetSize);
  uint64_t sp=generation_peak_private_bytes.load();
  while(priv>sp&&!generation_peak_private_bytes.compare_exchange_weak(sp,priv)){}
  uint64_t sr=generation_peak_rss_bytes.load();
  while(rss>sr&&!generation_peak_rss_bytes.compare_exchange_weak(sr,rss)){}
 }
 if(s=="sampling") {
  IO_COUNTERS io{};
  if(GetProcessIoCounters(GetCurrentProcess(), &io)) {
   const uint64_t rb=uint64_t(io.ReadTransferCount);
   const uint64_t prev=generation_last_read_bytes.exchange(rb);
   const uint64_t delta=rb>prev?rb-prev:0;
   if(prev>0 && delta>0) ++generation_step_read_deltas;
   std::lock_guard<std::mutex> l(step_io_mu);
   if(step_io_samples.size()<128)
    step_io_samples.push_back({{"step",p->completed},{"total",p->total},{"read_bytes",rb},{"read_ops",uint64_t(io.ReadOperationCount)},{"delta_read_bytes",delta},{"private_bytes",uint64_t(proc.PrivateUsage)},{"working_set_bytes",uint64_t(proc.WorkingSetSize)}});
  }
 }
 progress(*static_cast<std::string*>(data),s,p->completed,p->total);
}
static void check(sd_status_t s) { if(s!=SD_STATUS_OK) throw std::runtime_error(sd_get_last_error()?sd_get_last_error():"stable diffusion error"); }
static std::string sha(const fs::path& p) {
 auto cancel_error=[&]() {
  std::runtime_error e("cancelled");
  return e;
 };
 HCRYPTPROV prov=0; HCRYPTHASH h=0;
 if(!CryptAcquireContextW(&prov,nullptr,nullptr,PROV_RSA_AES,CRYPT_VERIFYCONTEXT)) throw std::runtime_error("crypto provider");
 if(!CryptCreateHash(prov,CALG_SHA_256,0,0,&h)){CryptReleaseContext(prov,0);throw std::runtime_error("SHA256");}
 HANDLE file=CreateFileW(p.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_FLAG_SEQUENTIAL_SCAN,nullptr);
 if(file==INVALID_HANDLE_VALUE) {CryptDestroyHash(h);CryptReleaseContext(prov,0);throw std::runtime_error("hash read");}
 std::vector<char> buf(8u<<20);
 for(;;){
  if(cancelled){CloseHandle(file);CryptDestroyHash(h);CryptReleaseContext(prov,0);throw cancel_error();}
  DWORD got=0;
  if(!ReadFile(file,buf.data(),DWORD(buf.size()),&got,nullptr)){
   DWORD e=GetLastError();
   if(e==ERROR_HANDLE_EOF)break;
   CloseHandle(file);CryptDestroyHash(h);CryptReleaseContext(prov,0);throw std::runtime_error("hash read failed (Win32 "+std::to_string(e)+")");
  }
  if(got==0)break;
  if(!CryptHashData(h,(BYTE*)buf.data(),got,0)){CloseHandle(file);CryptDestroyHash(h);CryptReleaseContext(prov,0);throw std::runtime_error("hash data failed");}
 }
 CloseHandle(file);
 BYTE out[32]; DWORD len=32; BOOL ok=CryptGetHashParam(h,HP_HASHVAL,out,&len,0);
 CryptDestroyHash(h);CryptReleaseContext(prov,0); if(!ok)throw std::runtime_error("hash failed");
 const char* hex="0123456789abcdef"; std::string s; for(auto c:out){s+=hex[c>>4];s+=hex[c&15];}return s;
}
static std::string hex_digest(const BYTE* out,DWORD len) {
 const char* hex="0123456789abcdef"; std::string s; s.reserve(size_t(len)*2);
 for(DWORD i=0;i<len;++i){s+=hex[out[i]>>4];s+=hex[out[i]&15];}
 return s;
}
static std::string sha_memory(const void* data,size_t size) {
 HCRYPTPROV prov=0; HCRYPTHASH h=0;
 if(!CryptAcquireContextW(&prov,nullptr,nullptr,PROV_RSA_AES,CRYPT_VERIFYCONTEXT)) throw std::runtime_error("crypto provider");
 if(!CryptCreateHash(prov,CALG_SHA_256,0,0,&h)){CryptReleaseContext(prov,0);throw std::runtime_error("SHA256");}
 const BYTE* p=static_cast<const BYTE*>(data);
 size_t remaining=size;
 while(remaining){ const DWORD chunk=DWORD(std::min<size_t>(remaining,1u<<30)); if(!CryptHashData(h,p,chunk,0)){CryptDestroyHash(h);CryptReleaseContext(prov,0);throw std::runtime_error("hash data failed");} p+=chunk; remaining-=chunk; }
 BYTE out[32]; DWORD len=32; BOOL ok=CryptGetHashParam(h,HP_HASHVAL,out,&len,0);
 CryptDestroyHash(h);CryptReleaseContext(prov,0); if(!ok)throw std::runtime_error("hash failed");
 return hex_digest(out,len);
}
static std::string sha_memory(const std::string& text){return sha_memory(text.data(),text.size());}
static void write_u32_le(std::vector<char>& b,uint32_t n){for(int i=0;i<4;++i)b.push_back(char((n>>(8*i))&0xff));}
static void write_u64_le(std::vector<char>& b,uint64_t n){for(int i=0;i<8;++i)b.push_back(char((n>>(8*i))&0xff));}
static bool read_u32_le(const std::vector<char>& b,size_t& off,uint32_t& n){
 if(off+4>b.size())return false; n=0; for(int i=0;i<4;++i)n|=uint32_t(uint8_t(b[off+i]))<<(8*i); off+=4; return true;
}
static bool read_u64_le(const std::vector<char>& b,size_t& off,uint64_t& n){
 if(off+8>b.size())return false; n=0; for(int i=0;i<8;++i)n|=uint64_t(uint8_t(b[off+i]))<<(8*i); off+=8; return true;
}
static void write_file_bytes_atomic(const fs::path& target,const std::vector<char>& bytes) {
 std::error_code ec; if(target.has_parent_path())fs::create_directories(target.parent_path(),ec);
 auto tmp=target; tmp+=L".tmp."+std::to_wstring(GetCurrentProcessId())+L"."+std::to_wstring(GetTickCount64());
 try {
  { std::ofstream o(tmp,std::ios::binary|std::ios::trunc); if(!o)throw std::runtime_error("cannot create cache temp file");
    o.write(bytes.data(),(std::streamsize)bytes.size()); o.flush(); if(!o)throw std::runtime_error("cache write failed"); }
  if(!MoveFileExW(tmp.c_str(),target.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH))throw std::runtime_error("cannot publish cache file");
 } catch(...) { std::error_code rm; fs::remove(tmp,rm); throw; }
}
static bool vae_cache_load(const std::string& key,std::vector<int64_t>& shape,std::vector<float>& values) {
 auto path=vae_dir/(key+".latent"); std::ifstream in(path,std::ios::binary|std::ios::ate);
 if(!in)return false;
 auto size=in.tellg(); if(size<(8+4+4+4+4+8+32)||size>INT32_MAX){++vae_errors;std::error_code ec;fs::remove(path,ec);return false;}
 in.seekg(0); std::vector<char> bytes((size_t)size); in.read(bytes.data(),size); if(!in){++vae_errors;std::error_code ec;fs::remove(path,ec);return false;}
 static const char magic[8]={'R','D','V','A','E','0','1','\0'};
 if(std::memcmp(bytes.data(),magic,8)!=0){++vae_errors;std::error_code ec;fs::remove(path,ec);return false;}
 auto stored_digest=std::string(bytes.data()+bytes.size()-32,32);
 std::vector<char> content(bytes.begin(),bytes.end()-32);
 auto expected=sha_memory(content.data(),content.size());
 // Compare raw bytes to the canonical digest bytes.
 const char* hex="0123456789abcdef"; std::vector<char> digest_bytes; digest_bytes.reserve(32);
 for(size_t i=0;i+1<expected.size();i+=2){ auto val=[&](char c){return c>='0'&&c<='9'?c-'0':c-'a'+10;}; digest_bytes.push_back(char((val(expected[i])<<4)|val(expected[i+1]))); }
 if(std::memcmp(digest_bytes.data(),stored_digest.data(),32)!=0){++vae_errors;std::error_code ec;fs::remove(path,ec);return false;}
 size_t off=8; uint32_t ver=0; if(!read_u32_le(bytes,off,ver)||ver!=1){++vae_errors;std::error_code ec;fs::remove(path,ec);return false;}
 uint32_t key_len=0; if(!read_u32_le(bytes,off,key_len)||off+key_len>bytes.size()-32||std::string(bytes.data()+off,key_len)!=key){++vae_errors;std::error_code ec;fs::remove(path,ec);return false;}
 off+=key_len;
 uint32_t rank=0; if(!read_u32_le(bytes,off,rank)||rank<4||rank>5){++vae_errors;std::error_code ec;fs::remove(path,ec);return false;}
 shape.clear(); uint64_t count=1;
 for(uint32_t i=0;i<rank;++i){ if(off+8>bytes.size()-32){++vae_errors;std::error_code ec;fs::remove(path,ec);return false;} int64_t dim=0; std::memcpy(&dim,bytes.data()+off,8); off+=8; if(dim<=0||dim>INT32_MAX){++vae_errors;std::error_code ec;fs::remove(path,ec);return false;} shape.push_back(dim); count*=uint64_t(dim); }
 uint64_t stored_count=0; if(!read_u64_le(bytes,off,stored_count)||stored_count!=count||off+count*4!=bytes.size()-32){++vae_errors;std::error_code ec;fs::remove(path,ec);return false;}
 values.resize(size_t(count)); std::memcpy(values.data(),bytes.data()+off,size_t(count*4));
 return true;
}
static void vae_cache_store(const std::string& key,const std::vector<int64_t>& shape,const std::vector<float>& values) {
 std::vector<char> content; content.reserve(64+key.size()+shape.size()*8+values.size()*4);
 static const char magic[8]={'R','D','V','A','E','0','1','\0'};
 content.insert(content.end(),magic,magic+8);
 write_u32_le(content,1); write_u32_le(content,uint32_t(key.size()));
 content.insert(content.end(),key.begin(),key.end());
 write_u32_le(content,uint32_t(shape.size()));
 for(auto dim:shape){ char b[8]; std::memcpy(b,&dim,8); content.insert(content.end(),b,b+8); }
 write_u64_le(content,uint64_t(values.size()));
 const char* vp=reinterpret_cast<const char*>(values.data()); content.insert(content.end(),vp,vp+values.size()*sizeof(float));
 auto digest_hex=sha_memory(content.data(),content.size());
 const char* hex="0123456789abcdef"; auto val=[&](char c){return c>='0'&&c<='9'?c-'0':c-'a'+10;};
 for(size_t i=0;i<digest_hex.size();i+=2)content.push_back(char((val(digest_hex[i])<<4)|val(digest_hex[i+1])));
 write_file_bytes_atomic(vae_dir/(key+".latent"),content);
}
static void encode_reference_latent_dgl(sd_ctx_t* local,const json& prof,int width,int height,const sd_tensor_t* image,std::vector<int64_t>& shape,std::vector<float>& values) {
 auto* dgl=sd_ctx_get_dgl_ctx(local); if(!dgl)throw std::runtime_error("DGL context unavailable for VAE latent encode");
 const auto vae_path=fs::canonical(fs::u8path(prof.at("vae_path").get<std::string>())).u8string();
 std::ostringstream s;
 s<<"var {\n    vae_path = "<<json(vae_path).dump()<<";\n    width = "<<width<<";\n    height = "<<height<<";\n}\n";
 s<<R"(
fn crop_canvas(input, width, height) {
    shape = tensor::shape(input)
    crop_width = math::min(shape[1], math::floor(shape[2] * width / height))
    crop_height = math::min(shape[2], math::floor(shape[1] * height / width))
    start = [math::floor((shape[1] - crop_width) / 2), math::floor((shape[2] - crop_height) / 2)]
    return tensor::crop(input, axes = [1, 2], start = start, size = [crop_width, crop_height])
}
fn fit_canvas(input, width, height, mode) {
    cropped = crop_canvas(input, width, height)
    return tensor::interpolate(cropped, size = [width, height], axes = [1, 2], mode = mode)
}
fn main(first_frame) {
    vae = load_vae(vae_path, family = "wan2_2_ti2v", backend = "ROCm0")
    pixels = tensor::unsqueeze(image::to_f32(fit_canvas(first_frame, width, height, mode = "nearest"), channels = 3), axis = 2)
    rng = make_rng("cuda", seed = 0)
    latent = vae_to_dit_latents(vae, vae_encode(vae, pixels, rng = rng))
    return {latent = latent}
}
)";
 const auto script=s.str();
 if(sd_dgl_check(script.c_str(),true)!=SD_STATUS_OK)
  throw std::runtime_error(std::string("VAE latent DGL check failed: ")+(sd_dgl_error()?sd_dgl_error():"unknown"));
 sd_dgl_input_t input{}; input.name="first_frame"; input.kind=SD_DGL_INPUT_TENSOR; input.value.tensor=image;
 sd_dgl_result_t* result=nullptr;
 auto st=sd_dgl_run(dgl,script.c_str(),&input,1,&result);
 if(st!=SD_STATUS_OK){ std::string err=sd_dgl_error()?sd_dgl_error():"unknown"; sd_dgl_result_free(result); throw std::runtime_error("VAE latent DGL encode failed: "+err); }
 const sd_tensor_t* latent=sd_dgl_result_tensor(result,"latent");
 if(!latent||sd_tensor_type(latent)!=SD_TENSOR_F32) { sd_dgl_result_free(result); throw std::runtime_error("VAE latent DGL result missing F32 latent"); }
 size_t rank=sd_tensor_rank(latent); if(rank<4||rank>5){ sd_dgl_result_free(result); throw std::runtime_error("VAE latent DGL result has unexpected rank"); }
 shape.clear(); uint64_t count=1;
 for(size_t i=0;i<rank;++i){ auto d=sd_tensor_dim(latent,i); if(d<=0){sd_dgl_result_free(result);throw std::runtime_error("VAE latent DGL result has empty dimension");} shape.push_back(d); count*=uint64_t(d); }
 size_t bytes=sd_tensor_byte_size(latent); if(bytes!=count*sizeof(float)){sd_dgl_result_free(result);throw std::runtime_error("VAE latent DGL result size mismatch");}
 values.resize(size_t(count)); std::memcpy(values.data(),sd_tensor_data(latent),bytes);
 sd_dgl_result_free(result);
}
static std::string trusted_hash(const json& trusted,const char* key) {
 if(!trusted.is_object())return {};
 try {
  auto it=trusted.find(key); if(it==trusted.end()||!it->is_string())return {};
  auto value=it->get<std::string>();
  if(value.size()!=64||value.find_first_not_of("0123456789abcdef")!=std::string::npos)return {};
  return value;
 } catch(...){return {};}
}
static const json* trusted_identities(const json& p) {
 if(p.is_object()&&p.contains("trusted_identities")&&p.at("trusted_identities").is_object())return &p.at("trusted_identities");
 return nullptr;
}
static std::string module_hash(const wchar_t* name) {
 HMODULE mod=GetModuleHandleW(name);wchar_t path[MAX_PATH];
 DWORD n=mod?GetModuleFileNameW(mod,path,MAX_PATH):0;
 if(!n||n>=MAX_PATH)throw std::runtime_error("Cannot identify HIP runtime module");
 return sha(fs::path(path));
}
static json hardware_fingerprint(const json* trusted=nullptr) {
 try {
  int count=0,driver=0,runtime=0;hipDeviceProp_t props{};
  if(hipGetDeviceCount(&count)!=hipSuccess||count<1||hipGetDeviceProperties(&props,0)!=hipSuccess)
   throw std::runtime_error("HIP device 0 unavailable");
  std::string arch=props.gcnArchName;arch=arch.substr(0,arch.find(':'));
  if(arch!="gfx1030")throw std::runtime_error("HIP device 0 is not gfx1030");
  auto ds=hipDriverGetVersion(&driver),rs=hipRuntimeGetVersion(&runtime);
  char bus[64]{};auto bs=hipDeviceGetPCIBusId(bus,sizeof(bus),0);
  constexpr char hex[]="0123456789abcdef";std::string uuid;
  for(unsigned char b:props.uuid.bytes){uuid+=hex[b>>4];uuid+=hex[b&15];}
  wchar_t exe[MAX_PATH];DWORD n=GetModuleFileNameW(nullptr,exe,MAX_PATH);
  if(!n||n>=MAX_PATH)throw std::runtime_error("Cannot identify worker");
  std::string worker_sha=trusted?trusted_hash(*trusted,"worker_sha256"):std::string();
  if(worker_sha.empty())worker_sha=sha(fs::path(exe));
  auto module=[&](const wchar_t* name,const char* filename) {
   if(trusted&&trusted->contains("worker_libraries")&&trusted->at("worker_libraries").is_object()){
    auto value=trusted_hash(trusted->at("worker_libraries"),filename);if(!value.empty())return value;
   }
   return module_hash(name);
  };
  return {{"available",true},{"backend","hip"},{"architecture",arch},{"device",0},{"device_name",props.name},
          {"device_uuid",uuid},{"pci_bus_id",bs==hipSuccess?json(bus):json(nullptr)},
          {"hip_driver_version",ds==hipSuccess?json(driver):json(nullptr)},
          {"hip_runtime_version",rs==hipSuccess?json(runtime):json(nullptr)},
          {"worker_sha256",worker_sha},
          {"runtime_sha256",{{"amdhip64",module(L"amdhip64_7.dll","amdhip64_7.dll")},{"hipblas",module(L"hipblas.dll","hipblas.dll")},
                             {"hipblaslt",module(L"libhipblaslt.dll","libhipblaslt.dll")},{"rocblas",module(L"rocblas.dll","rocblas.dll")}}}};
 } catch(const std::exception& e){return {{"available",false},{"error",e.what()}};}
}
static std::string utf8(const fs::path& p){return p.u8string();}
static fs::path valid_file(const json& j,const char* k) {
 auto p=fs::u8path(j.at(k).get<std::string>()); if(!p.is_absolute()||!fs::is_regular_file(p))throw std::runtime_error(std::string("Missing or nonabsolute component: ")+k);
 return fs::canonical(p);
}
// Require Q8_0 matrix weights. Small scalar/vector constants may remain floating point.
static void validate_q8(const fs::path& path) {
 // The upstream reader folds 5D convolution shapes into four dimensions,
 // as the diffusion loader does for Wan patch embeddings.
 GGUFReader reader;
 if(!reader.load(path.u8string()))throw std::runtime_error("Diffusion and encoder must be valid GGUF files");
 bool q8=false,valid=true;
 for(const auto& tensor:reader.tensors()){
  if(cancelled)throw std::runtime_error("cancelled");
  auto type=tensor.type;auto ne=tensor.shape;ne.resize(4,1);
  if(type==GGML_TYPE_Q8_0){if(ne[1]>1||ne[2]>1||ne[3]>1)q8=true;continue;}
  bool matrix=ne[1]>1||ne[2]>1||ne[3]>1;
  if(type!=GGML_TYPE_F32&&type!=GGML_TYPE_F16&&type!=GGML_TYPE_BF16)valid=false;
  const std::string patch_suffix=".patch_embedding.weight";
  bool patch=tensor.name=="patch_embedding.weight"||
      (tensor.name.size()>=patch_suffix.size()&&tensor.name.compare(tensor.name.size()-patch_suffix.size(),patch_suffix.size(),patch_suffix)==0);
  // QuantStack's Wan Q8_0 keeps these conditioning, output and modulation
  // tensors in native precision. Do not admit arbitrary floating matrices.
  const auto& n=tensor.name;
  bool wan_native=n=="head.head.weight"||n=="head.modulation"||
      n=="text_embedding.0.weight"||n=="text_embedding.2.weight"||
      n=="time_embedding.0.weight"||n=="time_embedding.2.weight"||n=="time_projection.1.weight"||
      n=="trainable_cond_mask.weight"||n.rfind("trainable_cond_mask",0)==0||
      n.rfind("audio_injector.",0)==0||n.rfind("casual_audio_encoder.",0)==0||
      n.rfind("cond_encoder.",0)==0||n.rfind("frame_packer.",0)==0||
      (n.rfind("blocks.",0)==0&&n.size()>=11&&n.compare(n.size()-11,11,".modulation")==0);
  // FLUX.2 Klein Q8 GGUFs keep selected attention/modulation/input projections
  // in BF16 (not arbitrary float matrices); allow only those named tensors.
  bool flux2_native=(n.rfind("double_blocks.",0)==0&&
          (n.find(".img_attn.")!=std::string::npos||n.find(".txt_attn.")!=std::string::npos))||
      n.rfind("double_stream_modulation_",0)==0||n.rfind("single_stream_modulation.",0)==0||
      n=="final_layer.linear.weight"||n=="final_layer.adaLN_modulation.1.weight"||
      n=="img_in.weight"||n=="txt_in.weight"||n.rfind("time_in.",0)==0;
  bool flux2_bf16=type==GGML_TYPE_BF16&&flux2_native;
  if(matrix && !patch && !wan_native && !flux2_bf16 && (ne[0]>64 || ne[1]>64 || ne[2]>1 || ne[3]>1))valid=false;
 }
 if(!q8||!valid)throw std::runtime_error("GGUF must contain Q8_0 matrix weights without other quantized or large floating-point matrices");
}
static uint64_t env_bytes(const char* key) {
 const char* p=std::getenv(key);if(!p||!*p)return 0;uint64_t n=0;
 for(;*p;++p){if(*p<'0'||*p>'9'||n>(UINT64_MAX-uint64_t(*p-'0'))/10)throw std::runtime_error(std::string("Invalid memory guard: ")+key);n=n*10+uint64_t(*p-'0');}return n;
}
struct RamLimits { uint64_t ceiling=0,floor_bytes=0; std::string source; };
static bool ram_limits_from_settings(const fs::path& path,uint64_t& ceiling,uint64_t& min_free_mib) {
 std::ifstream f(path);if(!f)return false;
 try{
  auto j=json::parse(f);
  if(!j.contains("limits")||!j.at("limits").is_object())return false;
  ceiling=j.at("limits").value("MaxSystemRamBytes",uint64_t(0));
  min_free_mib=j.at("limits").value("MinFreeRamMiB",uint64_t(0));
  return ceiling>0;
 }catch(...){return false;}
}
static RamLimits resolve_ram_limits() {
 RamLimits r;
 const uint64_t env_ceiling=env_bytes("LLAMA_RAM_CEILING_BYTES");
 const uint64_t env_floor=env_bytes("LLAMA_RAM_FLOOR_BYTES");
 uint64_t set_ceiling=0,set_mib=0;std::string set_source;
 const char* override_p=std::getenv("RDNA2_SETTINGS_JSON");
 std::vector<fs::path> candidates;
 if(override_p&&*override_p)candidates.push_back(fs::u8path(override_p));
 else{
  wchar_t exe[MAX_PATH];DWORD n=GetModuleFileNameW(nullptr,exe,MAX_PATH);
  if(n&&n<MAX_PATH){auto dir=fs::path(exe).parent_path();candidates={dir/"settings.json",dir/".."/"settings.json",dir/".."/"user-data"/"settings.json",dir/".."/".."/"settings.json"};}
 }
 for(auto& c:candidates)if(ram_limits_from_settings(c,set_ceiling,set_mib)){set_source=utf8(c);break;}
 r.ceiling=env_ceiling?env_ceiling:set_ceiling;
 r.source=env_ceiling?"env":set_source;
 r.floor_bytes=env_floor?env_floor:(set_mib?set_mib*(1024ull*1024ull):0);
 return r;
}
struct WorkerLease {
 HANDLE h=nullptr;
 bool acquire(std::string& err){
  h=CreateMutexW(nullptr,FALSE,L"Global\\RDNA2MediaWorkerLeaseV1");
  if(!h){err="cannot create worker lease mutex";return false;}
  if(GetLastError()==ERROR_ALREADY_EXISTS){err="another rdna2-media-worker instance is already running (Global\\RDNA2MediaWorkerLeaseV1 held); refusing concurrent start";CloseHandle(h);h=nullptr;return false;}
  return true;
 }
 ~WorkerLease(){if(h)CloseHandle(h);}
};
static std::string gib(uint64_t bytes) {
 // Round down so the requested budget never exceeds measured headroom.
 uint64_t units=bytes/1024;std::ostringstream o;o<<std::fixed<<std::setprecision(9)<<double(units)/(1024.0*1024.0);return o.str();
}
static json device_and_budgets(const json& p,sd_ctx_opt_t* opt) {
 int count=0;if(hipGetDeviceCount(&count)!=hipSuccess||count<1)throw std::runtime_error("HIP device 0 unavailable");
 hipDeviceProp_t props{};if(hipGetDeviceProperties(&props,0)!=hipSuccess)throw std::runtime_error("Cannot inspect HIP device 0");
 std::string arch=props.gcnArchName;arch=arch.substr(0,arch.find(':'));
 if(arch!="gfx1030")throw std::runtime_error("HIP device 0 is not gfx1030");
 if(hipSetDevice(0)!=hipSuccess)throw std::runtime_error("Cannot select HIP device 0");
 size_t free_vram=0,total_vram=0;
 if(hipMemGetInfo(&free_vram,&total_vram)!=hipSuccess)throw std::runtime_error("Cannot measure HIP memory");
 MEMORYSTATUSEX m{};m.dwLength=sizeof(m);PROCESS_MEMORY_COUNTERS_EX proc{};proc.cb=sizeof(proc);
 if(!GlobalMemoryStatusEx(&m)||!GetProcessMemoryInfo(GetCurrentProcess(),(PROCESS_MEMORY_COUNTERS*)&proc,sizeof(proc)))throw std::runtime_error("Cannot measure host memory");
 constexpr uint64_t GiB=1ull<<30;
 auto limits=resolve_ram_limits();
 if(!limits.ceiling)throw std::runtime_error("Refusing uncapped run: LLAMA_RAM_CEILING_BYTES is unset and no settings.json with limits.MaxSystemRamBytes was found (set the env var or RDNA2_SETTINGS_JSON)");
 uint64_t ram_floor=std::max(2*GiB,limits.floor_bytes);
 uint64_t commit_floor=std::max(2*GiB,env_bytes("LLAMA_COMMIT_FLOOR_BYTES"));
 uint64_t ceiling=limits.ceiling;
 auto head=[](uint64_t avail,uint64_t floor){return avail>floor?avail-floor:0;};
 uint64_t ram=std::min(head(m.ullAvailPhys,ram_floor),head(m.ullAvailPageFile,commit_floor));
 ram=std::min(ram,head(ceiling,proc.WorkingSetSize));
 ram=head(ram,GiB); // Reserve non-residency allocations and staging.
 uint64_t vram=head(free_vram,std::max<uint64_t>(2*GiB,free_vram/8));
 // Optional profile placement object configures disk residency, prefetch, mmap,
 // segmented execution, auto-fit, and stricter memory budgets.
 const json placement = (p.contains("placement") && p.at("placement").is_object()) ? p.at("placement") : json::object();
 // Optional profile limits (top-level or under placement) may tighten measured budgets.
 if(p.contains("max_ram_bytes"))ram=std::min(ram,p.at("max_ram_bytes").get<uint64_t>());
 if(p.contains("max_vram_bytes"))vram=std::min(vram,p.at("max_vram_bytes").get<uint64_t>());
 if(placement.contains("max_ram_bytes"))ram=std::min(ram,placement.at("max_ram_bytes").get<uint64_t>());
 if(placement.contains("max_vram_bytes"))vram=std::min(vram,placement.at("max_vram_bytes").get<uint64_t>());
 constexpr uint64_t quantum=256ull*1024*1024;ram=ram/quantum*quantum;vram=vram/quantum*quantum;
 if(ram<quantum||vram<quantum)throw std::runtime_error("Insufficient safe memory headroom");
 const std::string params_backend = placement.value("params_backend", p.value("params_backend", std::string()));
 const bool disk_streaming = params_backend.find("disk") != std::string::npos;
 const std::string segmented_compute = placement.value("segmented_compute", p.value("segmented_compute", std::string("auto")));
 if(segmented_compute!="auto"&&segmented_compute!="on"&&segmented_compute!="off")
  throw std::runtime_error("Invalid segmented_compute mode: "+segmented_compute);
 // Default prefetch ON and mmap OFF when disk streaming is requested explicitly;
 // keep legacy defaults (auto_fit=true, mmap=true, disable_prefetch=true) otherwise.
 const bool disable_prefetch = placement.contains("disable_prefetch") ? placement.at("disable_prefetch").get<bool>() : !disk_streaming;
 const bool enable_mmap = placement.contains("enable_mmap") ? placement.at("enable_mmap").get<bool>() : !disk_streaming;
 const bool auto_fit = placement.contains("auto_fit") ? placement.at("auto_fit").get<bool>() : params_backend.empty();
 check(sd_opt_set_string(opt,"max_ram",gib(ram).c_str()));
 check(sd_opt_set_string(opt,"max_vram",gib(vram).c_str()));
 check(sd_opt_set_bool(opt,"auto_fit",auto_fit));
 check(sd_opt_set_bool(opt,"enable_mmap",enable_mmap));
 check(sd_opt_set_bool(opt,"disable_prefetch",disable_prefetch));
 check(sd_opt_set_string(opt,"segmented_compute",segmented_compute.c_str()));
 if(!params_backend.empty()) check(sd_opt_set_string(opt,"params_backend",params_backend.c_str()));
 return {{"device_name",props.name},{"architecture",arch},{"ram_budget_bytes",ram},{"vram_budget_bytes",vram},
         {"params_backend",params_backend},{"disk_streaming",disk_streaming},
         {"segmented_compute",segmented_compute},{"disable_prefetch",disable_prefetch},
         {"enable_mmap",enable_mmap},{"auto_fit",auto_fit}};
}
// Fail-fast validation for the opt-in LTX latent interpolation options.
// Runs before any context creation (load) and before sd_generate_video
// (generate); the LTXAV-only check itself stays in deps and its error is
// surfaced verbatim via check()/sd_get_last_error().
static void validate_latent_interp_options(const json& src,bool is_video) {
 const json probe=src.is_object()?src:json::object();
 const json placement=(probe.contains("placement")&&probe.at("placement").is_object())?probe.at("placement"):json::object();
 bool present=false,enabled=false;
 double alpha=0.70,flow_scale=0.5; std::string mode="slerp",rife_weights;
 auto scan=[&](const json& obj){
  if(obj.contains("latent_interp_2x")){present=true;if(!obj.at("latent_interp_2x").is_boolean())throw std::runtime_error("latent_interp_2x must be a boolean");enabled=obj.at("latent_interp_2x").get<bool>();}
  if(obj.contains("latent_interp_alpha")){present=true;if(!obj.at("latent_interp_alpha").is_number())throw std::runtime_error("latent_interp_alpha must be in [0,1]");alpha=obj.at("latent_interp_alpha").get<double>();}
  if(obj.contains("latent_interp_mode")){present=true;if(!obj.at("latent_interp_mode").is_string())throw std::runtime_error("latent_interp_mode must be slerp, lerp, cog, block_flow, dis_flow, fsr3_of, or rife_hip");mode=obj.at("latent_interp_mode").get<std::string>();}
  if(obj.contains("interp_flow_scale")){present=true;if(!obj.at("interp_flow_scale").is_number())throw std::runtime_error("interp_flow_scale must be one of 0.25, 0.5, or 1.0");flow_scale=obj.at("interp_flow_scale").get<double>();}
  if(obj.contains("interp_rife_weights")){present=true;if(!obj.at("interp_rife_weights").is_string())throw std::runtime_error("interp_rife_weights must be a string");rife_weights=obj.at("interp_rife_weights").get<std::string>();}
 };
 scan(probe);scan(placement);
 if(!present)return;
 if(!is_video)throw std::runtime_error("latent_interp_2x requires an LTXAV video model");
 if(!std::isfinite(alpha)||alpha<0.0||alpha>1.0)throw std::runtime_error("latent_interp_alpha must be in [0,1]");
 if(mode=="rife_vulkan")
  throw std::runtime_error("latent_interp_mode 'rife_vulkan' is unsupported and removed; use 'rife_hip' with interp_rife_weights instead");
 if(mode!="slerp"&&mode!="lerp"&&mode!="cog"&&mode!="block_flow"&&mode!="dis_flow"&&mode!="fsr3_of"&&mode!="rife_hip")
  throw std::runtime_error("latent_interp_mode must be slerp, lerp, cog, block_flow, dis_flow, fsr3_of, or rife_hip");
 if(enabled&&!std::isfinite(flow_scale))throw std::runtime_error("interp_flow_scale must be one of 0.25, 0.5, or 1.0");
 if(enabled&&std::abs(flow_scale-0.25)>1e-6&&std::abs(flow_scale-0.5)>1e-6&&std::abs(flow_scale-1.0)>1e-6)
  throw std::runtime_error("interp_flow_scale must be one of 0.25, 0.5, or 1.0");
 if(enabled&&mode=="rife_hip"){
  if(rife_weights.empty())throw std::runtime_error("interp_rife_weights is required when latent_interp_mode=rife_hip (packed flat-binary weights from tools/pack_rife_weights.py)");
  std::error_code ec;
  if(!fs::is_regular_file(fs::u8path(rife_weights),ec))
   throw std::runtime_error("interp_rife_weights '"+rife_weights+"' does not exist or is not a regular file");
  std::string error;
  if(!sd::dgl::interp::validate_rife_weights(rife_weights,error))throw std::runtime_error(error);
 }
}
static void validate_generation_limits(const json& p) {
 const int w=p.value("width",512),h=p.value("height",512),steps=p.value("steps",20),frames=p.value("video_frames",6),fps=p.value("fps",16);
 if(w<1||h<1||w%8||h%8||steps<1||frames<1||fps<1)throw std::runtime_error("Invalid generation dimensions or settings");
 const int checkpoint_every=p.value("checkpoint_every",1);
 if(checkpoint_every<1)throw std::runtime_error("Invalid checkpoint_every");
}
static void load(const std::string& id,const json& p) {
 if(!p.is_object()||p.value("backend",std::string())!="hip"||p.value("device",-1)!=0||p.value("architecture",std::string())!="gfx1030")throw std::runtime_error("Only HIP device 0 gfx1030 is supported");
 if(p.value("kind",std::string())!="image"&&p.value("kind",std::string())!="video")throw std::runtime_error("Invalid profile kind");
 validate_latent_interp_options(p,p.value("kind",std::string())=="video");
 auto d=valid_file(p,"diffusion_path"), e=valid_file(p,"encoder_path"), v=valid_file(p,"vae_path");
 std::string audio_enc_s, audio_vae_s, connectors_s;
 if(p.contains("audio_encoder_path")&&p.at("audio_encoder_path").is_string()&&!p.at("audio_encoder_path").get<std::string>().empty())
  audio_enc_s=utf8(valid_file(p,"audio_encoder_path"));
 if(p.contains("audio_vae_path")&&p.at("audio_vae_path").is_string()&&!p.at("audio_vae_path").get<std::string>().empty())
  audio_vae_s=utf8(valid_file(p,"audio_vae_path"));
 if(p.contains("embeddings_connectors_path")&&p.at("embeddings_connectors_path").is_string()&&!p.at("embeddings_connectors_path").get<std::string>().empty())
  connectors_s=utf8(valid_file(p,"embeddings_connectors_path"));
 const json* trusted=trusted_identities(p);
 const std::string wfmt=p.value("weight_format",std::string("q8"));
 if(wfmt=="q8"){validate_q8(d);validate_q8(e);}
 else if(wfmt!="auto"&&wfmt!="safetensors"&&wfmt!="mixed")throw std::runtime_error("Unsupported weight_format: "+wfmt);
 if(cancelled)throw std::runtime_error("cancelled");
 if(ctx)throw std::runtime_error("Unload the current model first");
 auto mode=p.value("cache_mode",std::string("disabled")); int capacity=p.value("conditioning_cache_size",0);
 if(mode!="disabled"&&mode!="memory"&&mode!="persistent")throw std::runtime_error("Unknown conditioning cache mode");
 if(mode=="persistent"){auto dir=fs::u8path(p.at("cache_dir").get<std::string>());if(!dir.is_absolute())throw std::runtime_error("cache_dir must be absolute");} 
 if((mode=="disabled"&&capacity!=0)||(mode=="memory"&&capacity<=0)||(mode=="persistent"&&capacity<0))throw std::runtime_error("Invalid conditioning cache capacity");
 // Prefer the statically linked ROCm0 backend; calling ggml_backend_load_all()
 // inside a shared runtime bin/ folder loads ggml-base.dll a second time and
 // trips GGML_ASSERT(prev != ggml_uncaught_exception).
 auto dev=ggml_backend_dev_by_name("ROCm0");
 if(!dev){ggml_backend_load_all();dev=ggml_backend_dev_by_name("ROCm0");}
 if(!dev||ggml_backend_dev_type(dev)!=GGML_BACKEND_DEVICE_TYPE_GPU)throw std::runtime_error("HIP device ROCm0 unavailable");
 progress(id,"loading");
 wchar_t exe[MAX_PATH];DWORD exe_len=GetModuleFileNameW(nullptr,exe,MAX_PATH);if(!exe_len||exe_len>=MAX_PATH)throw std::runtime_error("Cannot identify worker");
 const auto worker_sha=(trusted?trusted_hash(*trusted,"worker_sha256"):std::string());
 std::vector<std::pair<std::string,fs::path>> hash_jobs;
 std::map<std::string,std::string> hashed;
 const auto queue_verified=[&](const char* key,const fs::path& file) {
  if(trusted&&trusted->contains("components")&&trusted->at("components").is_object()){
   auto value=trusted_hash(trusted->at("components"),key);if(!value.empty()){hashed[key]=value;return;}
  }
  hash_jobs.emplace_back(key,file);
 };
 queue_verified("diffusion",d);
 queue_verified("encoder",e);
 queue_verified("vae",v);
 if(!audio_enc_s.empty()) queue_verified("audio_encoder",fs::u8path(audio_enc_s));
 if(!audio_vae_s.empty()) queue_verified("audio_vae",fs::u8path(audio_vae_s));
 if(!connectors_s.empty()) queue_verified("embeddings_connectors",fs::u8path(connectors_s));
 const bool need_worker_sha=worker_sha.empty();
 if(need_worker_sha)hash_jobs.emplace_back("__worker__",fs::path(exe));
 {
  std::vector<std::future<std::string>> futures;
  futures.reserve(hash_jobs.size());
  for(auto& job:hash_jobs)futures.push_back(std::async(std::launch::async,[file=job.second]{return sha(file);}));
  for(size_t i=0;i<hash_jobs.size();++i)hashed[hash_jobs[i].first]=futures[i].get();
 }
 json components={{"diffusion",hashed["diffusion"]},{"encoder",hashed["encoder"]},{"vae",hashed["vae"]}};
 if(!audio_enc_s.empty()) components["audio_encoder"]=hashed["audio_encoder"];
 if(!audio_vae_s.empty()) components["audio_vae"]=hashed["audio_vae"];
 if(!connectors_s.empty()) components["embeddings_connectors"]=hashed["embeddings_connectors"];
 json identity={{"backend","hip"},{"device",0},{"architecture","gfx1030"},{"sd_commit","d38b39e93e556918208dbebd7c749d957ade1ed8"},{"sdk_sha256","c24043260f4890bbab3dbd922dc9f7e0910f05d359d293dfbfaf9d2cdbf789a5"},{"worker_sha256",need_worker_sha?hashed["__worker__"]:worker_sha},{"weight_format",wfmt},{"components",components}};
 if(cancelled)throw std::runtime_error("cancelled");
 identity["hardware"]=hardware_fingerprint(trusted);if(!identity["hardware"].value("available",false))throw std::runtime_error("Cannot identify HIP device");
 identity["runtime_sha256"]=identity["hardware"].at("runtime_sha256");
 auto opt=sd_ctx_opt_create(); if(!opt)throw std::runtime_error("Context options allocation failed");
 sd_ctx_t* next=nullptr;
 auto load_io_before = process_io_and_mem_sample();
 try {
  identity["placement"]=device_and_budgets(p,opt);
  check(sd_opt_set_string(opt,"diffusion_model_path",utf8(d).c_str()));
  check(sd_opt_set_string(opt,"llm_path",utf8(e).c_str()));
  check(sd_opt_set_string(opt,"vae_path",utf8(v).c_str()));
  if(!audio_enc_s.empty()) check(sd_opt_set_string(opt,"audio_encoder_path",audio_enc_s.c_str()));
  if(!audio_vae_s.empty()) check(sd_opt_set_string(opt,"audio_vae_path",audio_vae_s.c_str()));
  if(!connectors_s.empty()) check(sd_opt_set_string(opt,"embeddings_connectors_path",connectors_s.c_str()));
  check(sd_opt_set_string(opt,"backend","ROCm0"));
  check(sd_opt_set_int(opt,"conditioning_cache_size",capacity));
  check(sd_ctx_create(opt,&next));
  identity["model_version"]=sd_get_model_version_name(next);
  check(sd_ctx_preload_models(next));if(cancelled)throw std::runtime_error("cancelled");
 } catch(...) {sd_ctx_free(next);sd_opt_free(opt);throw;}
 sd_opt_free(opt);
 identity["load_telemetry"]={{"before",load_io_before},{"after",process_io_and_mem_sample()}};
 generation_cold_load=true;
 {
  std::lock_guard<std::mutex> l(vae_mu);
  vae_persistent=(mode=="persistent");
  if(vae_persistent){
   vae_dir=fs::u8path(p.at("cache_dir").get<std::string>())/"vae-latents";
   std::error_code ec; fs::create_directories(vae_dir,ec);
  } else vae_dir.clear();
  vae_hits=0;vae_misses=0;vae_writes=0;vae_errors=0;
 }
 {std::lock_guard<std::mutex> l(state_mu);ctx=next;profile=p;model_identity=std::move(identity);}
}
static void avi(const fs::path& path,sd_result_t* r,int w,int h,int fps,size_t count,const rdna2_writer::Pcm16Audio* audio) {
 rdna2_writer::write_avi(utf8(path),w,h,fps,count,[&](size_t i,uint8_t* rgb){
  auto t=sd_result_get_image(r,i); if(!t||sd_tensor_dim(t,0)!=3||sd_tensor_dim(t,1)!=w||sd_tensor_dim(t,2)!=h)throw std::runtime_error("Unexpected video dimensions");
  std::memcpy(rgb,sd_tensor_data(t),size_t(w)*size_t(h)*3);
 },audio);
}
static void png_write(void* data,void* bytes,int size){static_cast<std::ostream*>(data)->write(static_cast<const char*>(bytes),size);}
static void apply_cache_options(sd_opt_t* opt,const json& c) {
 if(!c.is_object())throw std::runtime_error("cache must be an object");
 if(!c.contains("mode")||!c.at("mode").is_string())throw std::runtime_error("cache.mode is required");
 static const std::vector<std::string> modes={"disabled","easycache","ucache","dbcache","taylorseer","cache_dit","spectrum"};
 const auto mode=c.at("mode").get<std::string>();
 if(std::find(modes.begin(),modes.end(),mode)==modes.end())throw std::runtime_error("Unsupported cache mode: "+mode);
 check(sd_opt_set_string(opt,"cache.mode",mode.c_str()));
 for(auto it=c.begin();it!=c.end();++it){
  const auto& key=it.key();const auto& value=it.value();
  if(key=="mode")continue;
  const std::string option="cache."+key;
  if(key=="fn_compute_blocks"||key=="bn_compute_blocks"||key=="max_cached_steps"||key=="max_continuous_cached_steps"||
     key=="max_warmup_steps"||key=="spectrum_m"||key=="spectrum_warmup_steps"||key=="spectrum_window_size"||
     key=="taylorseer_n_derivatives"||key=="taylorseer_skip_interval"){
   if(!value.is_number_integer())throw std::runtime_error("cache."+key+" must be an integer");
   check(sd_opt_set_int(opt,option.c_str(),value.get<int64_t>()));
  } else if(key=="reset_error_on_compute"||key=="scm_policy_dynamic"||key=="use_relative_threshold"){
   if(!value.is_boolean())throw std::runtime_error("cache."+key+" must be a boolean");
   check(sd_opt_set_bool(opt,option.c_str(),value.get<bool>()));
  } else if(key=="reuse_threshold"||key=="start_percent"||key=="end_percent"||key=="error_decay_rate"||
            key=="residual_diff_threshold"||key=="spectrum_flex_window"||key=="spectrum_lam"||
            key=="spectrum_stop_percent"||key=="spectrum_w"){
   if(!value.is_number())throw std::runtime_error("cache."+key+" must be a number");
   check(sd_opt_set_float(opt,option.c_str(),value.get<double>()));
  } else if(key=="scm_mask"){
   if(!value.is_string())throw std::runtime_error("cache.scm_mask must be a string");
   check(sd_opt_set_string(opt,option.c_str(),value.get<std::string>().c_str()));
  } else throw std::runtime_error("Unsupported cache option: "+key);
 }
}
static int read_checkpoint_completed_step(const fs::path& path) {
 try {
  std::ifstream in(path,std::ios::binary); char magic[8]{}; char buf[8];
  if(!in.read(magic,8)||std::memcmp(magic,"SDCKP01\0",8)!=0)return -1;
  uint32_t ver=0,key_len=0,sigmas=0,rank=0,completed=0; uint64_t value_count=0;
  if(!in.read((char*)&ver,4)||ver!=1)return -1;
  if(!in.read((char*)&key_len,4)||key_len>(1u<<20))return -1;
  in.seekg(key_len,std::ios::cur); if(!in)return -1;
  if(!in.read((char*)&sigmas,4))return -1; in.seekg(std::streamoff(sigmas)*4,std::ios::cur); if(!in)return -1;
  if(!in.read((char*)&rank,4)||rank>8)return -1; in.seekg(std::streamoff(rank)*8,std::ios::cur); if(!in)return -1;
  if(!in.read((char*)&completed,4))return -1;
  return int(completed);
 } catch(...) { return -1; }
}
static void generate(const std::string& id,const json& p,bool video) {
 const std::vector<std::string> allowed={"output_root","prompt","negative_prompt","width","height","steps","seed","sampler","scheduler","guidance","reference_image","ref_audio","video_frames","fps","cache","checkpoint_path","resume_checkpoint","checkpoint_every","latent_interp_2x","latent_interp_alpha","latent_interp_mode","interp_flow_scale","interp_rife_weights"};
 if(!p.is_object())throw std::runtime_error("Generation params must be an object");
 for(auto it=p.begin();it!=p.end();++it)if(std::find(allowed.begin(),allowed.end(),it.key())==allowed.end())throw std::runtime_error("Unsupported generation option: "+it.key());
 if(!video&&(p.contains("video_frames")||p.contains("fps")||p.contains("ref_audio")))throw std::runtime_error("Video options require a video request");
 validate_latent_interp_options(p,video);
 validate_generation_limits(p);
 const bool latent_interp_2x=p.value("latent_interp_2x",false);
 const double latent_interp_alpha=p.value("latent_interp_alpha",0.70);
 const std::string latent_interp_mode=p.value("latent_interp_mode",std::string("slerp"));
 const double interp_flow_scale=p.value("interp_flow_scale",0.5);
 const std::string interp_rife_weights=p.value("interp_rife_weights",std::string());
 sd_ctx_t* local;json prof,identity;{std::lock_guard<std::mutex> l(state_mu);local=ctx;prof=profile;identity=model_identity;}
 if(!local||prof.value("kind",std::string())!=(video?"video":"image"))throw std::runtime_error("No matching loaded model");
 int w=p.value("width",512),h=p.value("height",512),steps=p.value("steps",20),frames=p.value("video_frames",6),fps=p.value("fps",16);
 if(latent_interp_2x&&video&&((frames-1)/8+1<2))throw std::runtime_error("latent_interp_2x requires at least 2 latent frames");
 int checkpoint_every=p.value("checkpoint_every",1);
 std::string checkpoint_path=p.value("checkpoint_path",std::string()),resume_checkpoint=p.value("resume_checkpoint",std::string());
 if(!checkpoint_path.empty()&&!fs::u8path(checkpoint_path).is_absolute())throw std::runtime_error("checkpoint_path must be absolute");
 if(!resume_checkpoint.empty()){auto rp=fs::u8path(resume_checkpoint);if(!rp.is_absolute()||!fs::is_regular_file(rp))throw std::runtime_error("resume_checkpoint must be an existing absolute file");}
 const bool checkpoint_enabled=!checkpoint_path.empty(),resume_used=!resume_checkpoint.empty();
 const int resumed_from_step=resume_used?read_checkpoint_completed_step(fs::u8path(resume_checkpoint)):-1;
 json cache_obj=p.contains("cache")?p.at("cache"):json{{"mode","disabled"}};
 if((checkpoint_enabled||resume_used) && cache_obj.is_object() && cache_obj.value("mode",std::string("disabled"))!="disabled")
  throw std::runtime_error("checkpoint/resume cannot be combined with a diffusion-step cache");
 auto root=fs::u8path(p.at("output_root").get<std::string>());if(!root.is_absolute())throw std::runtime_error("output_root must be absolute");
 fs::create_directories(root);root=fs::canonical(root);
 std::string reference_sha, ref_audio_sha;
 if(p.contains("reference_image"))reference_sha=sha(valid_file(p,"reference_image"));
 if(p.contains("ref_audio"))ref_audio_sha=sha(valid_file(p,"ref_audio"));
 std::random_device rd; int64_t seed=p.contains("seed")&&!p["seed"].is_null()?p["seed"].get<int64_t>():-1;
 bool explicit_seed=seed>=0;if(seed<0)seed=((uint64_t(rd())<<32)|rd())&INT64_MAX;
 auto key_identity=identity;key_identity.erase("placement");key_identity.erase("load_telemetry");
 json key_doc={{"schema",1},{"kind",video?"video":"image"},{"profile_id",prof.value("id",std::string())},{"prompt",p.value("prompt",std::string())},{"negative_prompt",p.value("negative_prompt",std::string())},{"width",w},{"height",h},{"steps",steps},{"seed",seed},{"sampler",p.value("sampler",std::string("auto"))},{"scheduler",p.value("scheduler",std::string("auto"))},{"guidance",p.value("guidance",7.0)},{"has_reference",p.contains("reference_image")},{"reference_sha256",reference_sha},{"has_ref_audio",p.contains("ref_audio")},{"ref_audio_sha256",ref_audio_sha},{"video",video},{"frames",frames},{"fps",fps},{"latent_interp_2x",latent_interp_2x},{"latent_interp_alpha",latent_interp_alpha},{"latent_interp_mode",latent_interp_mode},{"interp_flow_scale",interp_flow_scale},{"interp_rife_weights",interp_rife_weights},{"cache",cache_obj},{"identity",key_identity}};
 const std::string checkpoint_key=sha_memory(key_doc.dump());
 auto opt=video?sd_vid_gen_opt_create():sd_img_gen_opt_create();sd_result_t* res=nullptr;
 if(!opt)throw std::runtime_error("Options allocation failed");
 sd_tensor_t* input=nullptr;
 sd_tensor_t* ref_audio_tensor=nullptr;
 rdna2_writer::Pcm16Audio fallback_driving_pcm;
 bool have_fallback_driving_pcm=false;
 bool vae_eligible=false,vae_used=false,vae_hit=false;std::string vae_key,vae_latent_sha,vae_error;
 try {
  check(sd_opt_set_string(opt,"prompt",p.at("prompt").get<std::string>().c_str()));
  check(sd_opt_set_string(opt,"negative_prompt",p.value("negative_prompt",std::string()).c_str()));
  check(sd_opt_set_int(opt,"width",w));check(sd_opt_set_int(opt,"height",h));check(sd_opt_set_int(opt,"seed",seed));check(sd_opt_set_int(opt,"sample.steps",steps));
  if(p.contains("sampler"))check(sd_opt_set_string(opt,"sample.method",p["sampler"].get<std::string>().c_str()));
  if(p.contains("scheduler"))check(sd_opt_set_string(opt,"sample.scheduler",p["scheduler"].get<std::string>().c_str()));
  if(p.contains("guidance"))check(sd_opt_set_float(opt,"sample.guidance.txt_cfg",p["guidance"].get<double>()));
  if(p.contains("cache"))apply_cache_options(opt,cache_obj);
  if(video){check(sd_opt_set_int(opt,"video_frames",frames));check(sd_opt_set_int(opt,"fps",fps));
    if(p.contains("latent_interp_2x"))check(sd_opt_set_bool(opt,"latent_interp_2x",latent_interp_2x));
    if(p.contains("latent_interp_alpha"))check(sd_opt_set_float(opt,"latent_interp_alpha",latent_interp_alpha));
    if(p.contains("latent_interp_mode"))check(sd_opt_set_string(opt,"latent_interp_mode",latent_interp_mode.c_str()));
    if(p.contains("interp_flow_scale"))check(sd_opt_set_float(opt,"interp_flow_scale",interp_flow_scale));
    if(p.contains("interp_rife_weights"))check(sd_opt_set_string(opt,"interp_rife_weights",interp_rife_weights.c_str()));}
  if(checkpoint_enabled||resume_used){
   check(sd_opt_set_string(opt,"sample.checkpoint_key",checkpoint_key.c_str()));
   if(checkpoint_enabled)check(sd_opt_set_string(opt,"sample.checkpoint_path",checkpoint_path.c_str()));
   if(resume_used)check(sd_opt_set_string(opt,"sample.resume_checkpoint",resume_checkpoint.c_str()));
   if(checkpoint_every!=1)check(sd_opt_set_int(opt,"sample.checkpoint_every",checkpoint_every));
  }
  if(p.contains("reference_image")){
   auto path=valid_file(p,"reference_image");int x,y,c; std::ifstream img(path,std::ios::binary|std::ios::ate);auto size=img.tellg();if(size<=0||size>INT_MAX)throw std::runtime_error("Invalid reference image size");std::vector<unsigned char> encoded((size_t)size);img.seekg(0);img.read((char*)encoded.data(),size);if(!img)throw std::runtime_error("Cannot read reference image");auto pixels=stbi_load_from_memory(encoded.data(),(int)size,&x,&y,&c,3);if(!pixels)throw std::runtime_error("Cannot decode reference image");
   int64_t dims[]={3,x,y};input=sd_tensor_create(SD_TENSOR_U8,3,dims,pixels,(size_t)x*y*3);stbi_image_free(pixels);if(!input)throw std::runtime_error("Invalid reference tensor");check(sd_opt_set_tensor(opt,"init_image",input));
  }
  if(video && p.contains("ref_audio")){
   auto audio_path=valid_file(p,"ref_audio");
   auto raw_audio=rdna2_audio::read_wav_f32(utf8(audio_path));
   // Wan 2.2 S2V requires 16 fps, 16 kHz mono, truncated/padded to video_frames.
   const int s2v_fps = (identity.value("model_version",std::string()).find("S2V")!=std::string::npos) ? 16 : fps;
   auto norm=rdna2_audio::normalize_for_s2v(raw_audio,frames,s2v_fps);
   // F32 [C=1, N] tensor for sd_opt_set_audios("ref_audios", ...).
   int64_t adims[]={1,int64_t(norm.frames())};
   ref_audio_tensor=sd_tensor_create(SD_TENSOR_F32,2,adims,norm.samples.data(),norm.samples.size()*sizeof(float));
   if(!ref_audio_tensor)throw std::runtime_error("Invalid ref_audio tensor");
   sd_audio_t sa{16000u,ref_audio_tensor};
   check(sd_opt_set_audios(opt,"ref_audios",&sa,1));
   fallback_driving_pcm=rdna2_writer::pcm16_from_f32(norm.samples.data(),norm.frames(),1,16000);
   have_fallback_driving_pcm=true;
  }
  check(sd_ctx_set_progress_callback(local,progress_cb,(void*)&id,nullptr));
  progress(id,"encoding");
  struct StoreScope { ~StoreScope(){rdna2_store::clear();} } scope;
  if(prof.value("cache_mode",std::string("disabled"))=="persistent"){
   // Placement budgets and load telemetry are volatile snapshots, not model identity.
   auto cache_identity=identity;cache_identity.erase("placement");cache_identity.erase("load_telemetry");
   rdna2_store::configure(prof.at("cache_dir").get<std::string>(),cache_identity.dump(),identity.at("placement").at("ram_budget_bytes").get<uint64_t>());
  }
  vae_eligible=video&&p.contains("reference_image")&&identity.value("model_version",std::string())=="Wan 2.2 TI2V"&&prof.value("cache_mode",std::string("disabled"))=="persistent";
  if(vae_eligible){
   json vk={{"schema",1},{"kind","frozen-first-frame-vae-latent-v1"},{"vae_sha256",identity.at("components").at("vae")},{"diffusion_sha256",identity.at("components").at("diffusion")},{"model_version",identity.value("model_version",std::string())},{"worker_sha256",identity.value("worker_sha256",std::string())},{"sd_commit",identity.value("sd_commit",std::string())},{"backend_identity",identity.at("runtime_sha256")},{"reference_sha256",reference_sha},{"width",w},{"height",h}};
   vae_key=sha_memory(vk.dump());
   std::vector<int64_t> shape;std::vector<float> values;bool loaded=false;
   {std::lock_guard<std::mutex> l(vae_mu);loaded=vae_cache_load(vae_key,shape,values);}
   if(loaded){++vae_hits;vae_hit=true;}
   else{
    ++vae_misses;
    try{
     encode_reference_latent_dgl(local,prof,w,h,input,shape,values);
     {std::lock_guard<std::mutex> l(vae_mu);vae_cache_store(vae_key,shape,values);}
     ++vae_writes;loaded=true;
    }catch(const std::exception& e){++vae_errors;vae_error=e.what();loaded=false;}
   }
   if(loaded){
    auto latent=sd_tensor_create(SD_TENSOR_F32,shape.size(),shape.data(),values.data(),values.size()*sizeof(float));
    if(!latent){++vae_errors;vae_error="Invalid cached VAE latent tensor";}
    else{
     try{check(sd_opt_set_tensor(opt,"init_latent",latent));vae_used=true;vae_latent_sha=sha_memory(values.data(),values.size()*sizeof(float));}
     catch(const std::exception& e){++vae_errors;vae_error=e.what();}
     sd_tensor_free(latent);
    }
   }
   if(!vae_used)std::fprintf(stderr,"vae latent cache skipped: %s\n",vae_error.c_str());
  }
  auto memory_before_generate=hip_memory_sample();
  auto io_before_generate=process_io_and_mem_sample();
  const bool was_cold=generation_cold_load;
  generation_cold_load=false;
  generation_peak_vram_used=0;
  generation_peak_private_bytes=io_before_generate.value("private_bytes",uint64_t(0));
  generation_peak_rss_bytes=io_before_generate.value("working_set_bytes",uint64_t(0));
  generation_step_read_deltas=0;
  generation_last_read_bytes=io_before_generate.value("read_bytes",uint64_t(0));
  {std::lock_guard<std::mutex> l(step_io_mu);step_io_samples=json::array();}
  const auto gen_t0=std::chrono::steady_clock::now();
  auto status=video?sd_generate_video(local,opt,&res):sd_generate_image(local,opt,&res);
  const double gen_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-gen_t0).count();
  auto memory_after_generate=hip_memory_sample();
  auto io_after_generate=process_io_and_mem_sample();
  if(cancelled||status==SD_STATUS_CANCELLED)throw std::runtime_error("cancelled");
  check(status);
  check(sd_ctx_set_progress_callback(local,nullptr,nullptr,nullptr));
  size_t count=sd_result_get_image_count(res);if(!count)throw std::runtime_error("No output frames");
  auto first=sd_result_get_image(res,0);w=(int)sd_tensor_dim(first,1);h=(int)sd_tensor_dim(first,2);
  progress(id,"writing");
  auto unique=std::to_string(rd())+"-"+std::to_string(rd());
  auto final=root/(unique+(video?".avi":".png"));auto tmp=root/(unique+".partial");
  try {
   rdna2_writer::Pcm16Audio pcm;bool has_audio=false;uint64_t audio_samples=0;std::string audio_source="none";
   if(const sd_audio_t* audio=sd_result_get_audio(res)){
    if(!audio->data||audio->sample_rate<=0)throw std::runtime_error("Invalid audio result");
    if(sd_tensor_type(audio->data)!=SD_TENSOR_F32||sd_tensor_rank(audio->data)!=2)throw std::runtime_error("Unexpected audio tensor format");
    const int channels=(int)sd_tensor_dim(audio->data,0);const int64_t samples=sd_tensor_dim(audio->data,1);
    if(channels<1||channels>8||samples<=0)throw std::runtime_error("Invalid audio tensor dimensions");
    pcm=rdna2_writer::pcm16_from_f32((const float*)sd_tensor_data(audio->data),(size_t)samples,channels,(int)audio->sample_rate);
    has_audio=true;audio_samples=(uint64_t)samples;audio_source="model";
   } else if(video && have_fallback_driving_pcm) {
    pcm=fallback_driving_pcm;has_audio=true;audio_samples=(uint64_t)pcm.samples.size();audio_source="ref_audio_mux";
   }
   if(video){fps=sd_result_get_fps(res);if(fps<=0)throw std::runtime_error("Invalid video FPS");if(w<=0||h<=0)throw std::runtime_error("Invalid video dimensions");uint64_t stride=(uint64_t(w)*3+3)&~3ull;uint64_t frame_bytes=stride*uint64_t(h);if(count>(UINT32_MAX-4096)/(frame_bytes+24))throw std::runtime_error("AVI exceeds container limit");avi(tmp,res,w,h,fps,count,has_audio?&pcm:nullptr);}
   else {if(count!=1||sd_tensor_dim(first,0)!=3)throw std::runtime_error("Unexpected image format");std::ofstream png(tmp,std::ios::binary);if(!png||!stbi_write_png_to_func(png_write,&png,w,h,3,sd_tensor_data(first),w*3))throw std::runtime_error("PNG write failed");png.close();if(!png)throw std::runtime_error("PNG write failed");}
   auto hash=sha(tmp);if(cancelled)throw std::runtime_error("cancelled");

   json settings=p;settings.erase("output_root");settings.erase("checkpoint_path");settings.erase("resume_checkpoint");settings.erase("checkpoint_every");settings["cache"]=cache_obj;settings["width"]=w;settings["height"]=h;settings["steps"]=steps;settings["sampler"]=p.value("sampler",std::string("auto"));settings["scheduler"]=p.value("scheduler",std::string("auto"));settings["guidance"]=p.value("guidance",7.0);if(video){settings["fps"]=fps;settings["video_frames"]=frames;settings["latent_interp_2x"]=latent_interp_2x;settings["latent_interp_alpha"]=latent_interp_alpha;settings["latent_interp_mode"]=latent_interp_mode;settings["interp_flow_scale"]=interp_flow_scale;settings["interp_rife_weights"]=interp_rife_weights;}settings["seed"]=seed;settings["explicit_seed"]=explicit_seed;settings["profile"]=prof;settings["backend"]="hip";settings["architecture"]="gfx1030";settings["worker_version"]="1";wchar_t exe[MAX_PATH];DWORD n=GetModuleFileNameW(nullptr,exe,MAX_PATH);(void)exe;(void)n;settings["worker_sha256"]=identity.at("worker_sha256");const char* info=sd_result_get_generation_info(res,0);if(info)settings["generation_info"]=info;settings["sd_commit"]="d38b39e93e556918208dbebd7c749d957ade1ed8";
   settings["component_sha256"]=identity.at("components");settings["backend_identity"]=identity.at("runtime_sha256");settings["placement"]=identity.at("placement");
   if(video)settings["model_version"]=identity.value("model_version",std::string());
   if(checkpoint_enabled||resume_used)settings["checkpoint"]={{"enabled",checkpoint_enabled},{"resumed",resume_used},{"resumed_from_step",resumed_from_step>=0?json(resumed_from_step):json(nullptr)}};
   settings["vae_cache"]={{"eligible",vae_eligible},{"used",vae_used},{"hit",vae_hit},{"key",vae_key.empty()?json(nullptr):json(vae_key)},{"latent_sha256",vae_latent_sha.empty()?json(nullptr):json(vae_latent_sha)},{"error",vae_error.empty()?json(nullptr):json(vae_error)}};
   if(p.contains("reference_image"))settings["reference_sha256"]=reference_sha;
   if(p.contains("ref_audio"))settings["ref_audio_sha256"]=ref_audio_sha;
   if(video)settings["audio"]=has_audio?json{{"codec","pcm_s16le"},{"source",audio_source},{"sample_rate",pcm.sample_rate},{"channels",pcm.channels},{"samples",audio_samples},{"embedded",true}}:json(nullptr);
   const uint64_t read_delta=io_after_generate.value("read_bytes",uint64_t(0))>=io_before_generate.value("read_bytes",uint64_t(0))?io_after_generate.value("read_bytes",uint64_t(0))-io_before_generate.value("read_bytes",uint64_t(0)):uint64_t(0);
   const uint64_t ops_delta=io_after_generate.value("read_ops",uint64_t(0))>=io_before_generate.value("read_ops",uint64_t(0))?io_after_generate.value("read_ops",uint64_t(0))-io_before_generate.value("read_ops",uint64_t(0)):uint64_t(0);
   json steps_copy;{std::lock_guard<std::mutex> l(step_io_mu);steps_copy=step_io_samples;}
   json streaming_telemetry={
    {"cold_load",was_cold},
    {"generate_seconds",gen_seconds},
    {"read_bytes_delta",read_delta},
    {"read_ops_delta",ops_delta},
    {"step_read_delta_count",uint64_t(generation_step_read_deltas.load())},
    {"peak_vram_used_bytes",uint64_t(generation_peak_vram_used.load())},
    {"peak_private_bytes",uint64_t(generation_peak_private_bytes.load())},
    {"peak_working_set_bytes",uint64_t(generation_peak_rss_bytes.load())},
    {"before",io_before_generate},
    {"after",io_after_generate},
    {"step_io_samples",steps_copy},
    {"load_telemetry",identity.value("load_telemetry",json::object())}
   };
   settings["streaming_telemetry"]=streaming_telemetry;
   if(const char* h=std::getenv("BEELLAMA_MEDIA_TEST_HOLD_WRITE_MS");h&&*h){const int ms=std::atoi(h);if(ms>0)Sleep(DWORD(ms));}
   {
    bool moved = false;
    DWORD last_err = 0;
    for (int attempt = 0; attempt < 20; ++attempt) {
     if (MoveFileExW(tmp.c_str(), final.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
      moved = true;
      break;
     }
     last_err = GetLastError();
     if (last_err != ERROR_SHARING_VIOLATION && last_err != ERROR_LOCK_VIOLATION && last_err != ERROR_ACCESS_DENIED) {
      break;
     }
     Sleep(50);
    }
    if (!moved) {
     DeleteFileW(tmp.c_str());
     throw std::system_error(int(last_err), std::system_category(), "rename " + utf8(tmp) + " -> " + utf8(final));
    }
   }
   if(checkpoint_enabled){std::error_code ec;fs::remove(fs::u8path(checkpoint_path),ec);}
   if(resume_used&&resume_checkpoint!=checkpoint_path){std::error_code ec;fs::remove(fs::u8path(resume_checkpoint),ec);}
   json artifact={{"path",utf8(final)},{"mime",video?"video/x-msvideo":"image/png"},{"sha256",hash},{"width",w},{"height",h},{"frames",count},{"seed",seed},{"settings",settings}};
   json metrics={{"hip_memory_before_generate",memory_before_generate},
                 {"hip_memory_after_generate",memory_after_generate},
                 {"peak_vram_used_bytes",uint64_t(generation_peak_vram_used.load())},
                 {"streaming_telemetry",streaming_telemetry}};
   result(id,true,json::array({artifact}),std::move(metrics));
  } catch(...) {std::error_code ec;fs::remove(tmp,ec);throw;}
 } catch(...) {sd_ctx_set_progress_callback(local,nullptr,nullptr,nullptr);sd_result_free(res);sd_tensor_free(input);sd_tensor_free(ref_audio_tensor);sd_opt_free(opt);throw;}
 sd_result_free(res);sd_tensor_free(input);sd_tensor_free(ref_audio_tensor);sd_opt_free(opt);
}
static void start(const std::string& id,const std::string& cmd,const json& p) {
 if(busy.exchange(true)){fail(id,"busy","Worker is busy");return;}
 if(task.joinable())task.join();
 cancelled=false;
 {std::lock_guard<std::mutex> l(state_mu);job=id;stage=cmd=="load_model"?"loading":"sampling";}
 task=std::thread([id,cmd,p]{
  defer_result=true;pending_result=nullptr;
  try {
   if(cmd=="load_model"){load(id,p.at("profile"));result(id,true);}
   else if(cmd=="unload_model"){std::lock_guard<std::mutex> l(state_mu);sd_ctx_free(ctx);ctx=nullptr;profile=nullptr;model_identity=nullptr;result(id,true);}
   else generate(id,p,cmd=="generate_video");
  }catch(const std::exception& e){fail(id,cancelled?"cancelled":"operation_failed",e.what());}catch(...){fail(id,"operation_failed","Unknown error");}
  {std::lock_guard<std::mutex> l(state_mu);job.clear();stage="idle";busy=false;}
  defer_result=false;if(!pending_result.is_null())emit(pending_result);
 });
}
int main(){
 WorkerLease lease;std::string lease_err;
 if(!lease.acquire(lease_err)){std::fprintf(stderr,"rdna2-media-worker: %s\n",lease_err.c_str());return 2;}
#ifdef RDNA2_RAM_PROBE_ENABLED
 if(const char* probe=std::getenv("RDNA2_RAM_PROBE");probe&&*probe){
  try{
   auto lim=resolve_ram_limits();
   if(!lim.ceiling){std::fprintf(stderr,"RDNA2_RAM_PROBE refused: no RAM ceiling configured (env LLAMA_RAM_CEILING_BYTES unset and no settings.json limits.MaxSystemRamBytes found)\n");return 3;}
   std::printf("{\"ceiling\":%llu,\"floor_bytes\":%llu,\"source\":\"%s\"}\n",(unsigned long long)lim.ceiling,(unsigned long long)lim.floor_bytes,lim.source.c_str());
   return 0;
  }catch(const std::exception& e){std::fprintf(stderr,"RDNA2_RAM_PROBE refused: %s\n",e.what());return 3;}
 }
#endif
 _setmode(_fileno(stdin),_O_BINARY);_setmode(_fileno(stdout),_O_BINARY);
 sd_set_log_callback(log_cb,nullptr,false);
 std::string line;
 while(std::getline(std::cin,line)){
  std::string id;
  try {
   auto j=json::parse(line);id=j.at("id").get<std::string>();if(j.at("protocol")!=1)throw std::runtime_error("Unsupported protocol");
   auto cmd=j.at("command").get<std::string>();auto p=j.value("params",json::object());
   if(cmd=="health"){const json* trusted=trusted_identities(p);result(id,true,json::array(),{{"protocol",1},{"backend","hip"},{"architecture","gfx1030"},{"sd_commit","d38b39e93e556918208dbebd7c749d957ade1ed8"},{"qualified_image",false},{"qualified_video",false},{"fingerprint",p.value("probe_device",true)?hardware_fingerprint(trusted):json{{"available",false},{"error","device probe disabled"}}},{"commands",{"health","status","load_model","unload_model","generate_image","generate_video","cancel","shutdown"}}});}
   else if(cmd=="status"){std::lock_guard<std::mutex> l(state_mu);json vae_cache={{"mode","disabled"},{"hits",uint64_t(vae_hits.load())},{"misses",uint64_t(vae_misses.load())},{"writes",uint64_t(vae_writes.load())},{"errors",uint64_t(vae_errors.load())}};{std::lock_guard<std::mutex> v(vae_mu);if(vae_persistent){vae_cache["mode"]="persistent";vae_cache["dir"]=utf8(vae_dir);}}result(id,true,json::array(),{{"profile",profile},{"current_job",job.empty()?json(nullptr):json(job)},{"stage",stage},{"resident",ctx!=nullptr},{"hip_memory",hip_memory_sample()},{"process_io_mem",process_io_and_mem_sample()},{"cache",{{"hits",rdna2_store::counters().hits},{"misses",rdna2_store::counters().misses},{"writes",rdna2_store::counters().writes},{"errors",rdna2_store::counters().errors},{"memory_hits",rdna2_store::counters().memory_hits},{"memory_misses",rdna2_store::counters().memory_misses},{"last_error",rdna2_store::last_error()},{"mode",profile.is_object()?profile.value("cache_mode",std::string("disabled")):"disabled"}}},{"vae_cache",vae_cache}});}
   else if(cmd=="cancel"){std::lock_guard<std::mutex> l(state_mu);bool match=busy&&job==p.value("target_id",std::string());if(match){cancelled=true;if(ctx)sd_cancel_generation(ctx,SD_CANCEL_ALL);}result(id,true,json::array(),{{"cancelled",match}});}
   else if(cmd=="shutdown"){
    {std::lock_guard<std::mutex> l(state_mu);if(busy){cancelled=true;if(ctx)sd_cancel_generation(ctx,SD_CANCEL_ALL);}}
    if(task.joinable())task.join();sd_ctx_free(ctx);ctx=nullptr;result(id,true);return 0;
   }
   else if(cmd=="unload_model"&&busy&&p.value("cancel",false)){ {std::lock_guard<std::mutex> l(state_mu);cancelled=true;if(ctx)sd_cancel_generation(ctx,SD_CANCEL_ALL);} if(task.joinable())task.join();start(id,cmd,p); }
   else if(cmd=="load_model"||cmd=="unload_model"||cmd=="generate_image"||cmd=="generate_video")start(id,cmd,p);
   else fail(id,"unknown_command","Unknown command");
  }catch(const std::exception& e){fail(id,"invalid_request",e.what());}
 }
 {std::lock_guard<std::mutex> l(state_mu);if(busy){cancelled=true;if(ctx)sd_cancel_generation(ctx,SD_CANCEL_ALL);}}
 if(task.joinable())task.join();sd_ctx_free(ctx);return 0;
}
