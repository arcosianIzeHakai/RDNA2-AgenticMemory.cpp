// CPU/storage-only diagnostic: fresh file vs initialized overwrite, no hash/engine.
#include "llama-storage-workspace.h"
#define NOMINMAX
#include <windows.h>
#include <bcrypt.h>
#include "nlohmann/json.hpp"
#include <array>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <stdexcept>
#include <vector>
namespace fs=std::filesystem;using json=nlohmann::json;using clock_type=std::chrono::steady_clock;
static double ms(clock_type::time_point start){return std::chrono::duration<double,std::milli>(clock_type::now()-start).count();}
static void require(bool ok,const char*message){if(!ok)throw std::runtime_error(std::string(message)+" win32="+std::to_string(GetLastError()));}
struct handle{HANDLE h=INVALID_HANDLE_VALUE;~handle(){if(h!=INVALID_HANDLE_VALUE && h)CloseHandle(h);}};
int main(int argc,char**argv){
    json result={{"scope","Independent raw finite first-touch versus initialized-overwrite diagnostic; no hash/engine; not95percent acceptance"}};fs::path root;
    try{
        require(argc==2 || argc==3,"fresh D fixture and optional block bytes required");root=fs::absolute(fs::u8path(argv[1]));require(root.root_name()==L"D:" && !fs::exists(root),"fresh D fixture required");require(fs::create_directories(root),"fixture create failed");
        std::vector<std::unique_ptr<handle>>pins;const auto text=root.wstring();
        for(size_t end=3;end<=text.size();){auto pin=std::make_unique<handle>();pin->h=CreateFileW(text.substr(0,end).c_str(),FILE_READ_ATTRIBUTES,FILE_SHARE_READ|FILE_SHARE_WRITE,nullptr,OPEN_EXISTING,FILE_FLAG_BACKUP_SEMANTICS|FILE_FLAG_OPEN_REPARSE_POINT,nullptr);
            FILE_ATTRIBUTE_TAG_INFO tag={};require(pin->h!=INVALID_HANDLE_VALUE && GetFileInformationByHandleEx(pin->h,FileAttributeTagInfo,&tag,sizeof(tag)) && !(tag.FileAttributes&FILE_ATTRIBUTE_REPARSE_POINT),"fixture ancestor pin failed");pins.push_back(std::move(pin));if(end==text.size())break;const auto next=text.find(L'\\',end+1);end=next==std::wstring::npos?text.size():next;}
        const DWORD block=argc==3?DWORD(std::stoul(argv[2])):1048576;constexpr size_t qd=8;constexpr uint64_t bytes=104865792;
        require(block>=65536 && block<=4194304 && !(block&(block-1)),"bounded aligned raw block required");
        auto ticket=llama_storage::shared_workspace().try_acquire(block*qd+65536);require(bool(ticket),"raw diagnostic workspace refused");
        auto*data=static_cast<unsigned char*>(VirtualAlloc(nullptr,block*qd,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE));require(data!=nullptr,"aligned buffers refused");
        struct release{unsigned char*p;~release(){VirtualFree(p,0,MEM_RELEASE);}}release_data{data};
        require(BCryptGenRandom(nullptr,data,block*qd,BCRYPT_USE_SYSTEM_PREFERRED_RNG)>=0,"source initialization failed");
        const auto start=clock_type::now();handle file;file.h=CreateFileW((root/"owned-raw.bin").c_str(),GENERIC_WRITE|FILE_READ_ATTRIBUTES,0,nullptr,CREATE_NEW,FILE_FLAG_NO_BUFFERING|FILE_FLAG_OVERLAPPED|FILE_FLAG_SEQUENTIAL_SCAN|FILE_FLAG_OPEN_REPARSE_POINT,nullptr);require(file.h!=INVALID_HANDLE_VALUE,"raw file CREATE_NEW failed");
        handle port;port.h=CreateIoCompletionPort(file.h,nullptr,1,1);require(port.h!=nullptr,"raw IOCP create failed");
        struct request{OVERLAPPED ov={};DWORD count=0;bool active=false;};std::array<request,qd>requests={};
        result["geometry"]={{"physical_bytes",bytes},{"block_bytes",block},{"queue_depth",qd},{"mode","unbuffered"},{"final_flush",true},{"source_initialization_outside_timer",true}};
        result["passes"]=json::array();
        for(unsigned pass=0;pass<2;++pass){const auto transfer_start=clock_type::now();uint64_t next=0,completed_bytes=0,count=0;size_t pending=0,peak=0;double submit_ms=0,wait_ms=0;
            try{while(next<bytes || pending){for(size_t i=0;i<qd && next<bytes;++i)if(!requests[i].active){auto&r=requests[i];r.ov={};r.ov.Offset=DWORD(next);r.ov.OffsetHigh=DWORD(next>>32);r.count=DWORD(std::min<uint64_t>(block,bytes-next));
                    const auto call=clock_type::now();DWORD immediate=0;const BOOL ok=WriteFile(file.h,data+i*block,r.count,&immediate,&r.ov);submit_ms+=ms(call);require(ok || GetLastError()==ERROR_IO_PENDING,"raw write submission failed");r.active=true;++pending;peak=std::max(peak,pending);++count;next+=r.count;}
                DWORD done_bytes=0;ULONG_PTR key=0;OVERLAPPED*ov=nullptr;const auto wait=clock_type::now();const BOOL ok=GetQueuedCompletionStatus(port.h,&done_bytes,&key,&ov,20000);wait_ms+=ms(wait);
                require(ov && key==1,"raw IOCP timeout or unexpected completion");auto found=std::find_if(requests.begin(),requests.end(),[&](const request&r){return &r.ov==ov;});require(found!=requests.end() && found->active,"raw completion identity mismatch");found->active=false;--pending;require(ok && done_bytes==found->count,"raw short/failed write");completed_bytes+=done_bytes;
            }}catch(...){CancelIoEx(file.h,nullptr);while(pending){DWORD n;ULONG_PTR key;OVERLAPPED*ov=nullptr;GetQueuedCompletionStatus(port.h,&n,&key,&ov,INFINITE);if(ov){auto found=std::find_if(requests.begin(),requests.end(),[&](const request&r){return &r.ov==ov;});if(found!=requests.end() && found->active){found->active=false;--pending;}}}throw;}
            const auto flush_start=clock_type::now();require(FlushFileBuffers(file.h)!=FALSE,"raw durable flush failed");const double flush_ms=ms(flush_start),transfer_ms=ms(transfer_start),total_ms=pass?transfer_ms:ms(start);
            result["passes"].push_back({{"kind",pass?"initialized_overwrite_same_handle":"fresh_CREATE_NEW_first_touch"},{"includes_creation_and_port_setup",pass==0},{"actual_bytes",completed_bytes},{"requests",count},{"peak_outstanding",peak},{"submit_api_ms",submit_ms},{"completion_wait_ms",wait_ms},{"flush_ms",flush_ms},{"transfer_ms",transfer_ms},{"total_ms",total_ms},{"MBps",double(bytes)/1000/total_ms}});
        }
        result["completed"]=true;{std::ofstream out(root/"results.json",std::ios::binary);out<<result.dump(2)<<'\n';}std::cout<<result.dump(2)<<'\n';return 0;
    }catch(const std::exception&error){result["completed"]=false;result["error"]=error.what();if(!root.empty() && fs::is_directory(root)){std::ofstream out(root/"results.json",std::ios::binary);out<<result.dump(2)<<'\n';}std::cerr<<error.what()<<'\n';return 1;}
}
