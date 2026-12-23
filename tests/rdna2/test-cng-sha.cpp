#include "server-auto-ssd.h"
#include <iostream>
using namespace server_auto_ssd;
static unsigned checked=0;
#define CHECK(x) do { ++checked;if(!(x))throw std::runtime_error("check failed: " #x); }while(false)
static double seconds(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
int main(int argc,char **argv) {
 try {
  if(argc!=3)throw std::runtime_error("expected writable fixture directory and read-only 250 MB to 1 GB input file");
  const auto scratch=fs::u8path(argv[1]);fs::create_directories(scratch);
  const auto fixture=scratch/"bounded-hash-fixture.bin";
  {std::ofstream stream(fixture,std::ios::binary|std::ios::trunc);}
  std::string accelerated;
  CHECK(sha_file_cng(fixture,UINT64_MAX,accelerated));
  CHECK(accelerated=="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  CHECK(accelerated==sha_file_legacy(fixture));CHECK(accelerated==sha_file(fixture));
  {std::ofstream stream(fixture,std::ios::binary|std::ios::trunc);stream<<"abc";}
  CHECK(sha_file_cng(fixture,UINT64_MAX,accelerated));
  CHECK(accelerated=="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  CHECK(accelerated==sha_file_legacy(fixture));CHECK(accelerated==sha_file(fixture));
  {std::ofstream stream(fixture,std::ios::binary|std::ios::trunc);for(size_t i=0;i<2*65536+17;++i)stream.put(char((i*131+17)%251));}
  for(const auto limit:{uint64_t(0),uint64_t(1),uint64_t(65535),uint64_t(65536),uint64_t(65537),uint64_t(131072),uint64_t(131089),UINT64_MAX}) {
   CHECK(sha_file_cng(fixture,limit,accelerated));
   CHECK(accelerated==sha_file_legacy(fixture,limit));CHECK(accelerated==sha_file(fixture,limit));
  }
  bool native_short=false,legacy_short=false;
  try{sha_file_cng(fixture,131090,accelerated);}catch(const std::exception &){native_short=true;}
  try{sha_file_legacy(fixture,131090);}catch(const std::exception &){legacy_short=true;}
  CHECK(native_short);CHECK(legacy_short);
  const auto actual=fs::u8path(argv[2]);CHECK(fs::is_regular_file(actual));
  const auto bytes=fs::file_size(actual);CHECK(bytes>250000000 && bytes<1000000000);
  const auto old_start=seconds();const auto legacy=sha_file_legacy(actual);const auto old_seconds=seconds()-old_start;
  const auto new_start=seconds();CHECK(sha_file_cng(actual,UINT64_MAX,accelerated));const auto native_seconds=seconds()-new_start;
  CHECK(accelerated==legacy);
  std::cout<<checked<<" CNG/legacy digest checks passed; bounded64KiB I/O; no model/server calls\n";
  std::cout<<"{\"snapshot_bytes\":"<<bytes<<",\"legacy_sha256_seconds\":"<<old_seconds<<",\"CNG_sha256_seconds\":"<<native_seconds<<",\"hash_speedup\":"<<old_seconds/native_seconds<<",\"sha256\":\""<<legacy<<"\"}\n";
  return 0;
 }catch(const std::exception &error){std::cerr<<"FAIL after "<<checked<<": "<<error.what()<<"\n";return 1;}
}
