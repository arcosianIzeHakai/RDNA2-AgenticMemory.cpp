#include "../../tools/server/server-auto-ssd.h"
#include <iostream>
int main() {
 using namespace server_auto_ssd;
 unsigned count=0;
 auto check=[&](bool pass){++count;if(!pass)throw std::runtime_error("cap boundary failure");};
 check(max_file_limit==80000000000ull);
 check(max_file_limit>0xffffffffull);
 check(!admit(0,UINT64_MAX));
 check(admit(max_file_limit,stream_workspace+ram_reserve));
 check(!admit(max_file_limit,stream_workspace+ram_reserve-1));
 check(admit(max_file_limit,2304ull*1024*1024)); // 2.25 GiB free RAM: cache remains eligible.
 check(!admit(max_file_limit+1,UINT64_MAX));
 check(admit(805306368ull,stream_workspace+ram_reserve));
 check(admit(5000000000ull,stream_workspace+ram_reserve));
 check(admit(max_file_limit,6ull*1024*1024*1024));
 check(admit(max_file_limit,stream_workspace+ram_reserve,process_ram_limit-stream_workspace));
 check(!admit(max_file_limit,stream_workspace+ram_reserve,process_ram_limit-stream_workspace+1));
 check(!admit(max_file_limit,UINT64_MAX,UINT64_MAX));
 check(uncached_tokens(100000,28704)==71296);
 check(uncached_tokens(200000,28704)==171296);
 check(uncached_tokens(100000,0)==100000);
 check(uncached_tokens(200000,0)==200000);
 check(!exact_prefix(100000,100000,100000));
 check(exact_prefix(200000,100000,100000));
 check(saved_size_matches(max_file_limit,max_file_limit,max_file_limit));
 check(!saved_size_matches(max_file_limit+1,max_file_limit+1,max_file_limit+1));
 check(!saved_size_matches(max_file_limit,max_file_limit-1,max_file_limit));
 check(!saved_size_matches(max_file_limit,max_file_limit,max_file_limit-1));
 check(post_save_admit(ram_reserve));
 check(!post_save_admit(ram_reserve-1));
 std::cout<<count<<" CPU cap/RAM boundary checks passed\n";
}
