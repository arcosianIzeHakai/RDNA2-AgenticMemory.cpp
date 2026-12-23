#include "../../tools/server/server-auto-ssd.h"
#include <iostream>
#include <stdexcept>
int main() {
 using namespace server_auto_ssd;
 unsigned checks=0;
 auto check=[&](bool value){++checks;if(!value)throw std::runtime_error("warm SSD restore regression");};
 // A title leaves 183 warm tokens but only two causal tokens match the real chat.
 check(can_restore(true,false,false,false,false,183,183,0));
 check(can_restore(true,true,true,true,false,183,0,0));
 check(prefer_restore(36604,2,36625));
 check(uncached_tokens(36625,36604)==21);
 // Cold restore and a larger exact recurrent checkpoint remain eligible.
 check(can_restore(true,false,false,false,false,0,0,0));
 check(prefer_restore(34310,0,36607));
 check(exact_prefix(36607,36604,36604));
 check(!exact_prefix(36607,36604,36603));
 // Never replace an equally good or better live prefix.
 check(!prefer_restore(36604,36604,36625));
 check(!prefer_restore(36604,36620,36625));
 check(!prefer_restore(34310,36604,36625));
 // All request-lifecycle guards remain enforced.
 check(!can_restore(false,false,false,false,false,183,0,0));
 check(!can_restore(true,true,false,true,false,183,0,0));
 check(!can_restore(true,true,true,false,false,183,0,0));
 check(!can_restore(true,true,true,true,true,183,0,0));
 check(!can_restore(true,false,false,false,true,183,0,0));
 check(!can_restore(true,true,true,true,false,183,1,0));
 check(!can_restore(true,true,true,true,false,183,0,1));
 check(!can_restore(true,false,false,false,false,183,0,1));
 // Invalid/equal-length complete prompts cannot restore without a decode token.
 check(!prefer_restore(0,0,36625));
 check(!prefer_restore(36625,0,36625));
 check(!prefer_restore(36626,0,36625));
 check(!prefer_restore(1,0,0));
 check(!prefer_restore(1,0,1));
 check(!prefer_restore(max_prefix_count+1,0,max_prefix_count+2));
 check(prefer_restore(max_prefix_count,0,max_prefix_count+1));
 // Dense edits use the safe aligned causal prefix; hybrids retain whole snapshots.
 check(prefer_restore(safe_lcp_keep(34319,37000,32,true),2,37000));
 check(!prefer_restore(safe_lcp_keep(34319,37000,32,false),2,37000));
 std::cout<<checks<<" warm SSD admission/preference checks passed\n";
}
