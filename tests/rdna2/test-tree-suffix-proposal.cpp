#include "../../common/speculative-tree-proposal.h"

#include <cstdio>
#include <cstdlib>

static void require(bool ok, const char * why) {
    if (!ok) { std::fprintf(stderr, "%s\n", why); std::exit(1); }
}
static size_t leaves(const std::vector<common_draft_tree_node> & tree) {
    size_t count = 0;
    for (size_t i = 0; i < tree.size(); ++i) {
        bool child = false;
        for (size_t j = 0; j < tree.size(); ++j) {
            require(tree[j].parent >= -1 && tree[j].parent < int(j), "bad topology");
            child |= tree[j].parent == int(i);
        }
        count += !child;
    }
    return count;
}
int main() {
    const std::vector<llama_token> primary{10, 11, 12};
    const std::vector<llama_token> prompt{
        1,2,3,4,20,21,22,90, 1,2,3,4,10,11,13,91, 1,2,3};
    std::vector<common_draft_tree_node> tree;
    std::string error;
    auto build = [&](size_t rows, size_t paths, const common_draft_tree_suffix_limits & limits = {}) {
        return common_draft_tree_from_live_suffix(primary, prompt, 4, 100, rows, paths, tree, error, limits);
    };
    require(build(16, 3), "suffix proposal failed");
    require(tree.size() == 7 && leaves(tree) == 3, "multi-token alternatives missing");
    for (size_t i = 0; i < primary.size(); ++i)
        require(tree[i].token == primary[i] && tree[i].parent == int(i)-1, "primary changed");
    require(tree[3].token == 13 && tree[3].parent == 1, "shared prefix duplicated");
    require(tree[4].token == 20 && tree[5].token == 21 && tree[6].token == 22 &&
            tree[5].parent == 4 && tree[6].parent == 5, "exact continuation lost");
    require(build(16, 2) && leaves(tree) == 2 && tree.size() == 4, "leaf cap ignored");
    require(build(5, 3) && tree.size() == 5 && leaves(tree) == 3, "row cap ignored");
    require(build(3, 3) && tree.size() == 3 && leaves(tree) == 1, "full primary row budget failed");
    require(!build(2, 3) && tree.empty(), "primary truncated");
    common_draft_tree_suffix_limits limits;
    limits.history_tokens = 3;
    require(build(16, 3, limits) && tree.size() == 3, "history bound crossed");
    limits = {}; limits.token_comparisons = 0;
    require(build(16, 3, limits) && tree.size() == 3, "work cap ignored");
    limits = {}; limits.match_tokens = 33;
    require(!build(16, 3, limits), "hard work ceiling ignored");
    require(!common_draft_tree_from_live_suffix(primary,prompt,-1,100,16,3,tree,error), "bad anchor accepted");
    require(common_draft_tree_from_live_suffix(primary,{},4,100,16,3,tree,error) && tree.size()==3,
            "empty history did not retain primary");
    auto invalid = prompt;
    invalid[12] = 100;
    require(common_draft_tree_from_live_suffix(primary,invalid,4,100,16,3,tree,error) &&
            leaves(tree)==2 && tree.size()==6, "invalid historical continuation admitted");
    auto repeated = prompt;
    repeated.insert(repeated.end()-3,{1,2,3,4,20,21,22,90});
    require(common_draft_tree_from_live_suffix(primary,repeated,4,100,16,32,tree,error) && leaves(tree)==3,
            "duplicate occurrences created duplicate paths");
    // Check each emitted alternative independently against the input history.
    for (size_t leaf=0; leaf<tree.size(); ++leaf) {
        bool child=false;
        for (const auto & n:tree) child|=n.parent==int(leaf);
        if (child) continue;
        std::vector<llama_token> path;
        for(int n=int(leaf); n>=0; n=tree[size_t(n)].parent) path.push_back(tree[size_t(n)].token);
        std::reverse(path.begin(),path.end());
        if(path==primary) continue;
        bool exact=false;
        for(size_t start=4;start+path.size()<=repeated.size();++start)
            if(repeated[start-4]==1 && repeated[start-3]==2 && repeated[start-2]==3 && repeated[start-1]==4 &&
                    std::equal(path.begin(),path.end(),repeated.begin()+start)) exact=true;
        require(exact,"alternative is not an exact witnessed continuation");
    }
    std::puts("tree suffix proposal: exact multi-token paths, prefix sharing, primary and work budgets passed");
}
