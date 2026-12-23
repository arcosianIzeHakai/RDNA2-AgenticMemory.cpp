#include "server-output-origin-tags.h"
#include "hash/hash.h"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>

namespace server_output_origin_tags {
namespace {
std::string sha(const std::string & s) { return hash_sha256_hex(s.data(),s.size()); }
bool boundary(const std::string & s,size_t p) { return p==s.size() || (static_cast<unsigned char>(s[p])&0xc0)!=0x80; }
void utf8(const std::string & s) {
    for(size_t p=0;p<s.size();) {
        const auto c=static_cast<unsigned char>(s[p]);size_t n=0;
        if(c<0x80)n=1;
        else if(c>=0xc2 && c<=0xdf)n=2;
        else if(c>=0xe0 && c<=0xef)n=3;
        else if(c>=0xf0 && c<=0xf4)n=4;
        if(!n || n>s.size()-p)throw std::runtime_error("invalid UTF-8");
        for(size_t j=1;j<n;++j)if((static_cast<unsigned char>(s[p+j])&0xc0)!=0x80)throw std::runtime_error("invalid UTF-8 continuation");
        if(n>=3) {
            const auto d=static_cast<unsigned char>(s[p+1]);
            if((c==0xe0 && d<0xa0) || (c==0xed && d>=0xa0) || (c==0xf0 && d<0x90) || (c==0xf4 && d>=0x90))
                throw std::runtime_error("noncanonical UTF-8");
        }
        p+=n;
    }
}
struct admitted { source_field ref;std::string text,payload_hash,text_hash; };
struct location { int field=-1;size_t offset=0; };
struct suffix_index {
    static constexpr size_t absent=std::numeric_limits<size_t>::max();
    struct state { int length=0,link=-1,first=-1;size_t earliest=absent; };
    struct edge { uint32_t symbol;int target,next; };
    std::vector<state> states{state{}};
    std::vector<edge> links;
    std::unordered_map<uint64_t,int> lookup;
    std::vector<location> positions;
    size_t work=0,max_work;
    const std::function<bool()> & cancelled;
    int last=0;
    explicit suffix_index(size_t size,size_t budget,const std::function<bool()> & stop):max_work(budget),cancelled(stop) {
        states.reserve(size*2+1);links.reserve(size*3+1);lookup.reserve(size*3+1);positions.reserve(size);
    }
    void tick() {
        if(cancelled && cancelled())throw std::runtime_error("derived tagging cancelled");
        if(++work>max_work)throw std::runtime_error("exact tagger work budget exceeded");
    }
    int find(int from,uint32_t symbol) {
        tick();const auto it=lookup.find((uint64_t(uint32_t(from))<<32)|symbol);
        return it==lookup.end()?-1:it->second;
    }
    void set(int from,uint32_t symbol,int target) {
        int at=find(from,symbol);
        if(at>=0) {links[size_t(at)].target=target;return;}
        const int index=int(links.size());
        links.push_back({symbol,target,states[size_t(from)].first});states[size_t(from)].first=index;
        lookup.emplace((uint64_t(uint32_t(from))<<32)|symbol,index);
    }
    void append(uint32_t symbol,location where) {
        tick();const size_t position=positions.size();positions.push_back(where);
        const int cur=int(states.size());state fresh;fresh.length=states[size_t(last)].length+1;
        if(where.field>=0)fresh.earliest=position;
        states.push_back(fresh);int p=last;
        while(p>=0 && find(p,symbol)<0) {set(p,symbol,cur);p=states[size_t(p)].link;}
        if(p<0)states[size_t(cur)].link=0;
        else {
            const int q=links[size_t(find(p,symbol))].target;
            if(states[size_t(p)].length+1==states[size_t(q)].length)states[size_t(cur)].link=q;
            else {
                const int clone=int(states.size());state copied;
                copied.length=states[size_t(p)].length+1;copied.link=states[size_t(q)].link;states.push_back(copied);
                for(int at=states[size_t(q)].first;at>=0;at=links[size_t(at)].next) {
                    const auto current=links[size_t(at)];set(clone,current.symbol,current.target);
                }
                while(p>=0) {
                    const int at=find(p,symbol);
                    if(at<0 || links[size_t(at)].target!=q)break;
                    links[size_t(at)].target=clone;p=states[size_t(p)].link;
                }
                states[size_t(q)].link=states[size_t(cur)].link=clone;
            }
        }
        last=cur;
    }
    void finish() {
        std::vector<size_t> count(positions.size()+1),order(states.size());
        for(const auto & s:states)++count[size_t(s.length)];
        for(size_t i=1;i<count.size();++i)count[i]+=count[i-1];
        for(size_t i=states.size();i-->0;)order[--count[size_t(states[i].length)]]=i;
        for(size_t i=order.size();i-->1;) {
            tick();const size_t at=order[i];const int parent=states[at].link;
            if(parent>=0)states[size_t(parent)].earliest=std::min(states[size_t(parent)].earliest,states[at].earliest);
        }
    }
};
}

server_memory_archive::json result::to_json() const {
    using json=server_memory_archive::json;json tagged=json::array();
    for(const auto & s:spans) {
        json item={{"output_byte_offset",s.output_byte_offset},{"byte_length",s.byte_length},
            {"kind",s.verified_verbatim_match?"verified_verbatim_match":"generated_unmatched"}};
        if(s.verified_verbatim_match) {
            item["source"]={{"source_id",s.source_id},{"json_pointer",s.json_pointer},{"source_byte_offset",s.source_byte_offset},
                {"byte_length",s.byte_length},{"payload_sha256",s.source_payload_sha256},{"text_sha256",s.source_text_sha256},
                {"offset_domain",s.tool_result_view?"decoded_tool_result_utf8":"decoded_scalar_utf8"}};
        }
        tagged.push_back(item);
    }
    return {{"schema","output_origin_tags_v1"},{"output_sha256",output_sha256},{"output_bytes",output_bytes},
        {"scope",{{"profile_id",profile_id},{"conversation_id",conversation_id},{"branch_id",branch_id}}},
        {"source_set_sha256",source_set_sha256},{"archive_revision_sha256",archive_revision_sha256},
        {"min_match_bytes",min_match_bytes},{"causal_copy_claim",false},
        {"unmatched_basis","No qualifying verbatim match in the supplied source set; not proof of novelty or causal generation."},
        {"spans",tagged}};
}

bool tag(server_memory_archive::archive & archive,const server_memory_archive::identity & id,
        const std::string & branch,const std::string & output,const std::vector<source_field> & requested,
        result & out,std::string & error,const limits & limit,const std::function<bool()> & cancelled) {
    out={};error.clear();
    try {
        if(!id || branch.empty() || requested.size()>limit.max_fields || limit.max_fields>64 ||
                limit.max_source_json_bytes>4*1024*1024 || limit.max_total_text_bytes>512*1024 ||
                limit.max_output_bytes>512*1024 || output.size()>limit.max_output_bytes ||
                !limit.min_match_bytes || limit.min_match_bytes>256 || !limit.max_work || limit.max_work>128*1024*1024 ||
                !limit.max_spans || limit.max_spans>16384)
            throw std::runtime_error("invalid exact tagger admission limits");
        utf8(output);
        std::vector<source_field> canonical;
        for(const auto & ref:requested) {
            if(ref.source_id.size()!=68 || ref.json_pointer.size()>1024)throw std::runtime_error("invalid source field reference");
            canonical.push_back(ref);
        }
        const auto less=[](const source_field & a,const source_field & b) {
            if(a.source_id!=b.source_id)return a.source_id<b.source_id;
            if(a.json_pointer!=b.json_pointer)return a.json_pointer<b.json_pointer;
            return a.tool_result_view<b.tool_result_view;
        };
        std::sort(canonical.begin(),canonical.end(),less);
        canonical.erase(std::unique(canonical.begin(),canonical.end(),[&](const source_field & a,const source_field & b){return !less(a,b)&&!less(b,a);}),canonical.end());
        result staged;staged.output_sha256=sha(output);staged.output_bytes=output.size();staged.min_match_bytes=limit.min_match_bytes;
        staged.profile_id=id.profile_id;staged.conversation_id=id.conversation_id;staged.branch_id=branch;
        auto scan=archive.open_source_scan(id,branch,error);
        if(!scan)throw std::runtime_error("archive source snapshot unavailable: "+error);
        staged.archive_revision_sha256=scan->source_revision_identity();
        std::vector<admitted> sources;size_t total=0;std::string cached_id;
        nlohmann::json payload;server_memory_archive::source_metadata metadata;
        nlohmann::json source_set=nlohmann::json::array();
        for(const auto & ref:canonical) {
            if(cancelled && cancelled())throw std::runtime_error("derived tagging cancelled");
            if(ref.source_id!=cached_id) {
                bool found=false;
                if(!scan->find(ref.source_id,metadata,found,error) || !found || metadata.raw_bytes>limit.max_source_json_bytes)
                    throw std::runtime_error("source is unavailable, out of scope or over budget: "+error);
                server_memory_archive::json raw;
                if(!archive.get_json_bounded(id,branch,ref.source_id,limit.max_source_json_bytes,raw,error))
                    throw std::runtime_error("source integrity verification failed: "+error);
                payload=nlohmann::json::parse(raw.dump());cached_id=ref.source_id;
                server_memory_archive::source_metadata checked;
                if(!scan->find(ref.source_id,checked,found,error) || !found || checked.payload_sha256!=metadata.payload_sha256)
                    throw std::runtime_error("source changed during verification");
            }
            const auto & field=payload.at(nlohmann::json::json_pointer(ref.json_pointer));
            if(!field.is_string())throw std::runtime_error("source pointer must identify one scalar string");
            std::string text=field.get<std::string>();
            if(ref.tool_result_view) {
                std::vector<std::set<std::string>> keys;
                const auto decoded=nlohmann::json::parse(text,[&](int,nlohmann::json::parse_event_t event,nlohmann::json & value) {
                    if(event==nlohmann::json::parse_event_t::object_start)keys.emplace_back();
                    if(event==nlohmann::json::parse_event_t::key && !keys.back().insert(value.get<std::string>()).second)
                        throw std::runtime_error("ambiguous reserved tool envelope");
                    if(event==nlohmann::json::parse_event_t::object_end)keys.pop_back();
                    return true;
                });
                if(!decoded.is_object() || decoded.size()!=1 || !decoded.contains("_llama_tool_result_v1"))
                    throw std::runtime_error("invalid reserved tool envelope");
                const auto & inner=decoded.at("_llama_tool_result_v1");
                if(!inner.is_object() || inner.size()!=3 || !inner.contains("result_bytes") || !inner.at("result_bytes").is_string() ||
                        !inner.contains("receipt_source_id") || !inner.at("receipt_source_id").is_string() ||
                        !inner.contains("receipt_sha256") || !inner.at("receipt_sha256").is_string())
                    throw std::runtime_error("invalid reserved tool result fields");
                text=inner.at("result_bytes").get<std::string>();
            }
            utf8(text);
            if(text.size()>limit.max_total_text_bytes-total)throw std::runtime_error("source text budget exceeded");
            total+=text.size();
            admitted item{ref,std::move(text),metadata.payload_sha256,{}};item.text_hash=sha(item.text);
            source_set.push_back({{"source_id",ref.source_id},{"json_pointer",ref.json_pointer},{"payload_sha256",item.payload_hash},
                {"view",ref.tool_result_view?"decoded_tool_result_utf8":"decoded_scalar_utf8"},
                {"text_sha256",item.text_hash},{"text_bytes",item.text.size()}});
            sources.push_back(std::move(item));
        }
        staged.source_set_sha256=sha(nlohmann::json{{"profile_id",id.profile_id},{"conversation_id",id.conversation_id},
            {"branch_id",branch},{"fields",source_set}}.dump());
        suffix_index index(total+sources.size(),limit.max_work,cancelled);
        for(size_t field=0;field<sources.size();++field) {
            for(size_t offset=0;offset<sources[field].text.size();++offset)
                index.append(static_cast<unsigned char>(sources[field].text[offset]),{int(field),offset});
            index.append(uint32_t(256+field),{});
        }
        index.finish();
        for(size_t cursor=0;cursor<output.size();) {
            int state=0,best_state=0;size_t length=0,best=0;
            while(cursor+length<output.size()) {
                const int edge=index.find(state,static_cast<unsigned char>(output[cursor+length]));
                if(edge<0)break;
                state=index.links[size_t(edge)].target;++length;
                if(boundary(output,cursor+length)) {best=length;best_state=state;}
            }
            if(best>=limit.min_match_bytes) {
                if(staged.spans.size()>=limit.max_spans)throw std::runtime_error("derived span count budget exceeded");
                const size_t end=index.states[size_t(best_state)].earliest;
                if(end==suffix_index::absent)throw std::runtime_error("exact match lacks an occurrence");
                const auto location=index.positions[end];
                if(location.field<0 || location.offset+1<best)throw std::runtime_error("cross-field occurrence refused");
                const auto & source=sources[size_t(location.field)];const size_t begin=location.offset+1-best;
                if(!boundary(source.text,begin) || !boundary(source.text,begin+best) ||
                        source.text.compare(begin,best,output,cursor,best)!=0)throw std::runtime_error("exact byte witness verification failed");
                staged.spans.push_back({cursor,best,true,source.ref.source_id,source.ref.json_pointer,begin,source.payload_hash,source.text_hash,source.ref.tool_result_view});
                cursor+=best;
            } else {
                size_t next=cursor+1;while(next<output.size() && !boundary(output,next))++next;
                if(!staged.spans.empty() && !staged.spans.back().verified_verbatim_match)
                    staged.spans.back().byte_length+=next-cursor;
                else {
                    if(staged.spans.size()>=limit.max_spans)throw std::runtime_error("derived span count budget exceeded");
                    span s;s.output_byte_offset=cursor;s.byte_length=next-cursor;staged.spans.push_back(s);
                }
                cursor=next;
            }
        }
        if(!canonical.empty()) {
            server_memory_archive::source_metadata checked;bool found=false;
            if(!scan->find(canonical.front().source_id,checked,found,error) || !found)
                throw std::runtime_error("source snapshot invalidated before tag publication");
        }
        out=std::move(staged);return true;
    } catch(const std::exception & ex) {out={};error=ex.what();return false;}
}
}
