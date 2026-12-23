#include "server-output-origin-tags.h"
#include "hash/hash.h"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>

namespace fs=std::filesystem;
namespace tags=server_output_origin_tags;
using json=server_memory_archive::json;
static size_t checks=0;
#define CHECK(x) do {++checks;if(!(x))throw std::runtime_error(std::string("line ")+std::to_string(__LINE__)+": "+#x+" : "+error);}while(0)
static std::string sha(const std::string & s){return hash_sha256_hex(s.data(),s.size());}

int main(int argc,char ** argv) {
    std::string error;
    try {
        if(argc!=2)throw std::runtime_error("provide D: fixture base");
        const auto base=fs::absolute(argv[1]);
        if(base.root_name()!=L"D:")throw std::runtime_error("fixture must be on D:");
        const auto root=base/("output-origin-fixture-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(root);
        server_memory_archive::archive archive(root/"archive",32*1024*1024,0);
        const server_memory_archive::identity id{"origin-profile","origin-conversation","origin-branch"};
        auto add=[&](const json & value) {
            std::string source;
            CHECK(archive.append_event(id,id.branch_id,"tool","origin_fixture","complete",value,source,error));
            return source;
        };
        const std::string text=u8"東京 café 🍋";
        const auto source=add({{"content",text},{"other","ignored"}});
        tags::limits limits;limits.min_match_bytes=4;
        tags::result result;
        const std::string output=u8"Préface — 東京 café 🍋 fin.";
        const auto original=output;
        CHECK(tags::tag(archive,id,id.branch_id,output,{{source,"/content"}},result,error,limits));
        CHECK(output==original && result.output_sha256==sha(output) && result.output_bytes==output.size());
        CHECK(result.spans.size()==3 && result.spans[1].verified_verbatim_match);
        CHECK(result.spans[1].output_byte_offset==output.find(text) && result.spans[1].byte_length==text.size());
        CHECK(result.spans[1].source_byte_offset==0 && result.spans[1].source_text_sha256==sha(text));
        CHECK(result.to_json().at("causal_copy_claim")==false && result.branch_id==id.branch_id);
        const auto sidecar=result.to_json();
        {std::ofstream file(root/"sidecar.json",std::ios::binary);file<<sidecar.dump(2);CHECK(bool(file));}
        CHECK(tags::tag(archive,id,id.branch_id,"",{{source,"/content"}},result,error,limits) && result.spans.empty() && result.output_bytes==0);
        CHECK(tags::tag(archive,id,id.branch_id,"unmatched",{},result,error,limits) && result.spans.size()==1
              && !result.spans[0].verified_verbatim_match && result.spans[0].byte_length==9);

        const auto tie_a=add({{"content","HELLO HELLO"}}),tie_b=add({{"content","HELLO"}});
        CHECK(tags::tag(archive,id,id.branch_id,"HELLO",{{tie_b,"/content"},{tie_a,"/content"}},result,error,limits));
        CHECK(result.spans.size()==1 && result.spans[0].source_id==std::min(tie_a,tie_b) && result.spans[0].source_byte_offset==0);
        const auto tie=result.to_json();
        CHECK(tags::tag(archive,id,id.branch_id,"HELLO",{{tie_a,"/content"},{tie_b,"/content"},{tie_a,"/content"}},result,error,limits));
        CHECK(result.to_json()==tie);
        const auto split=add({{"a","foo"},{"b","bar"},{"array",json::array({1,2})}});
        CHECK(tags::tag(archive,id,id.branch_id,"foobar",{{split,"/a"},{split,"/b"}},result,error,limits));
        CHECK(result.spans.size()==1 && !result.spans[0].verified_verbatim_match && result.spans[0].byte_length==6);
        CHECK(!tags::tag(archive,id,id.branch_id,"foo",{{split,"/array"}},result,error,limits) && result.spans.empty());
        CHECK(!tags::tag(archive,id,id.branch_id,"foo",{{split,"/missing"}},result,error,limits) && result.output_sha256.empty());
        const auto escaped=add({{"a/b","EXACT-POINTER"},{"a~b","OTHER"}});
        CHECK(tags::tag(archive,id,id.branch_id,"EXACT-POINTER",{{escaped,"/a~1b"}},result,error,limits)
              && result.spans.size()==1 && result.spans[0].verified_verbatim_match && result.spans[0].json_pointer=="/a~1b");
        auto other=id;other.conversation_id="other-conversation";
        CHECK(!tags::tag(archive,other,id.branch_id,text,{{source,"/content"}},result,error,limits));
        CHECK(!tags::tag(archive,id,"foreign-branch",text,{{source,"/content"}},result,error,limits));

        const auto accent=add({{"content",u8"é"}});
        limits.min_match_bytes=1;
        CHECK(tags::tag(archive,id,id.branch_id,u8"ê",{{accent,"/content"}},result,error,limits));
        CHECK(result.spans.size()==1 && !result.spans[0].verified_verbatim_match && result.spans[0].byte_length==2);
        CHECK(!tags::tag(archive,id,id.branch_id,std::string("\xc0\xaf",2),{{accent,"/content"}},result,error,limits));
        CHECK(!tags::tag(archive,id,id.branch_id,std::string("\xed\xa0\x80",3),{{accent,"/content"}},result,error,limits));
        CHECK(tags::tag(archive,id,id.branch_id,u8"é",{{accent,"/content"}},result,error,limits));
        CHECK(!result.spans[0].verified_verbatim_match); // no Unicode normalization
        limits.min_match_bytes=2;
        const auto overlapping=add({{"a","abcd"},{"b","bcdef"}});
        CHECK(tags::tag(archive,id,id.branch_id,"abcdef",{{overlapping,"/b"},{overlapping,"/a"}},result,error,limits));
        CHECK(result.spans.size()==2 && result.spans[0].byte_length==4 && result.spans[0].json_pointer=="/a"
              && result.spans[1].byte_length==2 && result.spans[1].source_byte_offset==3);
        auto bounded=limits;bounded.max_total_text_bytes=2;
        CHECK(!tags::tag(archive,id,id.branch_id,"abcd",{{overlapping,"/a"}},result,error,bounded) && result.spans.empty());
        bounded=limits;bounded.max_work=1;
        CHECK(!tags::tag(archive,id,id.branch_id,"abcd",{{overlapping,"/a"}},result,error,bounded) && result.spans.empty());
        bounded=limits;bounded.max_output_bytes=2;
        CHECK(!tags::tag(archive,id,id.branch_id,"abcd",{{overlapping,"/a"}},result,error,bounded) && result.spans.empty());

        // Independent brute-force oracle for overlap/tie behavior.
        std::mt19937 random(1270);limits.min_match_bytes=3;
        for(size_t trial=0;trial<24;++trial) {
            std::vector<std::string> fields(3);
            for(auto & field:fields)for(size_t i=0;i<32;++i)field.push_back(char('a'+random()%5));
            std::string answer=fields[0].substr(3,8)+"!"+fields[1].substr(8,12)+"?"+fields[2].substr(0,7);
            const auto ref=add({{"a",fields[0]},{"b",fields[1]},{"c",fields[2]}});
            CHECK(tags::tag(archive,id,id.branch_id,answer,{{ref,"/c"},{ref,"/a"},{ref,"/b"}},result,error,limits));
            size_t cursor=0,which=0;
            while(cursor<answer.size()) {
                size_t longest=0,chosen_field=0,chosen_offset=0;
                for(size_t f=0;f<fields.size();++f)for(size_t at=0;at<fields[f].size();++at) {
                    size_t n=0;while(at+n<fields[f].size() && cursor+n<answer.size() && fields[f][at+n]==answer[cursor+n])++n;
                    if(n>longest){longest=n;chosen_field=f;chosen_offset=at;}
                }
                const auto & span=result.spans[which];
                if(longest>=limits.min_match_bytes) {
                    CHECK(span.verified_verbatim_match && span.output_byte_offset==cursor && span.byte_length==longest);
                    CHECK(span.json_pointer==std::string("/")+char('a'+chosen_field) && span.source_byte_offset==chosen_offset);
                    cursor+=longest;++which;
                } else {
                    CHECK(!span.verified_verbatim_match && cursor>=span.output_byte_offset && cursor<span.output_byte_offset+span.byte_length);
                    ++cursor;if(cursor==span.output_byte_offset+span.byte_length)++which;
                }
            }
            CHECK(which==result.spans.size());
        }
        const std::string repeated(32000,'a');
        const auto repetitive=add({{"content",repeated}});
        CHECK(tags::tag(archive,id,id.branch_id,repeated+"!",{{repetitive,"/content"}},result,error,limits));
        CHECK(result.spans.size()==2 && result.spans[0].verified_verbatim_match && result.spans[0].byte_length==repeated.size()
              && !result.spans[1].verified_verbatim_match && result.spans[1].byte_length==1);
        // Corrupt a private fixture blob and prove no stale metadata escapes.
        const auto integrity=archive.verify_citations(id,id.branch_id,{source});
        CHECK(integrity.at("status")=="verified");
        const auto payload_hash=integrity.at("citations").at(0).at("sha256").get<std::string>();
        fs::path blob;
        for(const auto & file:fs::recursive_directory_iterator(root/"archive"))
            if(file.is_regular_file() && file.path().filename().u8string().rfind(payload_hash+".",0)==0)blob=file.path();
        CHECK(!blob.empty());
        char saved=0;
        {std::fstream file(blob,std::ios::binary|std::ios::in|std::ios::out);file.read(&saved,1);const char bad=char(saved^1);file.seekp(0);file.write(&bad,1);CHECK(bool(file));}
        CHECK(!tags::tag(archive,id,id.branch_id,text,{{source,"/content"}},result,error,limits) && result.spans.empty());
        {std::fstream file(blob,std::ios::binary|std::ios::in|std::ios::out);file.write(&saved,1);CHECK(bool(file));}
        CHECK(tags::tag(archive,id,id.branch_id,text,{{source,"/content"}},result,error,limits));
        std::cout<<"output origin tags checks="<<checks<<" PASS; equality metadata only, no causal claim\nretained_fixture="<<root.u8string()<<"\n";
        return 0;
    }catch(const std::exception & ex){std::cerr<<ex.what()<<"\n";return 1;}
}
