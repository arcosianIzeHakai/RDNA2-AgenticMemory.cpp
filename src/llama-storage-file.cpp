#include "llama-storage-file.h"
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace llama_storage_standalone {
namespace {
void require(bool condition,const char * message) { if(!condition)throw std::runtime_error(message); }
bool same_path(const std::filesystem::path & a,const std::filesystem::path & b) {
#ifdef _WIN32
    const auto x=a.wstring(),y=b.wstring();
    return CompareStringOrdinal(x.c_str(),-1,y.c_str(),-1,TRUE)==CSTR_EQUAL;
#else
    return a==b;
#endif
}
bool safe_leaf(const std::filesystem::path & path) {
    const auto n=path.filename().u8string();
    return !n.empty() && n!="." && n!=".." && n.find_first_of("\\/:\"")==std::string::npos && n.back()!='.' && n.back()!=' ';
}
llama_storage::workspace_ticket overhead(size_t path_bytes) {
    require(path_bytes<=262144,"standalone path exceeds bounded helper metadata");
    auto ticket=llama_storage::shared_workspace().try_acquire(4096+uint64_t(path_bytes)*8);
    require(bool(ticket),"standalone helper workspace exhausted");return ticket;
}
}
fresh_file_writer::fresh_file_writer(llama_storage::workspace_ticket ticket,const header & h,std::string path,
    std::unique_ptr<llama_storage::stream_writer> writer):overhead_(std::move(ticket)),header_(h),final_path_(std::move(path)),writer_(std::move(writer)) {}
std::unique_ptr<fresh_file_writer> fresh_file_writer::create(const std::string & temporary,const std::string & final,
    const header & h,const llama_storage::stream_options & requested) {
    require(temporary.size()<=131072 && final.size()<=131072,"standalone path too long");
    auto ticket=overhead(temporary.size()+final.size());
    std::array<unsigned char,header_bytes> encoded{};
    require(encode_header(h,encoded)==status::ok,"invalid standalone layout before creation");
    const auto source=std::filesystem::u8path(temporary).lexically_normal();
    const auto target=std::filesystem::u8path(final).lexically_normal();
    require(source.is_absolute() && target.is_absolute() && safe_leaf(source) && safe_leaf(target) &&
        same_path(source.parent_path(),target.parent_path()) && !same_path(source,target),"invalid standalone fresh publication paths");
    require(requested.maximum_logical_bytes>=h.logical_bytes &&
        (requested.logical_bytes==llama_storage::unknown_logical_bytes || requested.logical_bytes==h.logical_bytes),"standalone size plan mismatch");
    auto options=requested;options.logical_bytes=h.logical_bytes;options.maximum_logical_bytes=h.logical_bytes;
    auto writer=llama_storage::stream_writer::create(source.u8string(),options);
    writer->append(encoded.data(),encoded.size());
    return std::unique_ptr<fresh_file_writer>(new fresh_file_writer(std::move(ticket),h,target.u8string(),std::move(writer)));
}
fresh_file_writer::~fresh_file_writer()=default;
void fresh_file_writer::require_view(size_t index) {
    require(!closed_ && writer_,"standalone writer closed");
    while(current_<header_.views.size() && view_written_==header_.views[current_].length){++current_;view_written_=0;}
    require(index<header_.views.size() && current_==index,"standalone view order/length mismatch");
}
llama_storage::mutable_buffer fresh_file_writer::acquire_buffer(size_t index) {
    require(!borrowed_,"standalone producer already has borrowed buffer");require_view(index);
    auto result=writer_->acquire_buffer();
    result.capacity=static_cast<size_t>(std::min<uint64_t>(result.capacity,header_.views[index].length-view_written_));
    require(result.data && result.capacity,"standalone producer returned empty capacity");
    borrowed_capacity_=result.capacity;borrowed_=true;return result;
}
void fresh_file_writer::commit_buffer(size_t count) {
    require(!closed_ && borrowed_ && count<=borrowed_capacity_,"standalone invalid borrowed commit");
    writer_->commit_buffer(count);view_written_+=count;borrowed_=false;borrowed_capacity_=0;
}
void fresh_file_writer::append(size_t index,const void * source,size_t count) {
    require(!borrowed_ && (source || !count),"standalone invalid append");require_view(index);
    require(count<=header_.views[index].length-view_written_,"standalone append crosses view");
    const auto * p=static_cast<const unsigned char *>(source);
    while(count){auto out=acquire_buffer(index);const auto n=std::min(out.capacity,count);std::memcpy(out.data,p,n);commit_buffer(n);p+=n;count-=n;}
}
llama_storage::stream_result fresh_file_writer::finish_and_publish() {
    require(!closed_ && !borrowed_,"standalone writer is closed or borrowed");
    while(current_<header_.views.size() && view_written_==header_.views[current_].length){++current_;view_written_=0;}
    require(current_==header_.views.size(),"standalone producer did not complete all views");
    try {auto result=writer_->finish();writer_->publish_as(final_path_);closed_=true;writer_.reset();return result;}
    catch(...){cancel_and_drain();throw;}
}
void fresh_file_writer::cancel_and_drain() noexcept {
    closed_=true;borrowed_=false;borrowed_capacity_=0;if(writer_)writer_->cancel_and_drain();writer_.reset();
}
managed_file_reader::managed_file_reader(llama_storage::workspace_ticket ticket,const header & h,
    std::unique_ptr<llama_storage::stream_reader> reader):overhead_(std::move(ticket)),header_(h),reader_(std::move(reader)) {}
std::unique_ptr<managed_file_reader> managed_file_reader::open(const std::string & path,const llama_storage::stream_options & options) {
    auto ticket=overhead(path.size());
    auto reader=llama_storage::stream_reader::open_self_checked_user_file(path,options);
    require(reader->provenance()==llama_storage::stream_provenance::self_checked_user_file,"standalone reader provenance mismatch");
    std::array<unsigned char,header_bytes> encoded{};reader->read_at(0,encoded.data(),encoded.size());header h;
    require(decode_header({encoded.data(),encoded.size()},h)==status::ok && h.logical_bytes==reader->descriptor().logical_bytes,
        "standalone authenticated header/descriptor mismatch");
    return std::unique_ptr<managed_file_reader>(new managed_file_reader(std::move(ticket),h,std::move(reader)));
}
managed_file_reader::~managed_file_reader()=default;
logical_view managed_file_reader::checked_range(size_t index,uint64_t offset,uint64_t count) const {
    require(reader_ && index<header_.views.size(),"standalone reader/view closed or invalid");
    const auto v=header_.views[index];
    require(offset<=v.length && count<=v.length-offset,"standalone read crosses view");
    // Header parser already proved offset+length <= bounded logical size.
    return {v.offset+offset,count};
}
llama_storage::stream_result managed_file_reader::descriptor() const {require(bool(reader_),"standalone reader closed");return reader_->descriptor();}
void managed_file_reader::read_at(size_t index,uint64_t offset,void * out,size_t count) {
    const auto v=checked_range(index,offset,count);require(out || !count,"standalone null read output");reader_->read_at(v.offset,out,count);
}
void managed_file_reader::visit_verified(size_t index,uint64_t offset,uint64_t count,const llama_storage::stream_reader::verified_consumer & consumer) {
    const auto v=checked_range(index,offset,count);require(bool(consumer),"standalone missing consumer");
    const auto base=header_.views[index].offset;
    reader_->visit_verified(v.offset,v.length,[&](uint64_t at,const unsigned char * p,size_t n){consumer(at-base,p,n);});
}
llama_storage::stream_metrics managed_file_reader::verify_all() {require(bool(reader_),"standalone reader closed");return reader_->verify_all();}
llama_storage::stream_metrics managed_file_reader::metrics() const {require(bool(reader_),"standalone reader closed");return reader_->metrics();}
void managed_file_reader::cancel_and_drain() noexcept {if(reader_)reader_->cancel_and_drain();reader_.reset();}
} // namespace llama_storage_standalone
