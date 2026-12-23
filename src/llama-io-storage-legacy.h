#pragma once
// Explicitly budgeted legacy SSD sequence reader. The ordinary public slot-file
// reader's allocation policy is unchanged; native cache callers select this.
#include "llama-io-file.h"
#include "llama-storage-workspace.h"
#include <memory>
#include <limits>
#include <stdexcept>

class llama_io_read_storage_legacy final : public llama_io_read_i {
public:
    // The frame starts at the borrowed file's CURRENT tell(). No other caller
    // may seek/read that file while this reader owns its parsing epoch.
    llama_io_read_storage_legacy(llama_file *file,const char *path,
            size_t length=std::numeric_limits<size_t>::max())
        : control(reserve_control()) {
        if(!file || !path)throw std::runtime_error("invalid legacy storage input");
        source=file;origin=file->tell();
        const size_t bytes=file->size();
        if(origin>bytes || (length!=std::numeric_limits<size_t>::max() && length>bytes-origin))
            throw std::runtime_error("legacy storage frame exceeds source");
        limit=length==std::numeric_limits<size_t>::max()?bytes:origin+length;
        metadata.reserve(4096);
        reader=std::make_unique<llama_io_read_file>(file,path);
        reader->reserve_bounded_metadata();
    }
    ~llama_io_read_storage_legacy() override = default;
    void read(void *destination,size_t bytes) override {check_range(bytes);reader->read(destination,bytes);}
    void read_tensor(ggml_tensor *tensor,size_t offset,size_t bytes) override {
        const auto payload=read_payload(bytes);stage_tensor_payload(tensor,payload,0,offset,bytes);
    }
    llama_io_read_payload read_payload(size_t bytes) override {check_range(bytes);return reader->read_payload(bytes);}
    void stage_tensor_payload(ggml_tensor *tensor,const llama_io_read_payload &payload,
            size_t source_offset,size_t offset,size_t bytes) override {
        if(payload.owner==reader.get() && (payload.file_offset<origin || payload.file_offset>limit || payload.size>limit-payload.file_offset))
            throw std::runtime_error("legacy storage deferred payload exceeds frame");
        reader->stage_tensor_payload(tensor,payload,source_offset,offset,bytes);
    }
    void stage_tensor_set(ggml_tensor *tensor,const void *data,size_t offset,size_t bytes) override {
        reader->stage_tensor_set(tensor,data,offset,bytes);
    }
    void stage_tensor_clear(ggml_tensor *tensor,size_t offset,size_t bytes) override {reader->stage_tensor_clear(tensor,offset,bytes);}
    void on_commit(std::function<void()> callback) override {reader->on_commit(std::move(callback));}
    void reserve_metadata(size_t bytes) override {
        if(!bytes)return;
        if(metadata.size()==metadata.capacity())throw std::runtime_error("legacy storage metadata reservation limit");
        auto ticket=llama_storage::shared_workspace().try_acquire(bytes);
        if(!ticket)throw std::runtime_error("legacy storage metadata exceeds shared workspace");
        metadata.push_back(std::move(ticket));
    }
    void commit() override {reader->commit();metadata.clear();}
    void cancel() override {reader->cancel();metadata.clear();}
    void discard() override {cancel();}
    size_t n_bytes() override {return reader->n_bytes();}
private:
    void check_range(size_t bytes) const {
        const size_t consumed=reader->n_bytes();
        if(consumed>limit-origin || bytes>limit-origin-consumed || source->tell()!=origin+consumed)
            throw std::runtime_error("legacy storage read exceeds logical frame or cursor changed");
    }
    static llama_storage::workspace_ticket reserve_control() {
        auto ticket=llama_storage::shared_workspace().try_acquire(42ull*1024*1024);
        if(!ticket)throw std::runtime_error("legacy storage reader workspace is busy");
        return ticket;
    }
    // Declaration order matters: reader cancellation/destruction releases all
    // prepared callbacks/maps before ADDITIONAL metadata tickets, then fixed
    // descriptor/transfer/spool control. Borrowed file is owned by its plan.
    llama_storage::workspace_ticket control;
    llama_file *source=nullptr;
    size_t origin=0,limit=0;
    std::vector<llama_storage::workspace_ticket> metadata;
    std::unique_ptr<llama_io_read_file> reader;
};
