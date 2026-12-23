#pragma once
#include "common.h"
#include "llama-storage-stream.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace server_disk_suffix_index {
struct descriptor {
    std::string scope_sha256;
    uint32_t    n_vocab      = 0;
    uint64_t    source_count = 0, token_count = 0, state_count = 0, transition_slots = 0, logical_bytes = 0;
};

struct match {
    std::string  source_key, payload_sha256;
    uint64_t     source_index = 0, continuation_offset = 0, matched_tokens = 0;
    llama_tokens continuation;
};

class builder {
  public:
    builder(std::filesystem::path new_owned_scratch_dir,
            std::string           scope_sha256,
            uint32_t              n_vocab,
            uint64_t              resident_budget_bytes,
            uint64_t              disk_budget_bytes = UINT64_MAX);
    ~builder();
    builder(builder &&) noexcept;
    builder & operator=(builder &&) noexcept;
    builder(const builder &)             = delete;
    builder & operator=(const builder &) = delete;
    void      begin_source(const std::string & key, const std::string & payload_sha256);
    // Bits: 1=legacy extracted text, 2=legacy root content, 4=semantic content/tool fields.
    void      append_tokens(const llama_token * tokens, size_t count, uint8_t channel_mask = 1);

    void append_tokens(const std::vector<llama_token> & tokens, uint8_t channel_mask = 1) {
        append_tokens(tokens.data(), tokens.size(), channel_mask);
    }

    void       end_source(uint8_t selected_channel = 1);
    void       set_cancel(std::function<bool()> cancelled);
    descriptor finish(llama_storage::write_sink & output);
    uint64_t   resident_budget_bytes() const noexcept;
    // Peak DBSTATUS_CACHE_USED at guarded SQL operations; excludes process RSS
    // and the separately budgeted external stream writer/query cache.
    uint64_t   sqlite_cache_used_bytes() const noexcept;
    uint64_t   scratch_file_bytes() const noexcept;
    // Opt-in cleanup of this builder's exact private SQLite file/directory.
    // Closes the builder (including after finish); never recursively removes files.
    bool close_and_discard_scratch(std::string & error) noexcept;
  private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

class index {
  public:
    static std::unique_ptr<index> open(std::shared_ptr<llama_storage::verified_reader> verified_expected_root,
                                       const std::string &                             expected_scope_sha256,
                                       uint32_t                                        expected_n_vocab,
                                       uint64_t                                        resident_budget_bytes,
                                       std::string &                                   error);
    ~index();
    index(index &&) noexcept;
    index & operator=(index &&) noexcept;
    index(const index &)              = delete;
    index &  operator=(const index &) = delete;
    // False with empty error means no match; proposals need normal target verification.
    bool     draft(const llama_tokens & prompt, size_t max_tokens, match & out, std::string & error) const;
    uint64_t source_count() const noexcept;
    uint64_t token_count() const noexcept;
    uint64_t state_count() const noexcept;
    uint64_t transition_slots() const noexcept;
    uint64_t resident_budget_bytes() const noexcept;
    uint64_t reader_read_calls() const noexcept;
    uint64_t cache_hits() const noexcept;
    uint64_t cache_misses() const noexcept;
    uint64_t reader_cache_bytes() const noexcept;
  private:
    struct impl;
    explicit index(std::unique_ptr<impl> state);
    std::unique_ptr<impl> pimpl;
};
}  // namespace server_disk_suffix_index
