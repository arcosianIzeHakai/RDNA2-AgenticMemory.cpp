#include "server-duplex.h"

#include "server-partial-archive.h"

extern "C" {
#include "../vendor/hash/sha256/sha256.h"
}

#include <algorithm>
#include <cstdio>

namespace server_duplex {

namespace {

std::string sha256_hex(const std::string & text) {
    unsigned char digest[SHA256_DIGEST_SIZE];
    sha256_hash(digest, reinterpret_cast<const unsigned char *>(text.data()), text.size());
    static const char digits[] = "0123456789abcdef";
    std::string out;
    out.reserve(SHA256_DIGEST_SIZE * 2);
    for (const unsigned char byte : digest) {
        out.push_back(digits[byte >> 4]);
        out.push_back(digits[byte & 0xF]);
    }
    return out;
}

std::string clip(const std::string & text, size_t limit) {
    if (text.size() <= limit) return text;
    std::string out = text.substr(0, limit);
    while (!out.empty() && (static_cast<unsigned char>(out.back()) & 0xC0) == 0x80) out.pop_back();
    if (!out.empty() && (static_cast<unsigned char>(out.back()) & 0x80) != 0) out.pop_back();
    return out;
}

} // namespace

const char * state_name(state value) {
    switch (value) {
        case state::idle:        return "idle";
        case state::streaming:   return "streaming";
        case state::interrupted: return "interrupted";
        case state::resumed:     return "resumed";
        case state::finished:    return "finished";
    }
    return "idle";
}

json barge_in_receipt::to_json() const {
    return json{
        {"stopped", stopped},
        {"lease_paused", lease_paused},
        {"partial_archived", partial_archived},
        {"response_id", response_id},
        {"partial_sha256", partial_sha256},
        {"partial_bytes", partial_bytes},
        {"merged_input_bytes", merged_input.size()},
        {"archive_error", archive_error},
        {"lease_error", lease_error},
    };
}

session::session(server_preemptive_scheduler::scheduler * scheduler, config cfg)
    : scheduler_(scheduler),
      capture_(new server_partial_archive::capture(1, std::max<size_t>(4096, cfg.max_partial_bytes))),
      cfg_(cfg) {}

session::~session() = default;

void session::set_scheduler(server_preemptive_scheduler::scheduler * scheduler) {
    scheduler_ = scheduler;
}

void session::set_partial_save(partial_save_fn save) {
    save_ = std::move(save);
}

bool session::begin(const std::string & response_id, const std::string & lease_task_id,
        int lease_priority, const std::string & initial_input, std::string * error) {
    if (response_id.empty() || lease_task_id.empty()) {
        if (error) *error = "response id and lease task id must be non-empty";
        return false;
    }
    if (scheduler_ == nullptr) {
        if (error) *error = "no scheduler is installed";
        return false;
    }
    if (!scheduler_->submit(lease_task_id, lease_priority, error)) return false;
    response_id_ = response_id;
    lease_task_id_ = lease_task_id;
    lease_priority_ = lease_priority;
    initial_input_ = clip(initial_input, cfg_.max_merged_input_bytes);
    partial_.clear();
    merged_input_.clear();
    truncated_ = false;
    state_ = state::streaming;
    return true;
}

bool session::append_output(const std::string & delta, std::string * error) {
    if (state_ != state::streaming && state_ != state::resumed) {
        if (error) *error = std::string("stream is not live (") + state_name(state_) + ")";
        return false;
    }
    if (partial_.size() + delta.size() > cfg_.max_partial_bytes) {
        const size_t room = cfg_.max_partial_bytes > partial_.size()
                ? cfg_.max_partial_bytes - partial_.size() : 0;
        partial_ += delta.substr(0, room);
        truncated_ = true;
        return false;
    }
    partial_ += delta;
    return true;
}

barge_in_receipt session::barge_in(const std::string & user_input) {
    barge_in_receipt receipt;
    receipt.response_id = response_id_;
    receipt.partial_bytes = partial_.size();
    receipt.partial_sha256 = sha256_hex(partial_);
    if (state_ != state::streaming && state_ != state::resumed) {
        receipt.archive_error = std::string("no live stream to interrupt (") + state_name(state_) + ")";
        return receipt;
    }
    // 1. Stop the stream: nothing is accepted after this point.
    state_ = state::interrupted;
    receipt.stopped = true;
    ++interruptions_;

    // 2. Snapshot through the partial-response path.
    capture_->observe(0, false, false, partial_, {});
    if (save_) {
        std::string archive_error;
        const auto adapter = [this](const server_partial_archive::choice_output & output,
                const std::string & terminal_status, std::string & error) {
            return save_(output.content, output.reasoning, terminal_status, error);
        };
        receipt.partial_archived = capture_->save_pending("interrupted", adapter, archive_error);
        receipt.archive_error = receipt.partial_archived ? std::string() : archive_error;
    } else {
        receipt.archive_error = "no partial archive sink is installed";
    }

    // 3. Pause the inference lease at a boundary.
    if (scheduler_ != nullptr) {
        std::string lease_error;
        receipt.lease_paused = scheduler_->pause(lease_task_id_, &lease_error);
        receipt.lease_error = lease_error;
    } else {
        receipt.lease_error = "no scheduler is installed";
    }

    // 4. Merge the new input for the resumed turn.
    merged_input_ = clip(user_input, cfg_.max_merged_input_bytes);
    receipt.merged_input = merged_input_;
    return receipt;
}

bool session::resume(const std::string & new_response_id, std::string * error) {
    if (state_ != state::interrupted) {
        if (error) *error = std::string("nothing to resume (") + state_name(state_) + ")";
        return false;
    }
    if (scheduler_ == nullptr) {
        if (error) *error = "no scheduler is installed";
        return false;
    }
    // The lease may have been reclaimed while the answer waited; submitting
    // again is the same idempotent path the scheduler uses for a new lease.
    if (!scheduler_->submit(lease_task_id_, lease_priority_, nullptr)) {
        server_preemptive_scheduler::lease current;
        if (!scheduler_->get(lease_task_id_, current)) {
            if (error) *error = "the inference lease is gone";
            return false;
        }
    }
    if (!scheduler_->resume(lease_task_id_, error)) return false;
    response_id_ = new_response_id;
    state_ = state::resumed;
    return true;
}

bool session::finish(std::string * error) {
    if (state_ == state::idle) {
        if (error) *error = "no session";
        return false;
    }
    if (scheduler_ != nullptr) {
        scheduler_->complete(lease_task_id_, nullptr);
    }
    state_ = state::finished;
    return true;
}

std::string session::resume_prompt() const {
    if (merged_input_.empty()) return {};
    return "[interrupted partial answer]\n" + partial_ +
           "\n[user interruption]\n" + merged_input_ + "\n";
}

json session::status() const {
    return json{
        {"state", state_name(state_)},
        {"response_id", response_id_},
        {"lease_task_id", lease_task_id_},
        {"partial_bytes", partial_.size()},
        {"partial_sha256", sha256_hex(partial_)},
        {"merged_input_bytes", merged_input_.size()},
        {"interruptions", interruptions_},
        {"truncated", truncated_},
        {"archived_choices", capture_->active_count()},
    };
}

} // namespace server_duplex
