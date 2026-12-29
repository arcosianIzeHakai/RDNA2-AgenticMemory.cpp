#pragma once

#include "server-http.h"
#include "server-task.h"
#include "server-queue.h"

#include "json.h"

#include <cstddef>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

namespace server_memory_archive {
struct identity;
enum class frozen_summary_prepare_status;
}

namespace server_context_detail {

// Prepare another generation after an internal archive retrieval. Preserve
// the client's tools, but let the model answer instead of repeating a forced
// runtime-owned retrieval call on every re-entry.
json body_for_runtime_archive_followup(const json & client_body);

// Preserve raw internal-tool arguments in the journal, but normalize malformed
// arguments in the assistant message sent back through chat-template parsing.
// This lets the model see the tool's isError result and repair the call instead
// of turning a bad internal call into an HTTP 500 on the next generation.
json normalize_runtime_archive_tool_arguments_for_followup(const json & assistant_message);

// Decode the internal document worker's response envelope without discarding
// malformed output, reasoning, HTTP errors or cancellation evidence.
json classify_document_worker_response(const std::string & envelope);
std::vector<std::string> cited_archive_sources(const std::string & text);
std::vector<std::string> visible_archive_citations(const json & message);
bool memory_archive_is_auxiliary(const json & body, const server_http_req & req);

} // namespace server_context_detail

struct server_context_impl; // private implementation
struct mtmd_helper_video_decoder; // see mtmd-helper.h

struct server_context_meta {
    std::string build_info;
    std::string model_name;
    std::set<std::string> model_aliases;
    std::set<std::string> model_tags;
    std::string model_path;
    std::vector<std::string> model_output_modalities; // output modalities for GET /models
    bool has_mtmd;
    bool has_inp_image;
    bool has_inp_audio;
    bool has_inp_video;
    bool has_cap_chat;
    bool has_cap_tts;
    bool has_audio_stream; // realtime transcription, see mtmd_support_audio_stream()
    std::vector<std::string> tts_voices; // predefined voices of the audio generation model
    json json_ui_settings;
    int slot_n_ctx;
    enum llama_pooling_type pooling_type;

    // chat params
    server_chat_params & chat_params;
    json chat_template_caps;

    // tokens
    std::string bos_token_str;
    std::string eos_token_str;
    llama_token fim_pre_token;
    llama_token fim_sub_token;
    llama_token fim_mid_token;
    llama_token fim_pad_token;
    llama_token fim_rep_token;
    llama_token fim_sep_token;

    // sampling
    std::vector<llama_logit_bias> logit_bias_eog;

    // model meta
    enum llama_vocab_type model_vocab_type;
    int32_t model_vocab_n_tokens;
    int32_t model_n_ctx_train;
    int32_t model_n_embd_inp;
    uint64_t model_n_params;
    uint64_t model_size;
    std::string model_ftype;
};

using server_state_callback_t = std::function<void(server_state, json /* payload */)>;

struct server_context {
    std::unique_ptr<server_context_impl> impl;

    server_context();
    ~server_context();

    // load the model and initialize llama_context
    // returns true on success
    bool load_model(common_params & params);

    // this function will block main thread until termination
    void start_loop();

    // terminate main loop (will unblock start_loop), readers waiting for a result get an error
    void terminate();

    // get the underlaying llama_context, can return nullptr if sleeping
    // not thread-safe, should only be used from the main thread
    llama_context * get_llama_context() const;

    // get a new response reader, used by CLI application
    server_response_reader get_response_reader();

    // get server metadata (read-only), can only be called after load_model()
    // not thread-safe, should only be used from the main thread
    server_context_meta get_meta() const;

    // Thread-safe storage telemetry only; does not access a live model/context.
    // Available during sleep. Transfers describe the last observed model.
    json get_storage_status() const;

    // Queue-owned checkpoint/unload; callers never touch live model/KV state.
    bool park_for_media(nlohmann::json & checkpoint, std::string & error);
    bool restore_after_media(const nlohmann::json & checkpoint, std::string & error);

    // Records bounded archive-prefix metadata and optionally schedules
    // speculative working-state preparation. No message payloads are retained.
    void observe_archive_request(const server_memory_archive::identity & id,
            const std::string & branch_id, const std::string & prefix_hash,
            const std::vector<std::string> & source_ids);
    bool build_precompaction_state(const server_memory_archive::identity & id,
            const std::string & branch_id, const std::string & prefix_hash,
            const std::vector<std::string> & source_ids, json & state, std::string & error,
            const std::string & trusted_parent_branch, size_t & reused_sources,
            server_memory_archive::frozen_summary_prepare_status & status);

    // note: must be set before load_model() is called
    void set_state_callback(server_state_callback_t callback);

    // decode video with a custom decoder instead of ffmpeg, the decoder must outlive the server
    // note: must be set before load_model() is called
    void set_video_decoder(const mtmd_helper_video_decoder * decoder);
};


// forward declarations
struct server_res_generator;

struct server_routes {
    server_routes(const common_params & params, server_context & ctx_server);

    void init_routes();

    // 1253 - one internal model completion for the generative authoring route:
    // `prompt` is sent as one user message and the answer text is returned.
    std::string run_internal_completion(const std::string & prompt, int32_t max_tokens = 512);
    void install_delegated_host();

    // 1225 - on-demand KV checkpoint of one live slot. Posts a control task that
    // the slot loop handles at a batch boundary (never touching the model from
    // the HTTP thread) and returns the HTTP status, filling `error` on failure.
    int create_kv_checkpoint(int32_t id_slot, server_control_action action, const std::string & text,
            nlohmann::json & data, std::string & error,
            const std::function<bool()> & should_stop = {});

    // note: this is not thread-safe and can only when ctx_http.is_ready is false
    void update_meta(const server_context & ctx_server) {
        this->meta = std::make_unique<server_context_meta>(ctx_server.get_meta());
    }

    // handlers using lambda function, so that they can capture `this` without `std::bind`
    // they won't be called until ctx_http.is_ready is set to true
    server_http_context::handler_t get_health;
    server_http_context::handler_t get_metrics;
    server_http_context::handler_t get_slots;
    server_http_context::handler_t post_slots;
    server_http_context::handler_t get_props;
    server_http_context::handler_t post_props;
    server_http_context::handler_t post_infill;
    server_http_context::handler_t post_completions;
    server_http_context::handler_t post_completions_oai;
    server_http_context::handler_t post_chat_completions;
    server_http_context::handler_t post_chat_completions_tok;
    server_http_context::handler_t post_control;
    server_http_context::handler_t post_responses_oai;
    server_http_context::handler_t post_responses_tok_oai;
    server_http_context::handler_t post_transcriptions_oai;
    server_http_context::ws_handler_t ws_realtime;
    server_http_context::handler_t post_anthropic_messages;
    server_http_context::handler_t post_anthropic_count_tokens;
    server_http_context::handler_t post_memory_search;
    server_http_context::handler_t post_memory_get;
    server_http_context::handler_t post_memory_compaction_status;
    server_http_context::handler_t post_memory_citation_status;
    server_http_context::handler_t get_runtime_endpoint;
    server_http_context::handler_t post_runtime_endpoint;
    server_http_context::handler_t del_runtime_endpoint;
    server_http_context::handler_t post_cache_flush;
    server_http_context::handler_t post_delegated_release;
    server_http_context::handler_t post_apply_template;
    server_http_context::handler_t get_models;
    server_http_context::handler_t post_tokenize;
    server_http_context::handler_t post_detokenize;
    server_http_context::handler_t post_embeddings;
    server_http_context::handler_t post_embeddings_oai;
    server_http_context::handler_t post_rerank;
    server_http_context::handler_t post_tts;
    server_http_context::handler_t post_speech_oai;
    server_http_context::handler_t post_systemone;
    server_http_context::handler_t get_lora_adapters;
    server_http_context::handler_t post_lora_adapters;

    // to be used in router mode
    json get_model_info() const;

private:
    // Post a native model turn without selecting a public response collector.
    // Internal continuations do not attach a second client stream/session.
    std::unique_ptr<server_res_generator> prepare_completion_turn(
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type,
            const common_chat_session & chat_session,
            bool retain_native_finals,
            bool attach_client_stream);
    std::unique_ptr<server_res_generator> handle_completions_impl(
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type,
            const common_chat_session & chat_session = {},
            bool retain_native_finals = false);
    std::unique_ptr<server_res_generator> handle_chat_with_memory_archive_tools(
            const server_http_req & req,
            json body,
            task_response_type res_type);
    std::unique_ptr<server_res_generator> handle_chat_archive(
            const server_http_req & req, json body, task_response_type res_type);
    std::string run_memory_worker_completion(const server_http_req & parent_req, const json & body);
    std::string run_delegated_completion(const std::string & prompt, const std::string & slice, int64_t * out_tokens = nullptr);
    std::unique_ptr<server_res_generator> handle_slots_save(const server_http_req & req, int id_slot);
    std::unique_ptr<server_res_generator> handle_slots_restore(const server_http_req & req, int id_slot);
    std::unique_ptr<server_res_generator> handle_slots_erase(const server_http_req &, int id_slot);
    std::unique_ptr<server_res_generator> handle_embeddings_impl(const server_http_req & req, task_response_type res_type);
    std::unique_ptr<server_res_generator> handle_rerank_impl(const server_http_req & req);
    std::unique_ptr<server_res_generator> handle_tts_impl(const server_http_req & req, json body);
    std::unique_ptr<server_res_generator> handle_count_tokens(const server_http_req & req, task_response_type res_type);

    // using unique_ptr to allow late initialization of const
    std::unique_ptr<const server_context_meta> meta;

    const common_params & params;
    server_context_impl & ctx_server;

    server_queue & queue_tasks;
    server_response & queue_results;
    std::unique_ptr<server_res_generator> create_response(bool bypass_sleep = false, bool keep_awake_only = false);

    // cached responses, to be used during sleep
    std::mutex     mutex_cache;
    json           cached_models  = nullptr;
    json           cached_props   = nullptr;
    server_metrics cached_metrics;
    // set when a scrape during sleep already reported the throughput buckets
    bool           should_reset_buckets = false;
    // call right before sleep to update the cached responses
    void update_cached_responses(bool is_sleeping);
};
