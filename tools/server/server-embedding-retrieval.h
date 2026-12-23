#pragma once

// 1211 - embedded retrieval on the real CPU embedding model, with a reranker
// stage.
//
// The archive already stores per-source vectors (1153) and can blend a dense
// candidate list with its BM25 lexical ranking. What was missing is a dense
// path for the ordinary case where no prefill-derived query vector exists:
// this module embeds the query and the lexical candidates with the runtime's
// real CPU embedding model (bge-small-en-v1.5 by default), stores them in a
// separately labeled space, ranks by cosine and optionally re-orders the top
// candidates with the real CPU reranker (jina-reranker-v1-tiny by default).
//
// The deterministic character-trigram space ("fallback-cpu-trigram-v1") and
// BM25 stay available as an explicitly named lexical baseline. Their scores
// never mix with model vectors: every hit carries a rank_source label.

#include "server-memory-archive.h"

#include <functional>
#include <set>
#include <string>
#include <vector>

namespace server_embedding_retrieval {

using embed_fn = std::function<bool(const std::string & text, std::vector<float> & out)>;
using rerank_fn = std::function<bool(const std::string & query,
        const std::vector<std::string> & documents, std::vector<float> & scores)>;

struct model_binding {
    embed_fn    embed;
    rerank_fn   rerank;
    std::string embedding_model_id;
    std::string reranker_model_id;
    // Explicit space override. Empty means "cpu-embed:" + embedding_model_id,
    // so changing the embedding model file can never reuse stale vectors.
    std::string embedding_space;
};

struct options {
    double alpha = 0.6;          // dense weight in the cosine/rank blend
    size_t lexical_depth = 8;    // BM25 candidates to inspect/embed
    size_t dense_depth = 8;      // dense candidates to request
    size_t rerank_top_n = 4;     // candidates sent to the reranker
    size_t doc_max_bytes = 2000; // bounded document text for embedding/rerank
    size_t index_branch_sources = 128; // bounded incremental branch indexing
    int64_t cap_bytes = 64ll * 1024ll * 1024ll; // source-embedding LRU cap
    bool   rerank_stage = true;
};

struct receipt {
    // "semantic" when the real embedding model produced vectors, otherwise
    // "lexical_baseline".
    std::string mode = "lexical_baseline";
    std::string embedding_model;
    std::string embedding_space;
    std::string reranker_model;
    std::string lexical_baseline = "fts-bm25 + fallback-cpu-trigram-v1";
    size_t      lexical_hits = 0;
    size_t      dense_hits = 0;
    size_t      documents_indexed = 0;
    size_t      reranked = 0;
    bool        rerank_applied = false;
    std::string error;

    server_memory_archive::json to_json() const;
};

// Retrieval over one archive conversation branch. Never throws; a model or
// archive failure degrades to the labeled lexical baseline and is recorded in
// the receipt.
std::vector<server_memory_archive::search_hit> search(
        server_memory_archive::archive & archive,
        const server_memory_archive::identity & id,
        const std::string & branch_id,
        const std::string & query,
        const std::set<std::string> & excluded_source_ids,
        size_t limit,
        const model_binding & models,
        const options & opts,
        receipt & out);

} // namespace server_embedding_retrieval
