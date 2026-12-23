#include "server-embedding-retrieval.h"

#include <algorithm>
#include <cmath>
#include <map>

namespace server_embedding_retrieval {

server_memory_archive::json receipt::to_json() const {
    return server_memory_archive::json{
        {"mode", mode},
        {"embedding_model", embedding_model},
        {"embedding_space", embedding_space},
        {"reranker_model", reranker_model},
        {"lexical_baseline", lexical_baseline},
        {"lexical_hits", lexical_hits},
        {"dense_hits", dense_hits},
        {"documents_indexed", documents_indexed},
        {"reranked", reranked},
        {"rerank_applied", rerank_applied},
        {"error", error},
    };
}

namespace {

std::string clip_utf8(const std::string & value, size_t max_bytes) {
    if (value.size() <= max_bytes) return value;
    size_t n = max_bytes;
    while (n > 0 && (static_cast<unsigned char>(value[n]) & 0xC0) == 0x80) --n;
    return value.substr(0, n);
}

std::string default_space(const model_binding & models) {
    if (!models.embedding_space.empty()) return models.embedding_space;
    return "cpu-embed:" + (models.embedding_model_id.empty() ? std::string("unknown") : models.embedding_model_id);
}

} // namespace

std::vector<server_memory_archive::search_hit> search(
        server_memory_archive::archive & archive,
        const server_memory_archive::identity & id,
        const std::string & branch_id,
        const std::string & query,
        const std::set<std::string> & excluded_source_ids,
        size_t limit,
        const model_binding & models,
        const options & opts,
        receipt & out) {
    out = {};
    out.embedding_model = models.embedding_model_id;
    out.reranker_model = models.reranker_model_id;
    out.embedding_space = default_space(models);
    std::vector<server_memory_archive::search_hit> result;
    if (!id || branch_id.empty() || query.empty() || limit == 0) {
        out.error = "retrieval requires a durable identity, branch and query";
        return result;
    }

    std::string error;
    const size_t lexical_depth = std::max(opts.lexical_depth, limit);
    auto lexical = archive.search(id, branch_id, query, excluded_source_ids, lexical_depth, error);
    out.lexical_hits = lexical.size();
    if (!error.empty()) out.error = error;

    struct merged {
        server_memory_archive::search_hit hit;
        double score = 0.0;
        bool from_lexical = false;
        bool from_dense = false;
        bool reranked = false;
    };
    std::map<std::string, merged> by_source;

    bool semantic = false;
    std::vector<float> query_vec;
    if (models.embed && models.embed(query, query_vec) && !query_vec.empty()) {
        semantic = true;
        out.mode = "semantic";
        // Index the bounded lexical candidates into the labeled CPU space
        // before searching it, so the first query already has vectors to rank.
        auto index_source = [&](const std::string & source_id, const std::string & text) {
            if (text.empty()) return;
            server_memory_archive::source_embedding existing;
            std::string lookup_error;
            if (archive.get_source_embedding(id, branch_id, out.embedding_space, source_id,
                    existing, lookup_error) && !existing.values.empty()) {
                return;
            }
            std::vector<float> doc_vec;
            if (!models.embed(clip_utf8(text, opts.doc_max_bytes), doc_vec) || doc_vec.empty()) {
                return;
            }
            server_memory_archive::source_embedding record;
            record.source_id = source_id;
            record.space_id = out.embedding_space;
            record.dim = static_cast<int32_t>(doc_vec.size());
            record.dtype = 1; // f16 storage
            record.n_tokens = static_cast<int64_t>(text.size());
            record.values = std::move(doc_vec);
            std::string store_error;
            if (archive.put_source_embedding(id, branch_id, record, opts.cap_bytes, store_error)) {
                ++out.documents_indexed;
            } else if (out.error.empty()) {
                out.error = store_error;
            }
        };
        for (const auto & hit : lexical) index_source(hit.source_id, hit.text);
        // Incremental branch coverage: without prefill capture the lexical
        // candidates are the only records we know, so a paraphrase with no
        // keyword overlap would never see the record it means. The bounded
        // scan fills the same labeled space over successive searches (vectors
        // persist in the archive), and every source is embedded at most once.
        if (opts.index_branch_sources > 0) {
            std::string scan_error;
            auto scan = archive.open_source_scan(id, branch_id, scan_error);
            size_t indexed_this_call = 0;
            while (scan && indexed_this_call < opts.index_branch_sources) {
                std::vector<server_memory_archive::source_metadata> page;
                bool done = false;
                if (!scan->next(256, page, done, scan_error)) break;
                for (const auto & meta : page) {
                    if (indexed_this_call >= opts.index_branch_sources) break;
                    server_memory_archive::source_embedding existing;
                    std::string lookup_error;
                    if (archive.get_source_embedding(id, branch_id, out.embedding_space, meta.source_id,
                            existing, lookup_error) && !existing.values.empty()) {
                        continue;
                    }
                    server_memory_archive::text_range range;
                    std::string read_error;
                    if (!archive.get_text_range(id, branch_id, meta.source_id, 0,
                            opts.doc_max_bytes, range, read_error) || range.text.empty()) {
                        continue;
                    }
                    const size_t before = out.documents_indexed;
                    index_source(meta.source_id, range.text);
                    if (out.documents_indexed != before) ++indexed_this_call;
                }
                if (done) break;
            }
        }
        std::string dense_error;
        const size_t max_scan = std::min<size_t>(std::max<size_t>(opts.dense_depth * 64, 1024), 8192);
        const auto dense = archive.search_source_embeddings(id, out.embedding_space, query_vec,
                opts.dense_depth, max_scan, dense_error);
        out.dense_hits = dense.size();
        if (!dense_error.empty() && out.error.empty()) out.error = dense_error;
        for (const auto & match : dense) {
            // Vectors are normalized; a non-positive cosine carries no relevance.
            if (!(match.score > 0.0)) continue;
            auto & item = by_source[match.source_id];
            item.hit.source_id = match.source_id;
            item.score += opts.alpha * match.score;
            item.from_dense = true;
        }
    }

    for (size_t i = 0; i < lexical.size(); ++i) {
        const double rank_score = 1.0 - static_cast<double>(i) / static_cast<double>(std::max<size_t>(lexical.size(), 1));
        auto & item = by_source[lexical[i].source_id];
        item.hit = lexical[i];
        item.score += (1.0 - (semantic ? opts.alpha : 0.0)) * rank_score;
        item.from_lexical = true;
    }

    std::vector<merged> ordered;
    ordered.reserve(by_source.size());
    for (auto & pair : by_source) {
        auto & item = pair.second;
        if (!semantic) {
            item.hit.rank_source = "lexical_baseline";
        } else {
            item.hit.rank_source = item.from_lexical && item.from_dense ? "hybrid"
                    : item.from_dense ? "dense" : "fts";
        }
        ordered.push_back(std::move(item));
    }
    std::sort(ordered.begin(), ordered.end(), [](const merged & a, const merged & b) {
        if (a.score != b.score) return a.score > b.score;
        return a.hit.source_id < b.hit.source_id;
    });

    // Reranker stage: the real CPU cross-encoder re-orders the top candidates.
    // It only ever sees bounded document text; a failure leaves the blend order.
    if (opts.rerank_stage && models.rerank && !ordered.empty()) {
        const size_t top = std::min(opts.rerank_top_n, ordered.size());
        std::vector<std::string> documents;
        documents.reserve(top);
        std::vector<size_t> positions;
        positions.reserve(top);
        for (size_t i = 0; i < top; ++i) {
            std::string text = ordered[i].hit.text;
            if (text.empty()) {
                server_memory_archive::text_range range;
                std::string read_error;
                if (archive.get_text_range(id, branch_id, ordered[i].hit.source_id, 0,
                        opts.doc_max_bytes, range, read_error)) {
                    text = range.text;
                    ordered[i].hit.text = text;
                }
            }
            if (text.empty()) continue;
            documents.push_back(clip_utf8(text, opts.doc_max_bytes));
            positions.push_back(i);
        }
        std::vector<float> scores;
        if (!documents.empty() && models.rerank(query, documents, scores) &&
                scores.size() == documents.size()) {
            std::vector<size_t> order(positions.size());
            for (size_t i = 0; i < order.size(); ++i) order[i] = i;
            std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                if (scores[a] != scores[b]) return scores[a] > scores[b];
                return a < b;
            });
            std::vector<merged> reranked;
            reranked.reserve(ordered.size());
            std::vector<bool> taken(positions.size(), false);
            for (size_t slot = 0; slot < positions.size(); ++slot) {
                const size_t pick = order[slot];
                taken[pick] = true;
                auto item = ordered[positions[pick]];
                item.hit.rank_source += "+rerank";
                item.reranked = true;
                reranked.push_back(std::move(item));
            }
            for (size_t i = positions.size(); i < ordered.size(); ++i) {
                reranked.push_back(std::move(ordered[i]));
            }
            ordered = std::move(reranked);
            out.reranked = positions.size();
            out.rerank_applied = true;
        }
    }

    result.reserve(std::min(ordered.size(), limit));
    for (auto & item : ordered) {
        if (result.size() >= limit) break;
        result.push_back(std::move(item.hit));
    }
    return result;
}

} // namespace server_embedding_retrieval
