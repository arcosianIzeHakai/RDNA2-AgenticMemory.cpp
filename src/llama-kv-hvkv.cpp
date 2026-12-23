#include "llama-kv-hvkv.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <random>

namespace server_hvkv {

namespace {

bool fail(std::string * error, const char * message) {
    if (error) *error = message;
    return false;
}

size_t page_of(size_t row, size_t page_rows) { return row / page_rows; }

size_t rows_in_page(const block_header & h, size_t page) {
    const size_t begin = page * h.page_rows;
    return std::min<size_t>(h.page_rows, size_t(h.rows) - begin);
}

// Deterministic seeded random hyperplane matrix [hv_dim][head_dim], each row
// unit-normalized so the projection preserves scale.
std::vector<float> projection_matrix(uint32_t seed, size_t hv_dim, size_t head_dim) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> matrix(hv_dim * head_dim);
    for (auto & x : matrix) x = normal(rng);
    for (size_t r = 0; r < hv_dim; ++r) {
        double norm = 0.0;
        for (size_t d = 0; d < head_dim; ++d) {
            const double x = matrix[r * head_dim + d];
            norm += x * x;
        }
        norm = std::sqrt(norm);
        if (norm > 0.0) {
            for (size_t d = 0; d < head_dim; ++d) matrix[r * head_dim + d] = float(double(matrix[r * head_dim + d]) / norm);
        }
    }
    return matrix;
}

size_t coarse_dim_of(const block_header & h) {
    return h.projection == uint8_t(projection_kind::hyperplane) ? h.hv_dim : h.head_dim;
}

// Exact softmax attention over an ascending row subset.
void attention_rows(const block & in, const std::vector<float> & query,
        const std::vector<size_t> & rows, std::vector<float> & out,
        std::vector<float> * weights) {
    const size_t head_dim = in.header.head_dim;
    out.assign(head_dim, 0.0f);
    if (weights) weights->assign(rows.size(), 0.0f);
    if (rows.empty()) return;
    std::vector<double> scores(rows.size(), 0.0);
    double max_score = -std::numeric_limits<double>::infinity();
    for (size_t s = 0; s < rows.size(); ++s) {
        double dot = 0.0;
        for (size_t d = 0; d < head_dim; ++d) dot += double(in.k[rows[s] * head_dim + d]) * query[d];
        scores[s] = dot;
        max_score = std::max(max_score, dot);
    }
    double sum = 0.0;
    for (auto & score : scores) {
        score = std::exp(score - max_score);
        sum += score;
    }
    for (size_t s = 0; s < rows.size(); ++s) {
        const double p = sum > 0.0 ? scores[s] / sum : 0.0;
        if (weights) (*weights)[s] = float(p);
        for (size_t d = 0; d < head_dim; ++d) out[d] += float(p * double(in.v[rows[s] * head_dim + d]));
    }
}

} // namespace

bool validate(const block & in, std::string * error) {
    const block_header & h = in.header;
    if (h.magic != kBlockMagic) return fail(error, "bad magic");
    if (h.version != kBlockVersion) {
        if (h.version == 1) {
            return fail(error, "version 1 blocks are not supported: the coarse level was mean-only, re-encode");
        }
        return fail(error, "unsupported version");
    }
    if (h.rows == 0) return fail(error, "no rows");
    if (h.head_dim == 0) return fail(error, "no head_dim");
    if (h.page_rows == 0) return fail(error, "no page_rows");
    if (h.projection != uint8_t(projection_kind::mean) &&
            h.projection != uint8_t(projection_kind::hyperplane)) {
        return fail(error, "unknown projection kind");
    }
    if (h.projection == uint8_t(projection_kind::hyperplane) && h.hv_dim == 0) {
        return fail(error, "no hv_dim");
    }
    const size_t pages = (size_t(h.rows) + h.page_rows - 1) / h.page_rows;
    if (h.pages != pages) return fail(error, "page count mismatch");
    if (h.top_k == 0 || h.top_k > h.pages) return fail(error, "top_k must be 1..pages");
    if (in.k.size() != size_t(h.rows) * h.head_dim || in.v.size() != in.k.size()) {
        return fail(error, "fine payload size mismatch");
    }
    if (in.k_coarse.size() != size_t(h.pages) * coarse_dim_of(h) ||
            in.v_coarse.size() != size_t(h.pages) * h.head_dim) {
        return fail(error, "coarse payload size mismatch");
    }
    return true;
}

bool encode(const std::vector<std::vector<float>> & k, const std::vector<std::vector<float>> & v,
        size_t page_rows, size_t top_k, block & out, std::string * error) {
    return encode(k, v, page_rows, top_k, config{}, out, error);
}

bool encode(const std::vector<std::vector<float>> & k, const std::vector<std::vector<float>> & v,
        size_t page_rows, size_t top_k, const config & cfg, block & out, std::string * error) {
    out = {};
    if (k.empty()) return fail(error, "no rows");
    if (k.size() != v.size()) return fail(error, "K/V row count mismatch");
    if (page_rows == 0) return fail(error, "no page_rows");
    const size_t head_dim = k.front().size();
    if (head_dim == 0) return fail(error, "rows must be non-empty");
    for (size_t r = 0; r < k.size(); ++r) {
        if (k[r].size() != head_dim || v[r].size() != head_dim) {
            return fail(error, "row dimension mismatch");
        }
    }
    const size_t pages = (k.size() + page_rows - 1) / page_rows;
    if (top_k == 0 || top_k > pages) return fail(error, "top_k must be 1..pages");
    if (cfg.projection != projection_kind::mean && cfg.projection != projection_kind::hyperplane) {
        return fail(error, "unknown projection kind");
    }
    if (cfg.projection == projection_kind::hyperplane && cfg.hv_dim == 0) {
        return fail(error, "no hv_dim");
    }

    out.header.rows = uint32_t(k.size());
    out.header.head_dim = uint32_t(head_dim);
    out.header.page_rows = uint32_t(page_rows);
    out.header.pages = uint32_t(pages);
    out.header.top_k = uint32_t(top_k);
    out.header.projection = uint8_t(cfg.projection);
    out.header.hv_dim = cfg.projection == projection_kind::hyperplane ? cfg.hv_dim : 0;
    out.header.projection_seed = cfg.seed;
    out.k.resize(k.size() * head_dim);
    out.v.resize(k.size() * head_dim);
    std::vector<float> mean_k(pages * head_dim, 0.0f);
    out.v_coarse.assign(pages * head_dim, 0.0f);
    for (size_t r = 0; r < k.size(); ++r) {
        for (size_t d = 0; d < head_dim; ++d) {
            out.k[r * head_dim + d] = k[r][d];
            out.v[r * head_dim + d] = v[r][d];
            mean_k[page_of(r, page_rows) * head_dim + d] += k[r][d];
            out.v_coarse[page_of(r, page_rows) * head_dim + d] += v[r][d];
        }
    }
    for (size_t p = 0; p < pages; ++p) {
        const float inv = 1.0f / float(rows_in_page(out.header, p));
        for (size_t d = 0; d < head_dim; ++d) {
            mean_k[p * head_dim + d] *= inv;
            out.v_coarse[p * head_dim + d] *= inv;
        }
    }
    // Coarse K: the plain mean, or its seeded hyperplane projection.
    if (cfg.projection == projection_kind::mean) {
        out.k_coarse = std::move(mean_k);
    } else {
        const auto matrix = projection_matrix(cfg.seed, cfg.hv_dim, head_dim);
        out.k_coarse.assign(pages * size_t(cfg.hv_dim), 0.0f);
        for (size_t p = 0; p < pages; ++p) {
            for (size_t r = 0; r < cfg.hv_dim; ++r) {
                double sum = 0.0;
                for (size_t d = 0; d < head_dim; ++d) {
                    sum += double(matrix[r * head_dim + d]) * mean_k[p * head_dim + d];
                }
                out.k_coarse[p * size_t(cfg.hv_dim) + r] = float(sum);
            }
        }
    }
    return true;
}

bool decode_rows(const block & in, std::vector<std::vector<float>> & k_out,
        std::vector<std::vector<float>> & v_out, std::string * error) {
    k_out.clear();
    v_out.clear();
    if (!validate(in, error)) return false;
    const size_t head_dim = in.header.head_dim;
    k_out.resize(in.header.rows, std::vector<float>(head_dim, 0.0f));
    v_out.resize(in.header.rows, std::vector<float>(head_dim, 0.0f));
    for (size_t r = 0; r < in.header.rows; ++r) {
        for (size_t d = 0; d < head_dim; ++d) {
            k_out[r][d] = in.k[r * head_dim + d];
            v_out[r][d] = in.v[r * head_dim + d];
        }
    }
    return true;
}

bool attention_two_level(const block & in, const std::vector<float> & query, size_t top_k,
        two_level_result & out, std::string * error) {
    out = {};
    if (!validate(in, error)) return false;
    if (top_k == 0) return fail(error, "top_k must be >= 1");
    if (query.size() != in.header.head_dim) return fail(error, "query width mismatch");
    const size_t head_dim = in.header.head_dim;
    const size_t pages = in.header.pages;

    // Coarse pass: one score per page summary. For the hyperplane projection
    // the query is projected with the same seeded matrix and the score is the
    // projected dot product over hv_dim.
    std::vector<float> query_projected;
    if (in.header.projection == uint8_t(projection_kind::hyperplane)) {
        const auto matrix = projection_matrix(in.header.projection_seed, in.header.hv_dim, head_dim);
        query_projected.assign(in.header.hv_dim, 0.0f);
        for (size_t r = 0; r < in.header.hv_dim; ++r) {
            double sum = 0.0;
            for (size_t d = 0; d < head_dim; ++d) sum += double(matrix[r * head_dim + d]) * query[d];
            query_projected[r] = float(sum);
        }
    }
    const size_t coarse_dim = coarse_dim_of(in.header);
    std::vector<std::pair<double, size_t>> scored(pages);
    for (size_t p = 0; p < pages; ++p) {
        double dot = 0.0;
        if (in.header.projection == uint8_t(projection_kind::hyperplane)) {
            for (size_t r = 0; r < in.header.hv_dim; ++r) {
                dot += double(query_projected[r]) * in.k_coarse[p * coarse_dim + r];
            }
            dot /= double(in.header.hv_dim);
        } else {
            for (size_t d = 0; d < head_dim; ++d) dot += double(in.k_coarse[p * coarse_dim + d]) * query[d];
        }
        scored[p] = { dot, p };
    }
    std::sort(scored.begin(), scored.end(), [](const auto & a, const auto & b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    const size_t refined_pages = std::min(top_k, pages);
    std::vector<size_t> selected;
    for (size_t i = 0; i < refined_pages; ++i) {
        out.ranked_pages.push_back(scored[i].second);
        const size_t begin = scored[i].second * in.header.page_rows;
        for (size_t r = begin; r < begin + rows_in_page(in.header, scored[i].second); ++r) {
            selected.push_back(r);
        }
    }
    std::sort(selected.begin(), selected.end());

    // Fine pass: exact attention over the selected rows only.
    attention_rows(in, query, selected, out.out, &out.weights);
    out.refined_rows = selected;

    out.accounting.header_bytes = kSerializedHeaderBytes;
    out.accounting.coarse_bytes = uint64_t(pages) * coarse_dim * sizeof(float);
    out.accounting.fine_bytes = uint64_t(selected.size()) * 2 * head_dim * sizeof(float);
    out.accounting.total_bytes = out.accounting.header_bytes + out.accounting.coarse_bytes +
            out.accounting.fine_bytes;
    out.accounting.flat_bytes = kSerializedHeaderBytes +
            uint64_t(in.header.rows) * 2 * head_dim * sizeof(float);
    out.accounting.pages_scored = pages;
    out.accounting.pages_refined = refined_pages;
    out.accounting.rows_refined = selected.size();
    return true;
}

std::vector<float> attention_flat(const block & in, const std::vector<float> & query,
        std::vector<float> * weights) {
    std::vector<float> out;
    if (weights) weights->clear();
    if (in.header.head_dim == 0 || query.size() != in.header.head_dim) return out;
    if (in.k.size() != size_t(in.header.rows) * in.header.head_dim) return out;
    std::vector<size_t> all(in.header.rows);
    for (size_t r = 0; r < all.size(); ++r) all[r] = r;
    attention_rows(in, query, all, out, weights);
    return out;
}

uint64_t block_bytes(size_t rows, size_t head_dim, size_t page_rows, bool hyperplane, size_t hv_dim) {
    if (rows == 0 || head_dim == 0 || page_rows == 0) return 0;
    const size_t pages = (rows + page_rows - 1) / page_rows;
    const size_t coarse_dim = hyperplane ? hv_dim : head_dim;
    return kSerializedHeaderBytes +
            uint64_t(pages) * coarse_dim * sizeof(float) +
            uint64_t(pages) * head_dim * sizeof(float) +
            uint64_t(rows) * head_dim * 2 * sizeof(float);
}

bool page_fits(size_t rows, size_t head_dim, size_t row_bytes_k, size_t row_bytes_v,
        bool hyperplane, size_t hv_dim) {
    const uint64_t available = uint64_t(rows) * (uint64_t(row_bytes_k) + uint64_t(row_bytes_v));
    const uint64_t needed = block_bytes(rows, head_dim, rows, hyperplane, hv_dim);
    return needed != 0 && needed <= available;
}

arena::arena(size_t capacity, size_t row_dim) :
        capacity_(capacity), row_dim_(row_dim),
        data_(capacity * row_dim, 0.0f),
        generations_(capacity, 0),
        live_(capacity, 0) {
    static std::atomic<uint32_t> next_owner{1};
    owner_ = next_owner.fetch_add(1, std::memory_order_relaxed);
}

bool arena::allocate(handle & out, std::string * error) {
    out = {};
    if (capacity_ == 0) return fail(error, "arena has no capacity");
    for (size_t slot = 0; slot < capacity_; ++slot) {
        if (live_[slot]) continue;
        live_[slot] = 1;
        ++used_;
        out.owner = owner_;
        out.slot = uint32_t(slot);
        out.generation = generations_[slot];
        return true;
    }
    return fail(error, "arena is full");
}

bool arena::release(handle h, std::string * error) {
    if (!valid(h)) return fail(error, "unknown or stale arena handle");
    live_[h.slot] = 0;
    ++generations_[h.slot];
    --used_;
    return true;
}

bool arena::valid(handle h) const {
    return h.owner == owner_ && h.slot < capacity_ && live_[h.slot] != 0 &&
            generations_[h.slot] == h.generation;
}

const float * arena::get(handle h) const {
    return valid(h) ? data_.data() + size_t(h.slot) * row_dim_ : nullptr;
}

float * arena::get(handle h) {
    return valid(h) ? data_.data() + size_t(h.slot) * row_dim_ : nullptr;
}

bool detach_coarse(block & in, arena & coarse_k, arena & coarse_v,
        std::vector<arena::handle> & k_pages, std::vector<arena::handle> & v_pages,
        std::string * error) {
    k_pages.clear();
    v_pages.clear();
    if (!validate(in, error)) return false;
    const size_t pages = in.header.pages;
    if (coarse_k.row_dim() != coarse_dim_of(in.header) || coarse_v.row_dim() != in.header.head_dim) {
        return fail(error, "arena row width mismatch");
    }
    if (coarse_k.capacity() - coarse_k.used() < pages ||
            coarse_v.capacity() - coarse_v.used() < pages) {
        return fail(error, "arena has no room for the coarse level");
    }
    for (size_t p = 0; p < pages; ++p) {
        arena::handle hk, hv;
        if (!coarse_k.allocate(hk, error) || !coarse_v.allocate(hv, error)) {
            for (const auto & h : k_pages) coarse_k.release(h, nullptr);
            for (const auto & h : v_pages) coarse_v.release(h, nullptr);
            k_pages.clear();
            v_pages.clear();
            return false;
        }
        std::copy_n(in.k_coarse.data() + p * coarse_k.row_dim(), coarse_k.row_dim(), coarse_k.get(hk));
        std::copy_n(in.v_coarse.data() + p * coarse_v.row_dim(), coarse_v.row_dim(), coarse_v.get(hv));
        k_pages.push_back(hk);
        v_pages.push_back(hv);
    }
    in.k_coarse.clear();
    in.v_coarse.clear();
    return true;
}

bool reattach_coarse(block & in, const arena & coarse_k, const arena & coarse_v,
        const std::vector<arena::handle> & k_pages, const std::vector<arena::handle> & v_pages,
        std::string * error) {
    if (k_pages.size() != in.header.pages || v_pages.size() != in.header.pages) {
        return fail(error, "page handle count mismatch");
    }
    if (coarse_k.row_dim() != coarse_dim_of(in.header) || coarse_v.row_dim() != in.header.head_dim) {
        return fail(error, "arena row width mismatch");
    }
    std::vector<float> k_coarse, v_coarse;
    for (size_t p = 0; p < in.header.pages; ++p) {
        const float * pk = coarse_k.get(k_pages[p]);
        const float * pv = coarse_v.get(v_pages[p]);
        if (pk == nullptr || pv == nullptr) {
            return fail(error, "unknown or stale arena handle");
        }
        k_coarse.insert(k_coarse.end(), pk, pk + coarse_k.row_dim());
        v_coarse.insert(v_coarse.end(), pv, pv + coarse_v.row_dim());
    }
    in.k_coarse = std::move(k_coarse);
    in.v_coarse = std::move(v_coarse);
    return true;
}

bool validate_detached(const block & in, const arena & coarse_k, const arena & coarse_v,
        const std::vector<arena::handle> & k_pages, const std::vector<arena::handle> & v_pages,
        std::string * error) {
    const block_header & h = in.header;
    if (h.magic != kBlockMagic) return fail(error, "bad magic");
    if (h.version != kBlockVersion) return fail(error, "unsupported version");
    if (h.rows == 0) return fail(error, "no rows");
    if (h.head_dim == 0) return fail(error, "no head_dim");
    if (h.page_rows == 0) return fail(error, "no page_rows");
    const size_t pages = (size_t(h.rows) + h.page_rows - 1) / h.page_rows;
    if (h.pages != pages) return fail(error, "page count mismatch");
    if (h.top_k == 0 || h.top_k > h.pages) return fail(error, "top_k must be 1..pages");
    if (in.k.size() != size_t(h.rows) * h.head_dim || in.v.size() != in.k.size()) {
        return fail(error, "fine payload size mismatch");
    }
    if (!in.k_coarse.empty() || !in.v_coarse.empty()) {
        return fail(error, "coarse level is still in the block");
    }
    if (k_pages.size() != pages || v_pages.size() != pages) {
        return fail(error, "page handle count mismatch");
    }
    if (coarse_k.row_dim() != coarse_dim_of(h) || coarse_v.row_dim() != h.head_dim) {
        return fail(error, "arena row width mismatch");
    }
    for (size_t p = 0; p < pages; ++p) {
        if (!coarse_k.valid(k_pages[p]) || !coarse_v.valid(v_pages[p])) {
            return fail(error, "unknown or stale arena handle");
        }
    }
    return true;
}

bool attention_two_level_arena_query(const block & in, const arena & coarse_k, const arena & coarse_v,
        const std::vector<arena::handle> & k_pages, const std::vector<arena::handle> & v_pages,
        const std::vector<float> & query, size_t top_k, two_level_result & out,
        std::string * error) {
    out = {};
    if (!validate_detached(in, coarse_k, coarse_v, k_pages, v_pages, error)) return false;
    if (query.size() != in.header.head_dim) return fail(error, "query width mismatch");
    if (top_k == 0) return fail(error, "top_k must be >= 1");
    const size_t head_dim = in.header.head_dim;
    const size_t pages = in.header.pages;

    // Coarse pass over the arena-owned second level.
    std::vector<float> query_projected;
    if (in.header.projection == uint8_t(projection_kind::hyperplane)) {
        const auto matrix = projection_matrix(in.header.projection_seed, in.header.hv_dim, head_dim);
        query_projected.assign(in.header.hv_dim, 0.0f);
        for (size_t r = 0; r < in.header.hv_dim; ++r) {
            double sum = 0.0;
            for (size_t d = 0; d < head_dim; ++d) sum += double(matrix[r * head_dim + d]) * query[d];
            query_projected[r] = float(sum);
        }
    }
    std::vector<std::pair<double, size_t>> scored(pages);
    for (size_t p = 0; p < pages; ++p) {
        const float * ck = coarse_k.get(k_pages[p]);
        if (ck == nullptr) return fail(error, "unknown or stale arena handle");
        double dot = 0.0;
        if (in.header.projection == uint8_t(projection_kind::hyperplane)) {
            for (size_t r = 0; r < in.header.hv_dim; ++r) dot += double(query_projected[r]) * ck[r];
            dot /= double(in.header.hv_dim);
        } else {
            for (size_t d = 0; d < head_dim; ++d) dot += double(ck[d]) * query[d];
        }
        scored[p] = { dot, p };
    }
    std::sort(scored.begin(), scored.end(), [](const auto & a, const auto & b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    const size_t refined_pages = std::min(top_k, pages);
    std::vector<size_t> selected;
    for (size_t i = 0; i < refined_pages; ++i) {
        out.ranked_pages.push_back(scored[i].second);
        const size_t begin = scored[i].second * in.header.page_rows;
        for (size_t r = begin; r < begin + rows_in_page(in.header, scored[i].second); ++r) {
            selected.push_back(r);
        }
    }
    std::sort(selected.begin(), selected.end());

    attention_rows(in, query, selected, out.out, &out.weights);
    out.refined_rows = selected;

    // Second-level bytes read from the arena, V rows included once refined.
    const size_t coarse_dim = coarse_dim_of(in.header);
    out.accounting.header_bytes = kSerializedHeaderBytes;
    out.accounting.coarse_bytes = uint64_t(pages) * coarse_dim * sizeof(float);
    out.accounting.fine_bytes = uint64_t(selected.size()) * 2 * head_dim * sizeof(float);
    out.accounting.total_bytes = out.accounting.header_bytes + out.accounting.coarse_bytes +
            out.accounting.fine_bytes;
    out.accounting.flat_bytes = kSerializedHeaderBytes +
            uint64_t(in.header.rows) * 2 * head_dim * sizeof(float);
    out.accounting.pages_scored = pages;
    out.accounting.pages_refined = refined_pages;
    out.accounting.rows_refined = selected.size();
    return true;
}

bool attention_two_level_arena(const block & in, const arena & coarse_k, const arena & coarse_v,
        const std::vector<arena::handle> & k_pages, const std::vector<arena::handle> & v_pages,
        size_t query_row, size_t top_k, two_level_result & out, std::string * error) {
    if (!validate_detached(in, coarse_k, coarse_v, k_pages, v_pages, error)) return false;
    if (query_row >= in.header.rows) return fail(error, "query row out of range");
    const size_t head_dim = in.header.head_dim;
    const std::vector<float> query(in.k.begin() + query_row * head_dim,
            in.k.begin() + (query_row + 1) * head_dim);
    return attention_two_level_arena_query(in, coarse_k, coarse_v, k_pages, v_pages, query,
            top_k, out, error);
}

} // namespace server_hvkv

