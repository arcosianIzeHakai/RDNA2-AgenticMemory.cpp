// 1241 HVKV first pure-math slice: hierarchical {coarse, fine} KV layout, the
// two-level top-k reader and its byte/error accounting. No model, no GPU.
#include "server-hvkv.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_hvkv;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return 1e30;
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, double(std::fabs(a[i] - b[i])));
    return worst;
}

int main() {
    try {
        std::string error;
        std::mt19937 rng(83);
        std::normal_distribution<float> jitter(0.0f, 0.01f);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        const size_t rows = 64;
        const size_t page_rows = 8;
        const size_t head_dim = 8;
        const size_t needle_page = 5;
        std::vector<std::vector<float>> k(rows, std::vector<float>(head_dim));
        std::vector<std::vector<float>> v(rows, std::vector<float>(head_dim));
        for (size_t r = 0; r < rows; ++r) {
            const size_t page = r / page_rows;
            k[r][0] = page == needle_page ? 4.0f : 0.02f * float(page);
            for (size_t d = 1; d < head_dim; ++d) k[r][d] = jitter(rng);
            for (size_t d = 0; d < head_dim; ++d) v[r][d] = normal(rng);
        }
        std::vector<float> query(head_dim, 0.0f);
        query[0] = 1.0f;

        // ---- encode: coarse summaries are page means, fine rows roundtrip ----
        block b;
        CHECK(encode(k, v, page_rows, 3, b, &error));
        CHECK(validate(b, &error));
        CHECK(b.header.pages == 8 && b.header.top_k == 3);
        CHECK(std::abs(b.k_coarse[needle_page * head_dim] - 4.0f) < 1e-6f);
        CHECK(std::abs(b.k_coarse[7 * head_dim] - 0.14f) < 1e-6f);
        std::vector<std::vector<float>> k_back, v_back;
        CHECK(decode_rows(b, k_back, v_back, &error));
        CHECK(k_back == k && v_back == v);
        double page0_v0 = 0.0;
        for (size_t r = 0; r < page_rows; ++r) page0_v0 += v[r][0];
        CHECK(std::abs(b.v_coarse[0] - float(page0_v0 / double(page_rows))) < 1e-6f);

        // ---- two-level selects the same top pages as exact scoring ----
        two_level_result two;
        CHECK(attention_two_level(b, query, 3, two, &error));
        CHECK(two.ranked_pages.size() == 3 && two.ranked_pages[0] == needle_page);
        // Exact page ranking from the flat attention mass.
        std::vector<float> flat_weights;
        const std::vector<float> flat = attention_flat(b, query, &flat_weights);
        std::vector<double> page_mass(8, 0.0);
        for (size_t r = 0; r < rows; ++r) page_mass[r / page_rows] += flat_weights[r];
        std::vector<size_t> exact_order(8);
        for (size_t p = 0; p < 8; ++p) exact_order[p] = p;
        std::sort(exact_order.begin(), exact_order.end(), [&](size_t a, size_t b) {
            if (page_mass[a] != page_mass[b]) return page_mass[a] > page_mass[b];
            return a < b;
        });
        CHECK(std::vector<size_t>(exact_order.begin(), exact_order.begin() + 3) == two.ranked_pages);
        // Refined rows are exactly the rows of the selected pages, ascending.
        CHECK(two.refined_rows.size() == 24);
        CHECK(std::is_sorted(two.refined_rows.begin(), two.refined_rows.end()));
        bool rows_of_selected = true;
        for (const size_t r : two.refined_rows) {
            const size_t page = r / page_rows;
            rows_of_selected = rows_of_selected &&
                    std::find(two.ranked_pages.begin(), two.ranked_pages.end(), page) != two.ranked_pages.end();
        }
        CHECK(rows_of_selected);
        double weight_sum = 0.0;
        for (const float w : two.weights) weight_sum += w;
        CHECK(two.weights.size() == 24 && std::abs(weight_sum - 1.0) < 1e-5);

        // ---- bytes read by the two-level reader beat flat ----
        CHECK(two.accounting.total_bytes == kSerializedHeaderBytes + 8 * head_dim * 4 + 24 * 2 * head_dim * 4);
        CHECK(two.accounting.flat_bytes == kSerializedHeaderBytes + rows * 2 * head_dim * 4);
        CHECK(two.accounting.total_bytes < two.accounting.flat_bytes);
        CHECK(two.accounting.pages_scored == 8 && two.accounting.pages_refined == 3);
        std::printf("hvkv bytes: two-level=%llu flat=%llu (rows refined %zu/%zu)\n",
                (unsigned long long) two.accounting.total_bytes,
                (unsigned long long) two.accounting.flat_bytes,
                two.accounting.rows_refined, rows);

        // ---- attention deviation versus flat is bounded ----
        const double deviation = max_abs_diff(two.out, flat);
        std::printf("hvkv attention |dev| top_k=3 = %.6f\n", deviation);
        CHECK(deviation <= 0.1);

        // ---- all pages refined: exactly flat ----
        two_level_result all;
        CHECK(attention_two_level(b, query, 8, all, &error));
        CHECK(all.refined_rows.size() == rows);
        // Everything refined is exact but not cheaper: the coarse pass is pure
        // overhead once the whole fine level is read.
        CHECK(all.accounting.fine_bytes == all.accounting.flat_bytes - kSerializedHeaderBytes);
        CHECK(all.accounting.total_bytes > all.accounting.flat_bytes);
        CHECK(max_abs_diff(all.out, flat) < 1e-6);
        std::vector<float> all_weights;
        attention_flat(b, query, &all_weights);
        CHECK(max_abs_diff(all.weights, all_weights) < 1e-6);

        // ---- hyperplane-projected coarse level (CPU-20) ----
        config hv;
        hv.projection = projection_kind::hyperplane;
        hv.hv_dim = 64;
        hv.seed = 7;
        block projected;
        CHECK(encode(k, v, page_rows, 3, hv, projected, &error));
        CHECK(validate(projected, &error));
        CHECK(projected.header.projection == uint8_t(projection_kind::hyperplane));
        CHECK(projected.header.hv_dim == 64 && projected.header.projection_seed == 7);
        CHECK(projected.k_coarse.size() == 8 * 64);
        CHECK(projected.v_coarse.size() == 8 * head_dim); // V coarse stays the page mean
        // Determinism: the same seed projects identically; another seed does not.
        block projected_again;
        CHECK(encode(k, v, page_rows, 3, hv, projected_again, &error));
        CHECK(projected.k_coarse == projected_again.k_coarse);
        hv.seed = 8;
        block reseeded;
        CHECK(encode(k, v, page_rows, 3, hv, reseeded, &error));
        CHECK(reseeded.k_coarse != projected.k_coarse);
        hv.seed = 7;
        // The projected ranking matches the exact mass ranking at least as well
        // as the plain mean does.
        two_level_result projected_two;
        CHECK(attention_two_level(projected, query, 3, projected_two, &error));
        const auto agreement = [](const std::vector<size_t> & a, const std::vector<size_t> & b) {
            size_t hits = 0;
            for (size_t i = 0; i < a.size() && i < b.size(); ++i) hits += a[i] == b[i] ? 1 : 0;
            return hits;
        };
        const std::vector<size_t> exact_top3(exact_order.begin(), exact_order.begin() + 3);
        std::printf("hvkv page agreement: mean=%zu projected=%zu of 3\n",
                agreement(two.ranked_pages, exact_top3), agreement(projected_two.ranked_pages, exact_top3));
        CHECK(agreement(projected_two.ranked_pages, exact_top3) >= agreement(two.ranked_pages, exact_top3));
        CHECK(projected_two.ranked_pages[0] == needle_page);
        // Byte accounting and deviation still hold for the projected layout.
        CHECK(projected_two.accounting.total_bytes < projected_two.accounting.flat_bytes);
        CHECK(max_abs_diff(projected_two.out, flat) <= 0.1);
        // An unknown projection kind is refused, and version 1 is refused explicitly.
        block bad_projection = projected;
        bad_projection.header.projection = 9;
        two_level_result refused_projection;
        CHECK(!attention_two_level(bad_projection, query, 3, refused_projection, &error));
        config bad_hv = hv;
        bad_hv.projection = projection_kind(7);
        block scratch_hv;
        CHECK(!encode(k, v, page_rows, 3, bad_hv, scratch_hv, &error));
        block legacy = b;
        legacy.header.version = 1;
        CHECK(!attention_two_level(legacy, query, 3, refused_projection, &error));

        // ---- page count rounds up for a partial last page ----
        block partial;
        CHECK(encode(std::vector<std::vector<float>>(k.begin(), k.begin() + 20),
                std::vector<std::vector<float>>(v.begin(), v.begin() + 20), page_rows, 2, partial, &error));
        CHECK(partial.header.pages == 3);
        CHECK(validate(partial, &error));
        two_level_result partial_two;
        CHECK(attention_two_level(partial, query, 2, partial_two, &error));
        CHECK(partial_two.ranked_pages[0] == 2 && partial_two.ranked_pages[1] == 1);
        CHECK(partial_two.refined_rows.size() == 12); // page 2 has 4 rows, page 1 has 8
        // The last (partial) page is summarized over its four rows.
        CHECK(std::abs(partial.k_coarse[2 * head_dim] - 0.04f) < 1e-6f);

        // ---- determinism ----
        two_level_result again;
        CHECK(attention_two_level(b, query, 3, again, &error));
        CHECK(again.ranked_pages == two.ranked_pages && again.refined_rows == two.refined_rows);
        CHECK(again.out == two.out && again.weights == two.weights);
        CHECK(again.accounting.total_bytes == two.accounting.total_bytes);

        // ---- malformed headers are refused ----
        block bad = b;
        bad.header.magic = 0;
        two_level_result refused;
        CHECK(!attention_two_level(bad, query, 3, refused, &error));
        CHECK(!error.empty());
        bad = b;
        bad.header.version = 9;
        CHECK(!attention_two_level(bad, query, 3, refused, &error));
        bad = b;
        bad.header.pages = 7;
        CHECK(!attention_two_level(bad, query, 3, refused, &error));
        bad = b;
        bad.k_coarse.pop_back();
        CHECK(!attention_two_level(bad, query, 3, refused, &error));
        bad = b;
        bad.k.pop_back();
        CHECK(!attention_two_level(bad, query, 3, refused, &error));
        CHECK(!attention_two_level(b, query, 0, refused, &error));
        CHECK(!attention_two_level(b, std::vector<float>(head_dim - 1, 0.0f), 3, refused, &error));
        block scratch;
        CHECK(!encode(k, v, 0, 3, scratch, &error)); // no page_rows
        CHECK(!encode(k, v, page_rows, 0, scratch, &error)); // top_k 0
        CHECK(!encode(k, v, page_rows, 9, scratch, &error)); // top_k > pages
        CHECK(!encode({}, {}, page_rows, 1, scratch, &error));
        CHECK(!encode(k, std::vector<std::vector<float>>(rows - 1, std::vector<float>(head_dim)), page_rows, 1, scratch, &error));

        // ---- the hierarchical block does not fit the rows it summarizes ----
        // The fine level alone is f32 K+V; a cache row stores 2 bytes (F16) or
        // 34/32 bytes (Q8_0) per value, so a page can never hold its block.
        {
            CHECK(block_bytes(page_rows, head_dim, page_rows, false, 0) ==
                  kSerializedHeaderBytes + uint64_t(head_dim) * 2 * sizeof(float) +
                  uint64_t(page_rows) * head_dim * 2 * sizeof(float));
            CHECK(block_bytes(0, head_dim, page_rows, false, 0) == 0);
            CHECK(block_bytes(page_rows, 0, page_rows, false, 0) == 0);
            // A hyperplane coarse level is smaller, but the fine level dominates.
            CHECK(block_bytes(page_rows, head_dim, page_rows, true, 2) <
                  block_bytes(page_rows, head_dim, page_rows, false, 0));
            // Deployment row width (B1-9B: 1024 values per row, 16 rows a page).
            const size_t h = 1024;
            CHECK(!page_fits(16, h, h * sizeof(uint16_t), h * sizeof(uint16_t), false, 0)); // F16 body
            CHECK(!page_fits(16, h, h / 32 * 34, h / 32 * 34, false, 0));                   // Q8_0 body
            CHECK(!page_fits(16, h, h * sizeof(uint16_t), h * sizeof(uint16_t), true, 8));  // projected coarse
            // Only an enormous per-row stride could hold the block.
            CHECK(page_fits(16, h, 8 * h, 8 * h, false, 0));
        }

        // ---- out-of-row arena (CPU-95): bounds and lifetime ----
        {
            arena ck(3, head_dim);
            arena cv(3, head_dim);
            CHECK(ck.capacity() == 3 && ck.row_dim() == head_dim && ck.used() == 0);
            arena::handle h0, h1, h2, h3;
            CHECK(ck.allocate(h0, &error));
            CHECK(ck.allocate(h1, &error));
            CHECK(ck.allocate(h2, &error));
            CHECK(ck.used() == 3);
            CHECK(!ck.allocate(h3, &error)); // full
            CHECK(!error.empty());
            CHECK(ck.valid(h0) && ck.get(h0) != nullptr);
            for (size_t d = 0; d < head_dim; ++d) ck.get(h0)[d] = float(d) + 1.0f;
            CHECK(ck.get(h0)[head_dim - 1] == float(head_dim));
            CHECK(ck.release(h1, &error));
            CHECK(!ck.valid(h1) && ck.get(h1) == nullptr);
            CHECK(!ck.release(h1, &error)); // double release refused
            CHECK(ck.allocate(h3, &error));
            CHECK(h3.slot == h1.slot && h3.generation != h1.generation);
            CHECK(ck.valid(h3) && !ck.valid(h1));
            // A handle of another arena is refused even at a live slot.
            arena other(1, head_dim);
            arena::handle oh;
            CHECK(other.allocate(oh, &error));
            CHECK(!ck.valid(oh) && ck.get(oh) == nullptr);
            CHECK(!ck.release(oh, &error));
            // Out-of-bounds and zero-capacity arenas are refused.
            arena::handle oob = h0;
            oob.slot = 9;
            CHECK(!ck.valid(oob) && ck.get(oob) == nullptr);
            arena none(0, head_dim);
            arena::handle nh;
            CHECK(!none.allocate(nh, &error));
            CHECK(none.used() == 0);
        }

        // ---- second level out of the dense row space + query-aware read ----
        {
            const size_t arows = 16;
            const size_t apage = 2;
            const size_t adim = 4;
            std::vector<std::vector<float>> ak(arows, std::vector<float>(adim, 0.0f));
            std::vector<std::vector<float>> av(arows, std::vector<float>(adim));
            for (size_t r = 0; r < arows; ++r) {
                for (size_t d = 0; d < adim; ++d) av[r][d] = normal(rng);
                ak[r][1] = 0.01f * float(r); // noise on another dim
            }
            ak[0][0] = 1.0f;            // query row 0 is e0
            ak[6][0] = ak[7][0] = 5.0f; // page 3 dominates
            block ab;
            CHECK(encode(ak, av, apage, 2, ab, &error));

            block detached = ab;
            arena ck(8, adim);
            arena cv(8, adim);
            std::vector<arena::handle> k_pages, v_pages;
            CHECK(detach_coarse(detached, ck, cv, k_pages, v_pages, &error));
            CHECK(detached.k_coarse.empty() && detached.v_coarse.empty());
            CHECK(k_pages.size() == 8 && v_pages.size() == 8);
            CHECK(ck.used() == 8 && cv.used() == 8);
            CHECK(validate_detached(detached, ck, cv, k_pages, v_pages, &error));
            CHECK(!validate(detached, &error)); // in-block validation refuses it
            // Detaching twice is refused (the coarse level is gone).
            std::vector<arena::handle> k2, v2;
            CHECK(!detach_coarse(detached, ck, cv, k2, v2, &error));

            // The query is a dense first-level row; the arena read must equal
            // the in-block reader exactly.
            const std::vector<float> row_query = ak[0];
            const std::vector<float> flat_row = attention_flat(ab, row_query);
            two_level_result arena_two;
            CHECK(attention_two_level_arena(detached, ck, cv, k_pages, v_pages, 0, 2, arena_two, &error));
            two_level_result in_block;
            CHECK(attention_two_level(ab, row_query, 2, in_block, &error));
            CHECK(arena_two.ranked_pages == in_block.ranked_pages);
            CHECK(arena_two.refined_rows == in_block.refined_rows);
            CHECK(arena_two.out == in_block.out);
            CHECK(arena_two.weights == in_block.weights);
            CHECK(arena_two.accounting.total_bytes == in_block.accounting.total_bytes);
            CHECK(arena_two.ranked_pages[0] == 3);

            // Every page refined equals the dense reference.
            two_level_result arena_all;
            CHECK(attention_two_level_arena(detached, ck, cv, k_pages, v_pages, 0, 8, arena_all, &error));
            CHECK(max_abs_diff(arena_all.out, flat_row) < 1e-6);

            // A compressed second level that keeps the ranking keeps retrieval...
            for (size_t p = 0; p < 8; ++p) {
                for (size_t d = 0; d < adim; ++d) {
                    float & x = ck.get(k_pages[p])[d];
                    x = std::round(x * 32.0f) / 32.0f;
                }
            }
            two_level_result compressed;
            CHECK(attention_two_level_arena(detached, ck, cv, k_pages, v_pages, 0, 2, compressed, &error));
            CHECK(compressed.ranked_pages[0] == 3);
            // ...while erasing it loses the dominant page and moves away from dense.
            for (size_t p = 0; p < 8; ++p) {
                for (size_t d = 0; d < adim; ++d) ck.get(k_pages[p])[d] = 0.0f;
            }
            two_level_result erased;
            CHECK(attention_two_level_arena(detached, ck, cv, k_pages, v_pages, 0, 2, erased, &error));
            CHECK(erased.ranked_pages[0] == 0); // all pages tie at zero: index order
            CHECK(max_abs_diff(erased.out, flat_row) > max_abs_diff(arena_two.out, flat_row));
            std::printf("hvkv arena |dev| exact=%.6f erased=%.6f\n",
                    max_abs_diff(arena_two.out, flat_row), max_abs_diff(erased.out, flat_row));

            // Out-of-bounds query row and top_k are refused.
            CHECK(!attention_two_level_arena(detached, ck, cv, k_pages, v_pages, arows, 2, arena_two, &error));
            CHECK(!attention_two_level_arena(detached, ck, cv, k_pages, v_pages, 0, 0, arena_two, &error));
            // A released handle is stale: refused, never read.
            CHECK(ck.release(k_pages[0], &error));
            CHECK(!validate_detached(detached, ck, cv, k_pages, v_pages, &error));
            CHECK(!attention_two_level_arena(detached, ck, cv, k_pages, v_pages, 0, 2, arena_two, &error));
            // Fewer handles than pages is refused too.
            std::vector<arena::handle> short_pages(k_pages.begin(), k_pages.end() - 1);
            CHECK(!validate_detached(detached, ck, cv, short_pages, v_pages, &error));
        }

        // ---- graph op: the CPU internal op `ggml_internal_hvkv_attn` ---------
        // Query-aware two-level masked MHA as a ggml op: the coarse level ranks
        // the pages for each query, only the fine rows of the top-k pages are
        // read, and with top_k = pages (and the causal mask) the result must
        // equal dense masked attention exactly.
        {
            const size_t hd         = 8;
            const size_t gheads     = 2;
            const size_t grows      = 16;
            const size_t gpages     = 4;
            const size_t gpage_rows = 4;
            const size_t gtokens    = 6;
            const size_t gn_past    = grows - gtokens;

            std::mt19937 grng(1241);
            std::normal_distribution<float> gn(0.0f, 0.5f);
            std::vector<std::vector<float>> gk(grows, std::vector<float>(hd));
            std::vector<std::vector<float>> gv(grows, std::vector<float>(hd));
            for (size_t r = 0; r < grows; ++r) {
                for (size_t d = 0; d < hd; ++d) {
                    gk[r][d] = gn(grng);
                    gv[r][d] = gn(grng);
                }
            }
            std::vector<std::vector<float>> gq(gtokens, std::vector<float>(hd));
            for (size_t t = 0; t < gtokens; ++t) {
                for (size_t d = 0; d < hd; ++d) gq[t][d] = gn(grng);
            }
            // make page 0 clearly dominant so the float page ranking of the graph
            // op and the double ranking of the reader are the same by construction
            for (size_t r = 0; r < gpage_rows; ++r) gk[r][0] += 3.0f;
            gq[0][0] = 3.0f;
            std::vector<std::vector<float>> gkc(gpages, std::vector<float>(hd, 0.0f));
            for (size_t r = 0; r < grows; ++r) {
                for (size_t d = 0; d < hd; ++d) gkc[r/gpage_rows][d] += gk[r][d]/float(gpage_rows);
            }

            // runs the op for n_heads/n_tokens queries; query h,t reads gq[t]
            auto run_op = [&](size_t top_k, bool causal, size_t n_heads, size_t n_tokens,
                             std::vector<float> & out) {
                ggml_init_params ip = { 8*1024*1024, nullptr, true };
                ggml_context * ctx = ggml_init(ip);
                ggml_tensor * tq = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hd, n_heads, n_tokens);
                ggml_tensor * tk = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hd, grows, n_heads);
                ggml_tensor * tv = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hd, grows, n_heads);
                ggml_tensor * tc = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hd, gpages, n_heads);
                ggml_tensor * args[] = { tq, tk, tv, tc };
                ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_F32, hd, n_heads, n_tokens, 1, args, 4,
                        nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_hvkv_attn"));
                res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = (int32_t) hd;
                res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) n_heads;
                res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = (int32_t) n_tokens;
                res->op_params[GGML_INTERNAL_OP_PARAMS + 3] = (int32_t) top_k;
                res->op_params[GGML_INTERNAL_OP_PARAMS + 4] = (int32_t) gpage_rows;
                res->op_params[GGML_INTERNAL_OP_PARAMS + 5] = causal ? 1 : 0;

                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, res);

                ggml_backend_t backend = ggml_backend_cpu_init();
                CHECK(backend != nullptr);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                CHECK(buf != nullptr);

                std::vector<float> qd(size_t(hd)*n_heads*n_tokens);
                std::vector<float> kd(size_t(hd)*grows*n_heads);
                std::vector<float> vd(size_t(hd)*grows*n_heads);
                std::vector<float> cd(size_t(hd)*gpages*n_heads);
                for (size_t h = 0; h < n_heads; ++h) {
                    for (size_t t = 0; t < n_tokens; ++t) {
                        for (size_t d = 0; d < hd; ++d) qd[d + hd*h + hd*n_heads*t] = gq[t][d];
                    }
                    for (size_t r = 0; r < grows; ++r) {
                        for (size_t d = 0; d < hd; ++d) {
                            kd[d + hd*r + hd*grows*h] = gk[r][d];
                            vd[d + hd*r + hd*grows*h] = gv[r][d];
                        }
                    }
                    for (size_t p = 0; p < gpages; ++p) {
                        for (size_t d = 0; d < hd; ++d) cd[d + hd*p + hd*gpages*h] = gkc[p][d];
                    }
                }
                ggml_backend_tensor_set(tq, qd.data(), 0, ggml_nbytes(tq));
                ggml_backend_tensor_set(tk, kd.data(), 0, ggml_nbytes(tk));
                ggml_backend_tensor_set(tv, vd.data(), 0, ggml_nbytes(tv));
                ggml_backend_tensor_set(tc, cd.data(), 0, ggml_nbytes(tc));

                CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
                out.assign(ggml_nelements(res), 0.0f);
                ggml_backend_tensor_get(res, out.data(), 0, out.size()*sizeof(float));

                ggml_backend_buffer_free(buf);
                ggml_backend_free(backend);
                ggml_free(ctx);
            };

            // dense masked attention, the reference
            auto dense_masked = [&](bool causal, size_t n_heads, size_t n_tokens, std::vector<float> & out) {
                out.assign(size_t(hd)*n_heads*n_tokens, 0.0f);
                const float scale = 1.0f/std::sqrt(float(hd));
                for (size_t h = 0; h < n_heads; ++h) {
                    for (size_t t = 0; t < n_tokens; ++t) {
                        std::vector<double> sc(grows, 0.0);
                        std::vector<char> keep(grows, 0);
                        double max = -INFINITY;
                        for (size_t r = 0; r < grows; ++r) {
                            if (causal && r > gn_past + t) continue;
                            double s = 0.0;
                            for (size_t d = 0; d < hd; ++d) s += double(gq[t][d])*gk[r][d];
                            s *= scale;
                            sc[r] = s;
                            keep[r] = 1;
                            max = std::max(max, s);
                        }
                        double sum = 0.0;
                        for (size_t r = 0; r < grows; ++r) {
                            if (!keep[r]) continue;
                            sc[r] = std::exp(sc[r] - max);
                            sum += sc[r];
                        }
                        for (size_t d = 0; d < hd; ++d) {
                            double acc = 0.0;
                            for (size_t r = 0; r < grows; ++r) {
                                if (keep[r]) acc += sc[r]/sum*gv[r][d];
                            }
                            out[d + hd*h + hd*n_heads*t] = float(acc);
                        }
                    }
                }
            };

            // (a) no refinement loss: top_k = pages equals dense masked MHA
            {
                std::vector<float> graph_out, dense_out;
                run_op(gpages, true, gheads, gtokens, graph_out);
                dense_masked(true, gheads, gtokens, dense_out);
                const double diff = max_abs_diff(graph_out, dense_out);
                CHECK(diff < 1e-5);
                std::printf("hvkv graph op |causal, top_k=pages| = %.8f\n", diff);
            }
            // ... and without the mask
            {
                std::vector<float> graph_out, dense_out;
                run_op(gpages, false, gheads, gtokens, graph_out);
                dense_masked(false, gheads, gtokens, dense_out);
                CHECK(max_abs_diff(graph_out, dense_out) < 1e-5);
            }
            // (b) query-aware: one page refined, same rows and result as the reader
            {
                std::vector<float> graph_out;
                run_op(1, false, 1, 1, graph_out);

                block rb;
                CHECK(encode(gk, gv, gpage_rows, 1, rb, &error));
                two_level_result ref;
                // the reader uses unscaled dot products; the graph op implements
                // standard scaled attention, so pre-scaling the query makes the
                // two score identically (a positive factor keeps the page ranking)
                std::vector<float> q_reader = gq[0];
                const float inv_scale = 1.0f/std::sqrt(float(hd));
                for (auto & x : q_reader) x *= inv_scale;
                CHECK(attention_two_level(rb, q_reader, 1, ref, &error));
                CHECK(ref.refined_rows.size() == gpage_rows);
                CHECK(ref.accounting.pages_refined == 1);
                CHECK(max_abs_diff(graph_out, ref.out) < 1e-5);
                std::printf("hvkv graph op |top_k=1 vs reader| = %.8f pages_refined=%zu\n",
                        max_abs_diff(graph_out, ref.out), ref.accounting.pages_refined);
            }
            // (c) the op reads fewer rows with a smaller top_k: the result moves
            // away from dense attention, while top_k = pages matches it
            {
                std::vector<float> one_page, all_pages, dense_out;
                run_op(1, false, 1, 1, one_page);
                run_op(gpages, false, 1, 1, all_pages);
                dense_masked(false, 1, 1, dense_out);
                CHECK(max_abs_diff(one_page, dense_out) > max_abs_diff(all_pages, dense_out));
            }
        }

        std::printf("PASS hvkv checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL hvkv checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
