// 126 - glance: the cheapest sufficient observation for computer use.
// Structured text first (UIA compact text, then browser DOM markdown), the
// screenshot only as the fallback. The pure selector is checked with counting
// sources (a text path must never invoke the heavier ones), the projection
// bound is checked with a long tree, and the live desktop check asserts that a
// text glance writes no PNG and captures no frame.
#include "../../tools/server/server-os-ipc.h"
#include "../../tools/server/server-media-cache.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

using namespace server_os_ipc;

namespace {

void require(bool ok, const char * reason) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", reason);
        std::exit(1);
    }
}

GlanceObservation text_obs(const std::string & text, size_t nodes = 1) {
    GlanceObservation obs;
    obs.ok = true;
    obs.text = text;
    obs.node_count = nodes;
    return obs;
}

GlanceObservation fail_obs(const std::string & error) {
    GlanceObservation obs;
    obs.error = error;
    return obs;
}

GlanceObservation shot_obs() {
    GlanceObservation obs;
    obs.ok = true;
    obs.png = { 0x89, 'P', 'N', 'G' };
    obs.width = 8;
    obs.height = 6;
    return obs;
}

} // namespace

int main() {
    // 1) UIA text wins and the heavier sources are never invoked.
    int uia_calls = 0, dom_calls = 0, shot_calls = 0;
    {
        GlanceSources sources;
        sources.uia = [&]() { ++uia_calls; return text_obs("Window \"editor\"\n  Edit \"body\"", 2); };
        sources.dom = [&]() { ++dom_calls; return text_obs("markdown"); };
        sources.screenshot = [&]() { ++shot_calls; return shot_obs(); };

        const GlanceResult res = glance_collect(sources, 4096);
        require(res.ok && res.source == "uia", "the UIA text must win");
        require(res.text == "Window \"editor\"\n  Edit \"body\"" && res.node_count == 2, "the UIA text is returned");
        require(res.png.empty(), "a text glance carries no PNG");
        require(dom_calls == 0 && shot_calls == 0, "a successful text path must not touch DOM or the screenshot");
    }

    // 2) UIA unavailable: the DOM markdown is next, still no screenshot.
    {
        GlanceSources sources;
        sources.uia = [&]() { return fail_obs("no focused element"); };
        sources.dom = [&]() { ++dom_calls; return text_obs("# page\n\nbody"); };
        sources.screenshot = [&]() { ++shot_calls; return shot_obs(); };

        const GlanceResult res = glance_collect(sources, 4096);
        require(res.ok && res.source == "dom", "the DOM markdown is the second source");
        require(res.png.empty(), "a DOM glance carries no PNG");
        require(shot_calls == 0, "the screenshot must not run when the DOM text is available");
        require(res.error.find("uia: no focused element") != std::string::npos, "the failed source is reported");
    }

    // 3) both text sources unavailable: the screenshot is the last resort.
    {
        GlanceSources sources;
        sources.uia = [&]() { return fail_obs("uia down"); };
        sources.dom = [&]() { return fail_obs("no CDP target"); };
        sources.screenshot = [&]() { ++shot_calls; return shot_obs(); };

        const GlanceResult res = glance_collect(sources, 4096);
        require(res.ok && res.source == "screenshot", "the screenshot is the fallback");
        require(res.capture_called, "the screenshot fallback reports capture_called=true");
        require(!res.png.empty() && res.width == 8 && res.height == 6, "the screenshot payload is returned");
        require(res.error.find("uia: uia down") != std::string::npos &&
                res.error.find("dom: no CDP target") != std::string::npos, "both failures are reported in order");
    }

    // 4) nothing available: a clear combined error, no partial result.
    {
        GlanceSources sources;
        sources.uia = [&]() { return fail_obs("a"); };
        sources.dom = [&]() { return fail_obs("b"); };
        sources.screenshot = [&]() { return fail_obs("c"); };
        const GlanceResult res = glance_collect(sources, 4096);
        require(!res.ok && res.source.empty() && res.error.find("screenshot: c") != std::string::npos,
                "an unavailable glance fails with the full error chain");
    }

    // 5) the text projection is bounded.
    {
        const std::string long_text(10000, 'x');
        GlanceSources sources;
        sources.uia = [&]() { return text_obs(long_text); };
        const GlanceResult res = glance_collect(sources, 512);
        require(res.ok && res.text_chars == 512 && res.truncated, "long text is truncated at max_chars");
        require(res.text.size() == 512, "the returned text is bounded");
    }

    // 6) structural tier: the second identical glance is a hit and never
    // reaches the screenshot; a changed text misses again.
    {
        GlanceStructuralCache cache(4);
        int shot_calls = 0;
        std::string text = "Window \"editor\"\n  Edit \"body\"";
        GlanceSources sources;
        sources.uia = [&]() { return text_obs(text); };
        sources.screenshot = [&]() { ++shot_calls; return shot_obs(); };

        const auto first = glance_collect(sources, 4096, &cache);
        require(first.ok && first.structural == "miss" && cache.size() == 1, "the first glance stores a miss");
        const auto second = glance_collect(sources, 4096, &cache);
        require(second.ok && second.structural == "hit", "the second identical glance is a structural hit");
        require(shot_calls == 0, "the structural hit never captures");
        require(!first.capture_called && !second.capture_called, "a text/hit glance reports capture_called=false");
        require(second.structural_key == first.structural_key, "the structural key is stable");
        require(second.text == first.text, "the cached observation is served");
        require(second.cache_hit && !first.cache_hit, "the unchanged-screen fast path marks only the hit");

        text = "Window \"editor\"\n  Edit \"other\"";
        const auto third = glance_collect(sources, 4096, &cache);
        require(third.structural == "miss" && third.structural_key != first.structural_key && !third.cache_hit, "changed text misses");
        require(cache.size() == 2, "both observations are stored");
    }

    // 7) bound eviction: the least recently used entry is dropped.
    {
        GlanceStructuralCache cache(2);
        GlanceObservation o;
        o.ok = true;
        const std::string ctx = "notepad.exe|Untitled";
        o.text = "one";   const auto k1 = GlanceStructuralCache::make_key("uia", ctx, o.text); cache.store(k1, o);
        o.text = "two";   const auto k2 = GlanceStructuralCache::make_key("uia", ctx, o.text); cache.store(k2, o);
        GlanceObservation out;
        require(cache.lookup(k1, out), "the first entry is present");
        o.text = "three"; const auto k3 = GlanceStructuralCache::make_key("uia", ctx, o.text); cache.store(k3, o);
        require(cache.size() == 2, "the cache is bounded");
        require(!cache.lookup(k2, out), "the least recently used entry was evicted");
        require(cache.lookup(k1, out) && cache.lookup(k3, out), "the recently used entries survive");
    }

    // 8) a screenshot observation is never keyed.
    {
        GlanceStructuralCache cache(4);
        GlanceSources sources;
        sources.uia = [&]() { return fail_obs("down"); };
        sources.screenshot = [&]() { return shot_obs(); };
        const auto res = glance_collect(sources, 4096, &cache);
        require(res.ok && res.source == "screenshot" && res.structural == "miss" && cache.size() == 0,
                "the screenshot fallback stores no structural entry");
    }

    // 9) sparse hint: the text path worked but returned few nodes, so the
    // caller is told the text may not be sufficient (the screenshot tool stays
    // callable either way).
    {
        GlanceSources few;
        few.uia = [&]() { return text_obs("Window \"canvas\"", 3); };
        const auto sparse = glance_collect(few, 4096);
        require(sparse.ok && sparse.source == "uia" && sparse.sparse, "few nodes set the sparse hint");

        GlanceSources rich;
        rich.uia = [&]() { return text_obs("Window \"editor\"\n  Edit\n  Button\n  List\n  Pane", 10); };
        const auto dense = glance_collect(rich, 4096);
        require(dense.ok && !dense.sparse, "a rich tree does not set the sparse hint");

        GlanceSources visual;
        visual.uia = [&]() { return fail_obs("down"); };
        visual.screenshot = [&]() { return shot_obs(); };
        const auto shot = glance_collect(visual, 4096);
        require(shot.ok && shot.source == "screenshot" && !shot.sparse, "the screenshot is never sparse");
    }

    // 10) byte-exact PNG cache for the screenshot tools: the second identical
    // screenshot is a hit, a changed one misses.
    {
        std::error_code ec;
        const auto dir = std::filesystem::temp_directory_path(ec) / "rdna2-glance-media-cache";
        std::filesystem::remove_all(dir, ec);
        server_media_cache::config cfg;
        cfg.ssd_dir = dir.u8string();
        server_media_cache::cache media(cfg);
        require(media.enabled(), "the media cache initializes on a temp dir");

        std::vector<uint8_t> png = { 0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3, 4, 5 };
        std::vector<uint8_t> out;
        require(server_media_cache::cache_png(media, png, &out) == "miss", "the first screenshot is a cache miss");
        require(server_media_cache::cache_png(media, png, &out) == "hit" && out == png,
                "the second identical screenshot is a byte-exact cache hit");
        png.back() ^= 0xFF;
        require(server_media_cache::cache_png(media, png) == "miss", "a changed screenshot misses");
        const std::vector<uint8_t> empty;
        require(server_media_cache::cache_png(media, empty) == "off", "an empty artifact is not cached");
    }

    // 11) canonicalization + source identity: dynamic fragments hash the same,
    // different pages/windows do not collide.
    {
        const std::string page_a = "<div class=\"sc-1x2y3z\" data-reactid=\"1.2.3\" nonce=\"abc123\">"
                "Time 14:35:02, id 3f2a1b4c-1111-2222-3333-444455556666</div>";
        const std::string page_b = "<div class=\"sc-9q8w7e\" data-reactid=\"9.8.7\" nonce=\"zzz999\">"
                "Time 14:35:07, id aaaa1111-1111-2222-3333-444455556666</div>";
        require(canonicalize_structural_text(page_a) == canonicalize_structural_text(page_b),
                "dynamic attributes, clock and ids are canonicalized");
        require(canonicalize_structural_text("Window A") != canonicalize_structural_text("Window B"),
                "structure changes still hash apart");

        const auto ka = GlanceStructuralCache::make_key("dom", "https://example.test/a", page_a);
        const auto kb = GlanceStructuralCache::make_key("dom", "https://example.test/a", page_b);
        require(ka == kb, "the structural key ignores the dynamic fragments");
        require(ka != GlanceStructuralCache::make_key("dom", "https://example.test/b", page_a),
                "a different URL does not collide");
        require(ka != GlanceStructuralCache::make_key("uia", "notepad.exe|Untitled", page_a),
                "a different source identity does not collide");
    }

    // 12) GUI action memo: a recurrence offers the verified action as a draft,
    // never executes it, and a failed verification invalidates the entry.
    {
        GuiActionMemo memo(2);
        const std::string ui = "ui-state-a";
        const std::string hist = GuiActionMemo::hash_history({ { "uia_invoke", {{"name", "Save"}} } });

        require(!memo.offer(ui, hist).offered, "no draft without a stored action");
        require(GuiActionMemo::hash_history({ { "uia_invoke", {{"name", "Save"}} } }) == hist,
                "the history hash is stable");
        require(GuiActionMemo::hash_history({ { "uia_invoke", {{"name", "Cancel"}} } }) != hist,
                "a different history hashes apart");

        GuiActionMemoEntry entry;
        entry.ui_state_sha256 = ui;
        entry.history_sha256  = hist;
        entry.action.tool     = "uia_invoke";
        entry.action.args     = {{"name", "Save"}};
        memo.store(entry);

        const auto draft = memo.offer(ui, hist);
        require(draft.offered && draft.action.tool == "uia_invoke" && draft.action.args["name"] == "Save",
                "the recurrence offers the verified action");
        require(!draft.to_json().value("auto_executed", true), "a draft is never executed");
        require(memo.offer(ui, hist).offered, "offering does not consume the entry");

        require(!memo.offer("ui-state-b", hist).offered, "a changed UI state does not offer");
        require(!memo.offer(ui, GuiActionMemo::hash_history({ { "uia_invoke", {{"name", "Cancel"}} } })).offered,
                "a changed history does not offer");

        require(memo.invalidate(ui, hist), "invalidate removes the entry");
        require(!memo.offer(ui, hist).offered, "an invalidated entry is not offered");

        const auto make = [](const char * state, const char * tool) {
            GuiActionMemoEntry e;
            e.ui_state_sha256 = state;
            e.history_sha256  = "h";
            e.action.tool     = tool;
            return e;
        };
        memo.store(make("ui-1", "t1"));
        memo.store(make("ui-2", "t2"));
        memo.store(make("ui-3", "t3"));
        require(memo.size() == 2, "the memo is bounded");
        require(!memo.offer("ui-1", "h").offered, "the oldest entry was evicted");
        require(memo.offer("ui-3", "h").offered, "the newest entry is present");
    }

    // 13) coordinate/selector cache: a recurrence resolves from the cache (the
    // full walk does not run again), a changed UI hash or a stale element falls
    // back to the full lookup, and the cache is bounded.
    {
        UiaSelectorCache cache(2);
        UiaElementQuery query;
        query.name = "Save";

        int verify_calls = 0;
        int full_calls = 0;
        bool element_alive = true;
        UiaResolver resolver;
        resolver.verify = [&](const UiaSelector & sel, size_t & nodes) {
            ++verify_calls;
            nodes = 4;
            return element_alive && sel.name == "Save";
        };
        resolver.full = [&](const UiaElementQuery & q, UiaSelector & out, size_t & nodes) {
            ++full_calls;
            nodes = 40;
            out.name = q.name;
            out.automation_id = "btnSave";
            out.control_type = 50000;
            return true;
        };

        UiaSelectorKey key = { "app.exe", "click Save", "ui-hash-1" };
        const auto first = resolve_uia_selector(cache, key, query, resolver);
        require(first.ok && !first.cache_hit && full_calls == 1, "the first resolve runs the full lookup");

        const auto second = resolve_uia_selector(cache, key, query, resolver);
        require(second.ok && second.cache_hit && full_calls == 1,
                "the second resolve comes from the cache - the full walk count does not increase");
        require(second.nodes_visited == 4 && second.nodes_visited < first.nodes_visited,
                "the cached verify is cheaper than the full walk");

        UiaSelectorKey changed = key;
        changed.ui_hash = "ui-hash-2";
        const auto third = resolve_uia_selector(cache, changed, query, resolver);
        require(third.ok && !third.cache_hit && full_calls == 2, "a changed UI hash runs the full lookup");

        element_alive = false;
        const auto stale = resolve_uia_selector(cache, key, query, resolver);
        require(stale.ok && !stale.cache_hit && stale.stale && full_calls == 3,
                "a stale entry falls back to the full lookup");
        element_alive = true;
        const auto refreshed = resolve_uia_selector(cache, key, query, resolver);
        require(refreshed.ok && refreshed.cache_hit && full_calls == 3, "the fallback refreshes the entry");

        require(cache.stats().stale >= 1 && cache.stats().full_lookups == 3,
                "the cache receipt counts stale entries and full lookups");

        const UiaSelectorKey k3 = { "app.exe", "click Cancel", "ui-hash-3" };
        cache.store(k3, { "Cancel", "", 50000 });
        require(cache.size() == 2, "the selector cache is bounded");
        UiaSelector out;
        require(!cache.lookup(changed, out), "the least recently used key was evicted");
    }

    // 14) action verifier: the verdict is collected asynchronously, so the
    // next step runs while the sample is pending.
    {
        ActionVerifier verifier(2);
        const auto wait_verdict = [](ActionVerifier & v, uint64_t h, int ms) {
            ActionVerifyOutcome o;
            for (int i = 0; i < ms; ++i) {
                o = v.poll(h);
                if (o.verdict != ActionVerdict::Pending) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return o;
        };

        ActionVerifyRequest req;
        req.action_label = "uia_invoke click Save";
        req.expected     = ActionExpectedEffect::Change;
        req.before_hash  = "hash-before";
        req.timeout_ms   = 5000;

        // expected change -> verified
        const uint64_t h1 = verifier.start(req, []() { return std::string("hash-after"); });
        require(h1 != 0, "the verifier starts a handle");
        require(wait_verdict(verifier, h1, 500).verdict == ActionVerdict::Verified,
                "an expected change is verified");

        // no change -> unverified
        const uint64_t h2 = verifier.start(req, []() { return std::string("hash-before"); });
        require(h2 != 0, "the second handle starts");
        require(wait_verdict(verifier, h2, 500).verdict == ActionVerdict::Unverified,
                "an unchanged state is unverified");

        // an action that expected no change but changed -> unexpected
        ActionVerifyRequest no_change = req;
        no_change.expected = ActionExpectedEffect::NoChange;
        const uint64_t h3 = verifier.start(no_change, []() { return std::string("hash-after"); });
        require(h3 != 0, "the third handle starts");
        require(wait_verdict(verifier, h3, 500).verdict == ActionVerdict::UnexpectedChange,
                "an unexpected change is classified as such");

        // timeout -> timed-out, never a hang
        ActionVerifyRequest slow = req;
        slow.timeout_ms = 30;
        const uint64_t h4 = verifier.start(slow, []() {
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            return std::string("late");
        });
        require(h4 != 0, "the slow handle starts");
        require(wait_verdict(verifier, h4, 500).verdict == ActionVerdict::TimedOut,
                "a slow sample times out instead of hanging");

        // non-blocking: the poll returns while the sample is pending and the
        // next step runs in between
        ActionVerifyRequest par = req;
        par.timeout_ms = 5000;
        const uint64_t h5 = verifier.start(par, []() {
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            return std::string("after-par");
        });
        require(h5 != 0, "the parallel handle starts");
        int next_step = 0;
        const auto t0 = std::chrono::steady_clock::now();
        const auto early = verifier.poll(h5);
        ++next_step; // the next decode step runs while the sample is pending
        const double poll_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
        require(early.verdict == ActionVerdict::Pending, "the handle is pending while the next step runs");
        require(poll_ms < 50.0, "the poll does not block on the sample");
        require(next_step == 1, "the next step ran");
        require(wait_verdict(verifier, h5, 1000).verdict == ActionVerdict::Verified,
                "the verdict is collected later");

        require(verifier.size() <= 2, "the verifier is bounded");
    }

    // 14b) 9.5 verifier matrix: empty/unavailable/throwing probes never
    // verify; TextChange is target-specific; the memo executes only after
    // binding revalidation and never double-dispatches. 9.2 observation
    // versions are independent and geometry-framed.
    {
        ActionVerifier verifier(16);
        const auto waitv = [](ActionVerifier & v, uint64_t h, int ms) {
            ActionVerifyOutcome o;
            for (int i = 0; i < ms; ++i) {
                o = v.poll(h);
                if (o.verdict != ActionVerdict::Pending) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return o;
        };
        ActionVerifyRequest base;
        base.action_label = "probe";
        base.timeout_ms = 5000;
        base.before_hash = "h-before";
        base.before_text = "hello world";

        // Legacy empty probe with NoChange expectation: unavailable, NOT verified-no-change.
        {
            ActionVerifyRequest req = base;
            req.expected = ActionExpectedEffect::NoChange;
            const uint64_t h = verifier.start(req, []() { return std::string(); });
            require(h != 0, "empty-probe verification starts");
            const auto o = waitv(verifier, h, 1000);
            require(o.verdict == ActionVerdict::Unverified && o.probe == "unavailable",
                    "an empty probe is unavailable and never verifies no-change");
        }
        // Structured unavailable probe with Change expectation.
        {
            const uint64_t h = verifier.start(base, []() {
                ProbeResult r;
                r.outcome = ProbeOutcome::Unavailable;
                r.detail = "UIA down";
                return r;
            });
            const auto o = waitv(verifier, h, 1000);
            require(o.verdict == ActionVerdict::Unverified && o.probe == "unavailable",
                    "an unavailable probe is unverified");
        }
        // Throwing probe: caught, reported, no process termination.
        {
            const uint64_t h = verifier.start(base, []() -> ProbeResult {
                throw std::runtime_error("probe boom");
            });
            const auto o = waitv(verifier, h, 1000);
            require(o.verdict == ActionVerdict::Unverified && o.probe == "failure",
                    "a throwing probe is a failed probe, not a crash");
        }
        // TextChange: structural change alone (same text) does not verify.
        {
            ActionVerifyRequest req = base;
            req.expected = ActionExpectedEffect::TextChange;
            req.target_text = "saved";
            const uint64_t h = verifier.start(req, []() {
                ProbeResult r;
                r.outcome = ProbeOutcome::Success;
                r.hash = "h-other";
                r.text = "hello world";
                return r;
            });
            require(waitv(verifier, h, 1000).verdict == ActionVerdict::Unverified,
                    "TextChange requires target text, not any structural change");
            const uint64_t h2 = verifier.start(req, []() {
                ProbeResult r;
                r.outcome = ProbeOutcome::Success;
                r.hash = "h-other";
                r.text = "hello world saved";
                return r;
            });
            require(waitv(verifier, h2, 1000).verdict == ActionVerdict::Verified,
                    "TextChange verifies when the target text appears");
        }
        // Async baseline: no sync sampling needed to start.
        {
            ActionVerifyRequest req = base;
            req.before_hash.clear();
            req.before_text.clear();
            const uint64_t h = verifier.start(req,
                    []() {
                        ProbeResult r;
                        r.outcome = ProbeOutcome::Success;
                        r.hash = "h-after";
                        r.text = "hello world";
                        return r;
                    },
                    []() {
                        ProbeResult r;
                        r.outcome = ProbeOutcome::Success;
                        r.hash = "h-before";
                        r.text = "hello world";
                        return r;
                    });
            require(h != 0, "async-baseline verification starts");
            const auto o = waitv(verifier, h, 1000);
            require(o.verdict == ActionVerdict::Verified && o.before_hash == "h-before",
                    "the async baseline supplies the before hash");
        }

        // Executing memo: bound, dispatched once, then reconciled/confirmed.
        {
            GuiActionMemo memo(8);
            GuiActionMemoEntry entry;
            entry.ui_state_sha256 = "ui-exec";
            entry.history_sha256 = "hist-exec";
            entry.action.tool = "uia_invoke";
            entry.action.args = {{"name", "Save"}};
            entry.binding.source_id = "display:0";
            entry.binding.action_state_version = 3;
            entry.binding.visual_version = 3;
            entry.binding.uia_version = 2;
            entry.binding.transform = "identity";
            memo.store(entry);

            int dispatches = 0;
            const auto dispatch_ok = [&](const GuiActionSpec &, std::string &) {
                ++dispatches;
                return true;
            };
            GuiActionBinding current = entry.binding;
            GuiActionReceipt receipt;
            require(memo.execute("ui-exec", "hist-exec", current, dispatch_ok, receipt),
                    "a bound memo executes");
            require(dispatches == 1 && receipt.state == GuiActionState::Dispatched && receipt.dispatched,
                    "the first execute dispatches exactly once");

            require(!memo.execute("ui-exec", "hist-exec", current, dispatch_ok, receipt),
                    "a second execute does not re-dispatch");
            require(dispatches == 1 && receipt.state == GuiActionState::NeedsReconcile,
                    "already-dispatched needs reconcile, never blind retry");

            require(memo.complete_verification("ui-exec", "hist-exec", true, "verified", receipt),
                    "verification completion is recorded");
            require(receipt.state == GuiActionState::Verified &&
                    memo.state_of("ui-exec", "hist-exec") == GuiActionState::Verified,
                    "the memo reaches verified state");

            // Stale binding: version moved on -> no dispatch.
            GuiActionMemoEntry stale;
            stale.ui_state_sha256 = "ui-stale";
            stale.history_sha256 = "hist-stale";
            stale.action.tool = "uia_invoke";
            stale.binding = entry.binding;
            memo.store(stale);
            GuiActionBinding moved = entry.binding;
            moved.visual_version = 99;
            moved.action_state_version = 99;
            require(!memo.execute("ui-stale", "hist-stale", moved, dispatch_ok, receipt),
                    "a stale binding refuses dispatch");
            require(dispatches == 1 && receipt.state == GuiActionState::Stale,
                    "stale is reported, not dispatched");

            // Throwing executor: outcome unknown -> needs reconcile.
            GuiActionMemoEntry boom;
            boom.ui_state_sha256 = "ui-boom";
            boom.history_sha256 = "hist-boom";
            boom.action.tool = "uia_invoke";
            boom.binding = entry.binding;
            memo.store(boom);
            const auto dispatch_boom = [](const GuiActionSpec &, std::string &) -> bool {
                throw std::runtime_error("executor died mid-dispatch");
            };
            require(!memo.execute("ui-boom", "hist-boom", current, dispatch_boom, receipt),
                    "a throwing executor does not report success");
            require(receipt.state == GuiActionState::NeedsReconcile,
                    "a mid-dispatch throw is needs-reconcile");
        }

        // Observation service: independent versions, geometry framing, health.
        {
            ObservationService observations;
            const auto make_frame = [](uint32_t w, uint32_t h, uint8_t fill) {
                ScreenFrame frame;
                frame.ok = true;
                frame.width = w;
                frame.height = h;
                frame.rgb.assign(size_t(w) * h * 3, fill);
                frame.backend = "fixture";
                frame.source_epoch = 1;
                frame.captured_unix_ms = 1000;
                return frame;
            };
            const auto first = observations.update_visual(make_frame(2, 2, 7));
            require(first.visual_version == 1 && first.healthy && !first.unchanged,
                    "the first observation is a change at version 1");
            const auto again = observations.update_visual(make_frame(2, 2, 7));
            require(again.visual_version == 1 && again.unchanged,
                    "an identical frame is unchanged at the same version");
            const auto reshaped = observations.update_visual(make_frame(4, 1, 7));
            require(reshaped.visual_version == 2 && reshaped.visual_hash != again.visual_hash,
                    "same bytes at different geometry bump the version (no geometry collision)");

            const auto uia1 = observations.update_uia("display:0", "uia-hash-1", true);
            require(uia1.uia_version == 1 && uia1.visual_version == 2,
                    "a UIA change bumps only the UIA version");
            const auto uia_same = observations.update_uia("display:0", "uia-hash-1", true);
            require(uia_same.uia_version == 1, "an identical UIA hash does not bump");

            const auto failed_probe = observations.update_uia("display:0", "", false, "UIA down");
            require(!failed_probe.healthy, "a failed UIA probe is unhealthy, not unchanged");

            const auto lost = observations.mark_unavailable("display:0", "display removed");
            require(!lost.healthy && !lost.available && lost.source_epoch == 2,
                    "source loss bumps the epoch and marks unavailable");

            const auto primed = observations.update_visual(make_frame(2, 2, 9));
            ObservationSnapshot waited;
            require(observations.wait_for_change("display:0", primed.visual_version,
                    primed.uia_version, 1, waited) == false,
                    "wait_for_change times out cleanly with no change");
        }
    }

    // 15) multi-window cache: focus switches alternate hits, a changed window
    // refreshes only itself, and the bound evicts the LRU window.
    {
        WindowObservationCache windows(2);
        int captures = 0;
        const auto capture = [&captures](const std::string & text) {
            return [&captures, text]() {
                ++captures;
                GlanceObservation o;
                o.ok = true;
                o.text = text;
                return o;
            };
        };
        GlanceObservation out;
        require(!windows.resolve("A", "h-a1", capture("a1"), out) && out.text == "a1" && captures == 1,
                "window A misses and captures first");
        require(!windows.resolve("B", "h-b1", capture("b1"), out) && out.text == "b1" && captures == 2,
                "window B misses and captures");
        require(windows.resolve("A", "h-a1", capture("a1-no"), out) && out.text == "a1" && captures == 2,
                "back to A is a hit without capture");
        require(!windows.resolve("B", "h-b2", capture("b2"), out) && out.text == "b2" && captures == 3,
                "B changed: miss and refresh");
        require(windows.resolve("A", "h-a1", capture("a1-no"), out) && out.text == "a1" && captures == 3,
                "A stays cached while B changed");
        require(windows.contains("A") && windows.contains("B") && windows.size() == 2, "both windows are cached");
        require(!windows.resolve("C", "h-c1", capture("c1"), out) && captures == 4, "window C misses");
        require(windows.size() == 2 && !windows.contains("B"), "the bound evicts the LRU window (B)");
        require(windows.contains("A") && windows.contains("C"), "recent windows survive");
    }

    // 16) live desktop: text first, no PNG, no frame captured.
    {
        BrokerPolicy policy;
        CapabilityBroker broker(policy);
        PhysicalController phys(broker);

        const uint64_t frames_before = phys.capture_stats().frames_captured;

        GlanceQuery query;
        query.max_chars = 2048;
        query.max_depth = 2;
        query.max_nodes = 32;

        const GlanceResult res = phys.glance(query);
        if (!res.ok) {
            std::printf("SKIP glance live: %s\n", res.error.c_str());
        } else {
            require(res.source == "uia" || res.source == "dom", "the live glance returns structured text");
            require(!res.text.empty() && res.text_chars <= 2048, "the live text is bounded");
            require(res.png.empty(), "the live text glance carries no PNG");
            require(res.structural == "miss" || res.structural == "hit", "the live glance reports the structural tier");
            require(!res.capture_called, "the live text glance reports capture_called=false");
            require(phys.capture_stats().frames_captured == frames_before,
                    "the live text glance must not capture a frame");

            // the controller keeps the structural cache across calls: an
            // unchanged repeat is a hit
            const GlanceResult again = phys.glance(query);
            require(again.ok, "the repeated live glance failed");
            if (again.text == res.text) {
                require(again.structural == "hit", "an identical repeat glance must be a structural hit");
            }
            require(phys.capture_stats().frames_captured == frames_before,
                    "the repeated glance must not capture a frame");

            // 128 - the explicit screenshot escape hatch stays callable after a
            // successful text glance (the text may be insufficient).
            const auto frame = phys.capture_screen_rgb();
            require(frame.ok && frame.width > 0 && frame.height > 0,
                    "the explicit screenshot must stay callable after a successful glance");

            std::printf("live glance: source=%s context='%s' chars=%zu nodes=%zu sparse=%d structural=%s/%s capture_called=%d/%d\n",
                    res.source.c_str(), res.structural_context.c_str(), res.text_chars, res.node_count,
                    int(res.sparse), res.structural.c_str(), again.structural.c_str(),
                    int(res.capture_called), int(again.capture_called));
            std::printf("explicit screenshot after glance: %ux%u backend=%s\n",
                    frame.width, frame.height, frame.backend.c_str());
        }
    }

    // 17) Lane D - window selector matcher + frame identity header (pure).
    {
        WindowSelector by_title;
        by_title.title = "notepad";
        require(uia_window_selector_matches(by_title, "fix10-notepad.txt - Notepad", 4242, "777"),
                "title substring matches case-insensitively");
        require(!uia_window_selector_matches(by_title, "OpenCode", 4242, "777"),
                "a different title does not match");
        WindowSelector by_pid;
        by_pid.pid = 4242;
        require(uia_window_selector_matches(by_pid, "anything", 4242, "1"), "pid matches");
        require(!uia_window_selector_matches(by_pid, "anything", 99, "1"), "wrong pid does not match");
        WindowSelector by_hwnd;
        by_hwnd.hwnd = "777";
        require(uia_window_selector_matches(by_hwnd, "x", 1, "777"), "hwnd matches");
        require(!uia_window_selector_matches(by_hwnd, "x", 1, "778"), "wrong hwnd does not match");
        WindowSelector combined;
        combined.title = "notepad";
        combined.pid = 4242;
        require(uia_window_selector_matches(combined, "NOTEPAD", 4242, "9"), "combined selector matches");
        require(!uia_window_selector_matches(combined, "NOTEPAD", 5, "9"),
                "combined selector requires every set field");
        require(!by_title.has_any() == false, "a set selector reports has_any");

        const std::string desktop = frame_identity_header("display:0", 2560, 1440, "rgb24");
        const std::string window = frame_identity_header("window:777", 2560, 1440, "rgb24");
        const std::string reshaped = frame_identity_header("display:0", 1440, 2560, "rgb24");
        require(desktop != window, "desktop and window sources frame apart");
        require(desktop != reshaped, "same bytes at different geometry frame apart");
        require(frame_identity_header("display:0", 2560, 1440, "rgb24") == desktop,
                "the frame identity header is stable");
        require(window_selector_describe(combined).find("window_title~notepad") != std::string::npos &&
                window_selector_describe(combined).find("window_pid=4242") != std::string::npos,
                "the selector describe echoes the request");
    }

    // 18) Lane D - live targeted failures are explicit (never a focused or
    // desktop substitution), and a targeted capture of a stationary window
    // repeats with identical frame identity when the window exists.
    {
        BrokerPolicy policy;
        CapabilityBroker broker(policy);
        PhysicalController phys(broker);
        const uint64_t frames_before = phys.capture_stats().frames_captured;

        GlanceQuery bogus;
        bogus.window.title = "rdna2-no-such-window-xyzzy";
        const GlanceResult res = phys.glance(bogus);
        require(!res.ok, "an unresolved targeted glance fails");
        require(res.error.find("window_target_not_found") != std::string::npos,
                "the targeted glance failure names window_target_not_found");
        require(!res.capture_called, "a failed targeted glance captures nothing");
        require(res.requested_window.find("rdna2-no-such-window-xyzzy") != std::string::npos,
                "the targeted glance echoes the request");
        require(phys.capture_stats().frames_captured == frames_before,
                "a failed targeted glance takes no frame");

        WindowSelector desktop_sel;
        desktop_sel.title = "Program Manager";
        const ScreenFrame first = phys.capture_window_rgb(desktop_sel);
        if (!first.ok) {
            std::printf("SKIP window capture live: %s\n", first.error.c_str());
        } else {
            require(first.source_id.rfind("window:", 0) == 0, "the window frame names its source");
            require(first.captures_total == frames_before + 1, "the window capture is counted");
            const ScreenFrame second = phys.capture_window_rgb(desktop_sel);
            require(second.ok, "the second targeted window capture succeeds");
            require(frame_identity_header(first.source_id, first.width, first.height, first.pixel_format) ==
                    frame_identity_header(second.source_id, second.width, second.height, second.pixel_format),
                    "the stationary window identity repeats");
            require(first.rgb == second.rgb, "the stationary window pixels repeat byte-identically");
            require(second.captures_total == first.captures_total + 1,
                    "the second window capture is counted truthfully");
            std::printf("live window capture: %s %ux%u captures_total=%llu\n",
                        first.source_id.c_str(), first.width, first.height,
                        static_cast<unsigned long long>(second.captures_total));
        }
    }

    // 19) Lane F - cross-instance recurrence: the structural identity is
    // stable proc|title (HWND/pid live only in reported fields), so a
    // recreated window with the same title and text hits the prior key,
    // while a different title misses.
    {
        const std::string ctx = "Notepad.exe|fix11-notepad.txt - Notepad";
        const std::string text = "Window \"fix11-notepad.txt - Notepad\"\n  Document \"Text editor\"";
        const auto k1 = GlanceStructuralCache::make_key("uia", ctx, text);
        const auto k2 = GlanceStructuralCache::make_key("uia", ctx, text);
        require(k1 == k2 && !k1.empty(), "same proc|title + text keys identically across instances");
        const auto k_other = GlanceStructuralCache::make_key(
            "uia", "Notepad.exe|other.txt - Notepad", text);
        require(k_other != k1, "a different window title keys apart");

        WindowObservationCache windows(4);
        int captures = 0;
        const auto capture = [&captures, &text]() {
            ++captures;
            GlanceObservation o;
            o.ok = true;
            o.text = text;
            o.context = "Notepad.exe|fix11-notepad.txt - Notepad";
            return o;
        };
        GlanceObservation out;
        require(!windows.resolve(ctx, k1, capture, out) && captures == 1,
                "the first instance misses and captures");
        // Recreated window: new HWND/pid are NOT part of the context, so
        // the same context + hash resolves from cache without recapture.
        require(windows.resolve(ctx, k1, capture, out) && captures == 1 && out.text == text,
                "the recreated instance hits the prior observation without recapture");
        require(!windows.resolve("Notepad.exe|other.txt - Notepad", k_other, capture, out),
                "a different title is a different window context");
    }

    std::printf("PASS glance no_GPU=true\n");
    return 0;
}
