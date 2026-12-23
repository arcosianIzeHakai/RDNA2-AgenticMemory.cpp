#pragma once
// 1168 - one effort control for every expensive request dimension.
//
// fast / standard / deep map to the thinking budget, speculative draft width,
// archive retrieval depth and verification. A low-confidence probe escalates
// one step, never past deep and never more than once per request.
//
// One resolution step: `plan_execution()` is the single entry point that turns
// a level (plus the configured ceilings and the optional confidence probe) into
// one `request_execution` bundle. Consumers read that bundle instead of
// re-deriving separate flags.
//
// The documented default table, before the configured ceilings clamp it:
//
//   level    | thinking | draft | retrieval | verification | samples
//   ---------|----------|-------|-----------|--------------|--------
//   fast     |      512 |     2 |         4 | off          | 0
//   standard |     2048 |     4 |         8 | on           | 1
//   deep     |     8192 |     8 |        16 | on           | 3
//
// `deep` takes the ceilings themselves (shown at their defaults), so it is
// exactly the configured maximum. `limits` holds the ceilings: the model's
// reasoning cap (a negative cap is the native "no cutoff" sentinel), the
// speculative draft base, the archive hit limit and the verification sample
// cap. The dial can only lower a ceiling, never raise it. The verification
// sample cap defaults to 1 (the optional probe runs once, as it always did);
// raising it is what makes the samples column visible.

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <string>

namespace server_effort_dial {

enum class level {
    fast = 0,
    standard = 1,
    deep = 2,
};

inline const char * level_name(level value) {
    switch (value) {
        case level::fast:     return "fast";
        case level::standard: return "standard";
        case level::deep:     return "deep";
    }
    return "standard";
}

inline bool parse_level(const std::string & name, level & out) {
    std::string low(name.size(), '\0');
    std::transform(name.begin(), name.end(), low.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (low == "fast") {
        out = level::fast;
        return true;
    }
    if (low == "standard" || low == "medium") {
        out = level::standard;
        return true;
    }
    if (low == "deep" || low == "high" || low == "max") {
        out = level::deep;
        return true;
    }
    return false;
}

// Configured ceilings: the model/template reasoning cap, the speculative
// draft width, the archive hit limit and the verification sample cap. The dial
// can only lower them.
struct limits {
    int    reasoning_cap        = 8192;
    int    draft_base           = 8;
    size_t retrieval_base       = 16;
    int    verification_samples = 1;
};

struct profile {
    level  chosen             = level::standard;
    int    reasoning_budget   = 2048;
    int    draft_n_max        = 4;
    size_t retrieval_limit    = 8;
    bool   verification       = true;
    // How many verification samples the optional probe may take. 0 when
    // verification is off (or its cap is 0).
    int    verification_samples = 1;
    // 1132 - soft reasoning landing: maximum logit bonus toward the end tag
    // and the remaining-token window over which it ramps.
    float  reasoning_ramp_strength = 0.0f;
    int    reasoning_ramp_window   = 0;
};

namespace detail {

// The documented default table. Keep in sync with the header comment.
struct default_bundle {
    level  value;
    int    reasoning_budget;
    int    draft_n_max;
    size_t retrieval_limit;
    bool   verification;
    int    verification_samples;
};

inline constexpr default_bundle kDefaults[] = {
    {level::fast,      512, 2,  4, false, 0},
    {level::standard, 2048, 4,  8, true,  1},
    {level::deep,     8192, 8, 16, true,  3},
};

inline const default_bundle & defaults_for(level value) {
    for (const auto & row : kDefaults) {
        if (row.value == value) return row;
    }
    return kDefaults[1];
}

// Test seam: resolutions in this process. A request resolves its bundle once
// (twice only when the confidence probe escalates) and every consumer reads
// the result, so a consumer test can assert the count does not grow.
inline int & resolution_count() {
    static int count = 0;
    return count;
}

} // namespace detail

// 1132 - a longer/harder request gets a stronger, earlier nudge to close its
// reasoning block instead of being cut off by the hard budget.
inline profile reasoning_ramp_for(level value) {
    profile out;
    switch (value) {
        case level::fast:
            out.reasoning_ramp_strength = 1.5f;
            out.reasoning_ramp_window   = 64;
            break;
        case level::standard:
            out.reasoning_ramp_strength = 2.5f;
            out.reasoning_ramp_window   = 128;
            break;
        case level::deep:
            out.reasoning_ramp_strength = 4.0f;
            out.reasoning_ramp_window   = 256;
            break;
    }
    return out;
}

// Resolves one level into the full bundle: table values, then the per-dimension
// ceilings. Deep starts from the ceilings themselves.
inline profile profile_for(level value, const limits & caps = {}) {
    profile out;
    out.chosen = value;
    const detail::default_bundle & base = detail::defaults_for(value);
    out.reasoning_budget     = base.reasoning_budget;
    out.draft_n_max          = base.draft_n_max;
    out.retrieval_limit      = base.retrieval_limit;
    out.verification         = base.verification;
    out.verification_samples = base.verification_samples;
    if (value == level::deep) {
        // Deep is every configured ceiling, the reasoning sentinel included.
        out.reasoning_budget     = caps.reasoning_cap;
        out.draft_n_max          = caps.draft_base;
        out.retrieval_limit      = caps.retrieval_base;
        out.verification_samples = caps.verification_samples;
    }
    // A negative native cap means no forced reasoning cutoff. Deep retains
    // that sentinel; explicitly selected fast/standard may impose a budget.
    if (caps.reasoning_cap >= 0) {
        out.reasoning_budget = std::clamp(out.reasoning_budget, 0, caps.reasoning_cap);
    }
    out.draft_n_max     = std::clamp(out.draft_n_max, 0, std::max(0, caps.draft_base));
    out.retrieval_limit = std::clamp<size_t>(out.retrieval_limit, 1, std::max<size_t>(1, caps.retrieval_base));
    out.verification_samples = out.verification
            ? std::clamp(out.verification_samples, 0, std::max(0, caps.verification_samples))
            : 0;
    const profile ramp = reasoning_ramp_for(value);
    out.reasoning_ramp_strength = ramp.reasoning_ramp_strength;
    out.reasoning_ramp_window   = ramp.reasoning_ramp_window;
    return out;
}

// Confidence at or above the threshold keeps the level. The threshold rises
// with the level, so deep escalates earlier than standard; fast still
// escalates on a very low probe. One escalation per request.
inline float escalation_threshold(level value) {
    switch (value) {
        case level::fast:     return 0.25f;
        case level::standard: return 0.35f;
        case level::deep:     return 0.55f;
    }
    return 0.35f;
}

inline level escalate_if_low_confidence(level value, float confidence, float threshold,
        bool already_escalated = false) {
    if (already_escalated || value == level::deep || confidence >= threshold) {
        return value;
    }
    return value == level::fast ? level::standard : level::deep;
}

// Deep keeps the model's effective budget, including the native unlimited
// sentinel. A requested faster effort can lower a finite or unlimited budget.
// (Defined after plan_execution, the one resolution step.)

// 1168 - unified executor view. One dial value (plus the optional low-
// confidence probe) resolves every dimension a request consumes, so callers
// read one plan instead of re-deriving retrieval, draft, thinking and
// verification separately. The probe escalates at most one step, once.
struct request_execution {
    level  chosen           = level::standard;
    bool   escalated        = false;
    int    reasoning_budget = 2048;
    int    draft_n_max      = 4;
    size_t retrieval_limit  = 8;
    bool   verification     = true;
    int    verification_samples = 1;
    float  reasoning_ramp_strength = 0.0f;
    int    reasoning_ramp_window   = 0;
};

// The one resolution step. Every dimension comes from the same bundle.
inline request_execution plan_execution(level value, const limits & caps = {},
        float confidence_probe = 1.0f, bool already_escalated = false) {
    ++detail::resolution_count();
    request_execution out;
    out.chosen = escalate_if_low_confidence(value, confidence_probe,
            escalation_threshold(value), already_escalated);
    out.escalated = out.chosen != value;
    const profile p = profile_for(out.chosen, caps);
    out.reasoning_budget     = p.reasoning_budget;
    out.draft_n_max          = p.draft_n_max;
    out.retrieval_limit      = p.retrieval_limit;
    out.verification         = p.verification;
    out.verification_samples = p.verification_samples;
    const profile ramp       = reasoning_ramp_for(out.chosen);
    out.reasoning_ramp_strength = ramp.reasoning_ramp_strength;
    out.reasoning_ramp_window   = ramp.reasoning_ramp_window;
    return out;
}

// The same resolution step from a level name; an unknown name is refused and
// leaves `out` untouched.
inline bool plan_execution_named(const std::string & name, request_execution & out,
        const limits & caps = {}, float confidence_probe = 1.0f, bool already_escalated = false) {
    level parsed;
    if (!parse_level(name, parsed)) return false;
    out = plan_execution(parsed, caps, confidence_probe, already_escalated);
    return true;
}

// Deep keeps the model's effective budget, including the native unlimited
// sentinel. A requested faster effort can lower a finite or unlimited budget.
inline int reasoning_budget_for(level value, int configured) {
    limits caps;
    caps.reasoning_cap = std::max(-1, configured);
    return plan_execution(value, caps).reasoning_budget;
}

// 1168 - the verification dimension gates OPTIONAL probes only. Mandatory
// integrity, safety and restore-transaction checks never consult this helper.
// A request that does not enable effort preserves the configured probe
// behavior exactly; an explicit effort request trades the optional probe away
// when the bundle turns verification off or clamps its samples to zero.
inline bool optional_probe_enabled(bool effort_enabled, const request_execution & plan, bool probe_configured) {
    if (!probe_configured) return false;
    if (!effort_enabled) return true;
    return plan.verification && plan.verification_samples > 0;
}

// 1168 - consumer views over one resolved bundle. Each reads the bundle and
// never re-resolves the level, so the retrieval, draft, thinking and probe
// sites all agree with the one request_execution the request resolved.

inline int consumed_reasoning_budget(const request_execution & plan) {
    return plan.reasoning_budget;
}

// The draft width the request may use: the slot's own maximum (optionally
// narrowed by the auto-SSD trial) further narrowed by the resolved plan.
inline int consumed_draft_n_max(const request_execution & plan, int slot_n_max, int trial_width = 0) {
    int n = trial_width != 0 ? std::min(slot_n_max, trial_width) : slot_n_max;
    if (plan.draft_n_max > 0) n = std::min(n, plan.draft_n_max);
    return n;
}

inline size_t consumed_retrieval_limit(const request_execution & plan, bool effort_enabled, size_t configured) {
    return effort_enabled ? plan.retrieval_limit : configured;
}

inline void consumed_reasoning_ramp(const request_execution & plan, float & strength, int & window) {
    strength = plan.reasoning_ramp_strength;
    window   = plan.reasoning_ramp_window;
}

} // namespace server_effort_dial
