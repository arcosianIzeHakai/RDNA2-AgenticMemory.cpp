#include "../../tools/server/server-prefix-diagnostics.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using server_prefix_diagnostics::component_range;
using server_prefix_diagnostics::comparison_descriptor;
using server_prefix_diagnostics::renderer_setup_boundary_tokens;
using server_prefix_diagnostics::static_prefix_tokens;

static void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

template<class F>
static void require_invalid(F && f, const char * message) {
    try {
        f();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error(message);
}

int main() {
    try {
        {
            const auto d = comparison_descriptor(8, 12, 8,
                    std::vector<component_range>{{0, 4, "template"}, {4, 12, "history"}});
            require(d.at("relationship") == "extension", "strict extension was not classified");
            require(d.at("first_divergent_token") == 8, "extension first divergence was wrong");
            require(d.at("component") == "history" && d.at("attribution_complete") == true,
                    "extension component attribution was wrong");
        }
        {
            const auto d = comparison_descriptor(12, 8, 8,
                    std::vector<component_range>{{0, 8, "persona"}});
            require(d.at("relationship") == "truncation", "strict truncation was not classified");
            require(d.at("first_divergent_token") == 8, "truncation first divergence was wrong");
            require(d.at("component") == "unknown" && d.at("attribution_complete") == false,
                    "truncation without requested-side range was attributed");
        }
        {
            const auto d = comparison_descriptor(10, 10, 10);
            require(d.at("relationship") == "equal" && d.at("first_divergent_token").is_null(),
                    "equal prefixes reported a divergence");
            require(d.at("component") == "unknown" && d.at("attribution_complete") == false,
                    "equal prefixes invented a component attribution");
        }
        {
            const auto d = comparison_descriptor(10, 12, 5,
                    std::vector<component_range>{{0, 5, "template"}, {5, 9, "tool_schema"}, {9, 12, "history"}});
            require(d.at("relationship") == "mismatch" && d.at("first_divergent_token") == 5,
                    "interior mismatch was not classified");
            require(d.at("component") == "tool_schema" && d.at("attribution_complete") == true,
                    "component boundary was not half-open and exact");
        }
        {
            const auto d = comparison_descriptor(9, 12, 6,
                    std::vector<component_range>{{0, 4, "persona"}, {7, 12, "history"}});
            require(d.at("first_divergent_token") == 6 && d.at("component") == "unknown" &&
                    d.at("attribution_complete") == false,
                    "an uncovered divergence was not left explicitly unknown");
        }
        {
            const auto d = comparison_descriptor(0, 7, 0,
                    std::vector<component_range>{{0, 7, "setup"}});
            require(d.at("relationship") == "empty" && d.at("first_divergent_token") == 0 &&
                    d.at("component") == "setup" && d.at("attribution_complete") == true,
                    "empty saved prefix was not classified against the requested range");
            const auto both_empty = comparison_descriptor(0, 0, 0);
            require(both_empty.at("relationship") == "empty" && both_empty.at("first_divergent_token").is_null(),
                    "two empty prefixes reported a differing token");
        }
        require_invalid([] { (void) comparison_descriptor(4, 7, 5); },
                "out-of-bounds LCP was accepted");
        require_invalid([] { (void) comparison_descriptor(4, 7, 3,
                std::vector<component_range>{{0, 8, "history"}}); },
                "component range beyond requested tokens was accepted");
        require_invalid([] { (void) comparison_descriptor(8, 8, 4,
                std::vector<component_range>{{0, 5, "persona"}, {4, 8, "history"}}); },
                "overlapping component ranges were accepted");
        require_invalid([] { (void) comparison_descriptor(8, 8, 4,
                std::vector<component_range>{{3, 3, "history"}}); },
                "empty component range was accepted");
        require_invalid([] { (void) comparison_descriptor(8, 8, 4,
                std::vector<component_range>{{0, 8, "system-prompt"}}); },
                "unrecognized component label was accepted");

        require(static_prefix_tokens({{0, 32000, "system"}, {32000, 32123, "tool_schema"},
                        {32123, 33000, "history"}}, 33000) == 32123,
                "large contiguous system and tool-schema prefix did not stop at history");
        require(static_prefix_tokens({{0, 5, "template"}, {5, 8, "persona"},
                        {8, 10, "unknown"}, {10, 14, "setup"}}, 14) == 8,
                "unknown provenance did not stop static prefix at its boundary");
        require(static_prefix_tokens({{3, 7, "system"}, {7, 10, "setup"}}, 10) == 0,
                "static prefix extrapolated across a missing token-zero range");
        require(static_prefix_tokens({{0, 4, "history"}, {4, 8, "setup"}}, 8) == 0,
                "history at token zero was treated as static prefix");
        require(renderer_setup_boundary_tokens({{8, 320, "system"}, {340, 512, "tool_schema"},
                        {525, 540, "history"}}, 800) == 525,
                "renderer setup did not span hash-bound template gaps up to history");
        require(renderer_setup_boundary_tokens({{8, 320, "system"}, {340, 410, "unknown"},
                        {525, 540, "history"}}, 800) == 0,
                "renderer setup crossed an explicitly unknown origin");
        require(renderer_setup_boundary_tokens({{0, 30, "history"}, {30, 60, "tool_schema"}}, 60) == 0,
                "renderer setup crossed history at token zero");
        require_invalid([] { (void) renderer_setup_boundary_tokens(
                {{8, 20, "system"}, {19, 30, "history"}}, 40); },
                "overlapping renderer setup ranges were accepted");
        require_invalid([] { (void) static_prefix_tokens({{0, 5, "system"}}, 4); },
                "range beyond requested token bounds was accepted for static prefix");
        require_invalid([] { (void) static_prefix_tokens({{0, 5, "system"}, {4, 8, "history"}}, 8); },
                "overlapping ranges were accepted for static prefix");
        require_invalid([] { (void) static_prefix_tokens({{4, 8, "history"}, {0, 4, "system"}}, 8); },
                "out-of-order ranges were silently reordered for static prefix");

        std::cout << "prefix diagnostics tests passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
