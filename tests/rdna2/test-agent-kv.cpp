// 1110 agent-controlled KV: request parsing, the query summary and the
// deletion guard of the kv_checkpoint tool. No model, no GPU.
#include "server-agent-kv.h"

#include <cstdio>
#include <stdexcept>
#include <string>

using namespace server_agent_kv;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static json make_entry(const std::string & id, int64_t position, bool available, bool pinned, bool corrupt, uint64_t bytes) {
    return json{{"id", id}, {"token_position", position}, {"available", available},
            {"is_persistent", pinned}, {"corrupt", corrupt}, {"size_bytes", bytes}};
}

int main() {
    try {
        // ---- parsing: fail closed ----
        {
            request r;
            std::string error;
            CHECK(parse_request(json{{"action", "list"}}, r, error) && r.act == action::list);
            CHECK(parse_request(json{{"action", "query"}}, r, error) && r.act == action::query);
            CHECK(parse_request(json{{"action", "pin"}, {"id", "ckpt-0123456789abcdef"}}, r, error) &&
                    r.act == action::pin && r.id == "ckpt-0123456789abcdef");
            CHECK(parse_request(json{{"action", "delete"}, {"id", "ckpt-0123456789abcdef"}}, r, error) &&
                    r.act == action::remove);
            CHECK(!parse_request(json{{"action", "explode"}}, r, error) && !error.empty());
            CHECK(!parse_request(json{{"action", "pin"}}, r, error));                 // missing id
            CHECK(!parse_request(json{{"action", "pin"}, {"id", 7}}, r, error));      // non-string id
            CHECK(!parse_request(json{{"action", "pin"}, {"id", ""}}, r, error));     // empty id
            CHECK(!parse_request(json{{"action", "pin"}, {"id", std::string(257, 'a')}}, r, error)); // too long
            CHECK(!parse_request(json::array(), r, error));                           // not an object
            CHECK(std::string(action_name(action::remove)) == "delete");
        }

        // ---- summary over the registry listing ----
        const json entries = json::array({
                make_entry("ckpt-pinned", 128, true, true, false, 1000),
                make_entry("ckpt-newest", 256, true, false, false, 2000),
                make_entry("ckpt-old", 64, true, false, false, 500),
                make_entry("ckpt-corrupt", 300, false, false, true, 3000),
        });
        {
            const summary s = summarize(entries);
            CHECK(s.total == 4 && s.available == 3 && s.pinned == 1 && s.corrupt == 1);
            CHECK(s.bytes == 6500);
            CHECK(s.newest_available_id == "ckpt-newest" && s.newest_available_position == 256);
            CHECK(summarize(json::object()).total == 0);
        }

        // ---- deletion guard: never lose the restorable checkpoint ----
        {
            std::string reason;
            CHECK(!can_remove(entries, "ckpt-missing", reason) && reason == "unknown KV checkpoint");
            CHECK(!can_remove(entries, "ckpt-pinned", reason) && reason == "the KV checkpoint is pinned");
            CHECK(!can_remove(entries, "ckpt-newest", reason) &&
                    reason == "the newest available KV checkpoint is kept for restore");
            CHECK(can_remove(entries, "ckpt-old", reason) && reason.empty());
            // A pinned entry is kept even when it is the newest.
            const json pinned_newest = json::array({ make_entry("ckpt-x", 512, true, true, false, 10) });
            CHECK(!can_remove(pinned_newest, "ckpt-x", reason));
            CHECK(!can_remove(json::object(), "ckpt-x", reason)); // no list -> refuse
        }

        // ---- slot-bound pin policy ----
        {
            kv_op op;
            std::string error;
            CHECK(parse_kv_op(json{{"op", "query"}}, op, error) && op.op == kv_op::kind::query);
            CHECK(parse_kv_op(json{{"op", "pin"}, {"begin", 10}, {"end", 20}}, op, error) &&
                    op.op == kv_op::kind::pin && op.begin == 10 && op.end == 20);
            CHECK(parse_kv_op(json{{"op", "evict_to"}, {"position", 7}}, op, error) &&
                    op.op == kv_op::kind::evict_to && op.position == 7);
            CHECK(!parse_kv_op(json{{"op", "explode"}}, op, error));
            CHECK(!parse_kv_op(json{{"op", "pin"}, {"begin", 10}}, op, error));          // missing end
            CHECK(!parse_kv_op(json{{"op", "pin"}, {"begin", -1}, {"end", 5}}, op, error));
            CHECK(!parse_kv_op(json{{"op", "pin"}, {"begin", 5}, {"end", 5}}, op, error)); // empty
            CHECK(!parse_kv_op(json{{"op", "evict_to"}, {"position", 0}}, op, error));
            CHECK(!parse_kv_op(json{{"op", "evict_to"}}, op, error));
            CHECK(std::string(kv_op_name(kv_op::kind::evict_to)) == "evict_to");

            std::vector<std::pair<int64_t, int64_t>> pins;
            CHECK(add_pin(pins, 10, 20, 100, error) && pins.size() == 1);
            CHECK(add_pin(pins, 15, 30, 100, error) && pins.size() == 1 && pins[0].second == 30); // merged
            CHECK(add_pin(pins, 40, 50, 100, error) && pins.size() == 2);
            CHECK(!add_pin(pins, 90, 101, 100, error) && !error.empty()); // beyond the extent
            CHECK(pin_overlaps(pins, 25, 45) && pin_overlaps(pins, 5, 11) && !pin_overlaps(pins, 31, 39));
            CHECK(remove_pin(pins, 12, 18) && pins.size() == 3); // splits the first range
            CHECK(!remove_pin(pins, 200, 210));
            for (int i = 0; i < 10; ++i) {
                add_pin(pins, int64_t(100 + i * 2), int64_t(101 + i * 2), 1000, error);
            }
            CHECK(pins.size() <= kMaxPins); // the set stays bounded
        }

        std::printf("PASS agent_kv checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL agent_kv checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
