#include "server-router-flush.h"

#include <cassert>
#include <stdexcept>
#include <string>
#include <vector>

int main() {
    {
        const auto reply = server_router_parse_flush_reply(200, R"({"success":true,"message":"published"})");
        assert(reply.success);
        assert(reply.message == "published");
    }

    {
        const auto reply = server_router_parse_flush_reply(200, R"({"success":false,"message":"disk full"})");
        assert(!reply.success);
        assert(reply.message == "disk full");
    }

    {
        const auto reply = server_router_parse_flush_reply(200, R"({"success":"true"})");
        assert(!reply.success);
        assert(!reply.message.empty());
    }

    {
        const auto reply = server_router_parse_flush_reply(401, R"({"success":true})");
        assert(!reply.success);
        assert(reply.message == "HTTP status 401");
    }

    {
        const auto reply = server_router_parse_flush_reply(200, "not-json");
        assert(!reply.success);
    }

    {
        std::vector<std::string> order;
        const bool flushed = server_router_flush_before_exit(
                [&]() { order.emplace_back("flush"); return true; },
                [&]() { order.emplace_back("exit"); });
        assert(flushed);
        assert((order == std::vector<std::string>{"flush", "exit"}));
    }

    {
        bool exit_requested = false;
        const bool flushed = server_router_flush_before_exit(
                []() { return false; },
                [&]() { exit_requested = true; });
        assert(!flushed);
        assert(exit_requested);
    }

    {
        bool exit_requested = false;
        const bool flushed = server_router_flush_before_exit(
                []() -> bool { throw std::runtime_error("fake flush timeout"); },
                [&]() { exit_requested = true; });
        assert(!flushed);
        assert(exit_requested);
    }
}
