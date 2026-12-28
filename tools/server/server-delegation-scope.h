#pragma once
#include "server-memory-archive.h"

namespace server_delegation_scope {
// In-process provenance, never accepted from a model-generated argument.
inline thread_local server_memory_archive::identity current;
class lease {
public:
    explicit lease(server_memory_archive::identity owner) : previous_(current) { current = std::move(owner); }
    ~lease() { current = std::move(previous_); }
private:
    server_memory_archive::identity previous_;
};
}
