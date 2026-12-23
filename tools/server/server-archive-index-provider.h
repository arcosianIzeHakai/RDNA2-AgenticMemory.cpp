#pragma once

#include "server-archive-index-store.h"
#include "../../common/speculative.h"

#include <cstddef>
#include <memory>
#include <string>

namespace server_archive_index_provider {

// Bind one already-open immutable generation to the exact profile, chat,
// branch, and corpus scope that produced it. The provider retains no model or
// tokenizer state; every successful hit revalidates its source in the archive.
std::shared_ptr<const common_archive_suffix_provider> make_provider(
        server_memory_archive::archive & archive,
        const server_memory_archive::identity & id,
        const std::string & branch_id,
        std::unique_ptr<server_archive_index_store::opened_generation> generation,
        std::string & error,
        server_memory_archive::archive_cancel_fn cancelled = {},
        size_t minimum_match = 1);

} // namespace server_archive_index_provider
