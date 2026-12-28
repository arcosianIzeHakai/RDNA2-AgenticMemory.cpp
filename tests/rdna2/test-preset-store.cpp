#ifdef NDEBUG
#undef NDEBUG
#endif
#include "server-presets.h"

#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>

namespace fs = std::filesystem;

static void write_u32(std::ofstream & out, uint32_t value) {
    out.write(reinterpret_cast<const char *>(&value), sizeof(value));
}
static void write_u64(std::ofstream & out, uint64_t value) {
    out.write(reinterpret_cast<const char *>(&value), sizeof(value));
}
static void write_kv_string(std::ofstream & out, const std::string & key, const std::string & value) {
    write_u64(out, key.size());
    out.write(key.data(), key.size());
    write_u32(out, 8); // GGUF_TYPE_STRING
    write_u64(out, value.size());
    out.write(value.data(), value.size());
}

// Minimal synthetic GGUF: architecture + native context only.
static fs::path write_synthetic_gguf(const fs::path & path, const std::string & arch, uint32_t context) {
    std::ofstream out(path, std::ios::binary);
    assert(out.good());
    out.write("GGUF", 4);
    write_u32(out, 3);
    write_u64(out, 0);
    write_u64(out, 2);
    write_kv_string(out, "general.architecture", arch);
    const std::string ctx_key = arch + ".context_length";
    write_u64(out, ctx_key.size());
    out.write(ctx_key.data(), ctx_key.size());
    write_u32(out, 4); // GGUF_TYPE_UINT32
    write_u32(out, context);
    out.close();
    assert(out.good());
    return path;
}

static json base_preset(const fs::path & model_file) {
    return json{
        { "model_id", model_file.filename().string() },
        { "alias", model_file.filename().string() },
        { "vision", false },
        { "custom", true },
        { "native_context_length", 4096 },
        { "ini", json{
            { "spec-type", "none" },
            { "model", "@MODEL_ROOT@/" + model_file.filename().string() },
            { "c", "4096" },
            { "b", "512" },
            { "ub", "512" },
            { "cache-type-k", "q8_0" },
            { "cache-type-v", "q8_0" },
            { "ctx-checkpoints", "32" },
            { "flash-attn", "on" },
            { "load-mode", "dio" },
            { "n-gpu-layers", "99" },
            { "np", "1" },
            { "temp", "0.4" },
            { "threads", "8" },
            { "threads-batch", "8" },
            { "checkpoint-min-step", "8192" },
            { "jinja", "true" },
            { "kv-unified", "false" },
            { "n-predict", "-1" },
        } },
        { "request", json{
            { "max_tokens", 32768 },
            { "temperature", 0.4 },
            { "top_p", 0.95 },
            { "top_k", 20 },
            { "min_p", 0 },
            { "repeat_penalty", 1 },
            { "presence_penalty", 0 },
            { "frequency_penalty", 0 },
            { "parallel_tool_calls", false },
            { "tool_choice", "auto" },
        } },
    };
}

static json base_paths(const fs::path & model_file) {
    return json{
        { "model", model_file.string() },
        { "projector", "" },
        { "template", "" },
        { "ple", "" },
        { "draft", "" },
    };
}

static bool accepts(const json & preset, const json & paths) {
    std::string error;
    return server_presets::validate_custom_preset(preset, paths, error);
}

int main() {
    const fs::path root = fs::absolute("preset-store-test-" +
        std::to_string(std::hash<std::string>{}(std::to_string(
            std::chrono::high_resolution_clock::now().time_since_epoch().count()))));
    std::error_code ec;
    fs::create_directories(root, ec);
    assert(!ec);
    const fs::path model = write_synthetic_gguf(root / "selftest-preset.gguf", "qwen2", 4096);
    const fs::path draft = write_synthetic_gguf(root / "draft.gguf", "qwen2", 4096);

    const json preset = base_preset(model);
    const json paths = base_paths(model);
    assert(accepts(preset, paths));

    auto mutated = [&](const std::function<void(json &)> & apply) {
        json copy = preset;
        apply(copy);
        return copy;
    };

    // Accepted relaxations (server-parsed values).
    assert(accepts(mutated([](json & p) { p["ini"]["temp"] = "0.9"; p["request"]["temperature"] = 0.9; }), paths));
    assert(accepts(mutated([](json & p) { p["ini"]["cache-type-k"] = "f16"; p["ini"]["cache-type-v"] = "bf16"; }), paths));
    assert(accepts(mutated([](json & p) { p["ini"]["threads"] = "4"; p["ini"]["b"] = "2048"; p["ini"]["ub"] = "128"; }), paths));
    assert(accepts(mutated([](json & p) { p["ini"]["load-mode"] = "mmap"; p["ini"]["flash-attn"] = "auto"; p["ini"]["kv-unified"] = "true"; }), paths));
    assert(accepts(mutated([](json & p) { p["ini"]["spec-type"] = "sssd"; }), paths));
    assert(accepts(mutated([](json & p) { p["request"]["presence_penalty"] = -0.5; p["request"]["parallel_tool_calls"] = true; p["request"]["max_tokens"] = 0; }), paths));
    assert(accepts(mutated([](json & p) { p["ini"]["temp"] = "2.5"; p["request"]["temperature"] = 2.5; }), paths));
    assert(accepts(mutated([](json & p) { p["ini"]["np"] = "4"; p["ini"]["n-gpu-layers"] = "1500"; }), paths));
    assert(accepts(mutated([](json & p) { p["request"]["presence_penalty"] = 3.5; p["request"]["top_p"] = 1.5; }), paths));
    {
        json with_draft = mutated([&](json & p) {
            p["ini"]["spec-type"] = "draft-mtp";
            p["ini"]["spec-draft-model"] = "@DRAFT_ROOT@/draft.gguf";
        });
        json draft_paths = paths;
        draft_paths["draft"] = draft.string();
        assert(accepts(with_draft, draft_paths));
    }

    // Rejections: one per field class, mirroring the launcher matrix.
    assert(!accepts(mutated([](json & p) { p["request"]["temperature"] = 0.9; }), paths));
    assert(!accepts(mutated([](json & p) { p["ini"]["cache-type-k"] = "bogus"; }), paths));
    assert(!accepts(mutated([](json & p) { p["ini"]["load-mode"] = "bogus"; }), paths));
    assert(!accepts(mutated([](json & p) { p["ini"]["threads"] = "0"; }), paths));
    assert(!accepts(mutated([](json & p) { p["ini"]["np"] = "0"; }), paths));
    assert(!accepts(mutated([](json & p) { p["request"]["repeat_penalty"] = 0; }), paths));
    assert(!accepts(mutated([](json & p) { p["ini"]["c"] = "8192"; }), paths));
    assert(!accepts(mutated([](json & p) { p["ini"]["c"] = "0"; }), paths));
    assert(!accepts(mutated([](json & p) { p["ini"]["spec-type"] = "bogus"; }), paths));
    assert(!accepts(mutated([](json & p) { p["ini"]["spec-type"] = "draft-mtp"; }), paths));
    assert(!accepts(mutated([](json & p) { p["request"]["max_tokens"] = -1; }), paths));
    assert(!accepts(mutated([](json & p) { p["request"]["parallel_tool_calls"] = "yes"; }), paths));
    assert(!accepts(mutated([](json & p) { p["request"]["tool_choice"] = "bogus"; }), paths));
    assert(!accepts(mutated([](json & p) { p["ini"]["mmproj"] = "@PROJECTOR_ROOT@/mmproj.gguf"; }), paths));
    {
        json bad_paths = paths;
        bad_paths["model"] = (root / "missing-preset.gguf").string();
        assert(!accepts(preset, bad_paths));
    }
    {
        json bad_paths = paths;
        bad_paths["model"] = draft.string(); // basename != model_id
        assert(!accepts(preset, bad_paths));
    }

    // Store path derivation: parent of LLAMA_MEMORY_ARCHIVE_DIR.
#ifdef _WIN32
    _putenv_s("LLAMA_MEMORY_ARCHIVE_DIR", (root / "user-data" / "memory-archive").string().c_str());
#else
    setenv("LLAMA_MEMORY_ARCHIVE_DIR", (root / "user-data" / "memory-archive").string().c_str(), 1);
#endif
    const std::string store = server_presets::store_path();
    assert(store == (root / "user-data" / "custom-presets.json").string());

    fs::remove_all(root, ec);
    return 0;
}
