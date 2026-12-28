#include "server-presets.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <cfloat>
#include <iterator>
#include <mutex>
#include <set>

#ifndef _WIN32
    #include <unistd.h>
#endif

#ifdef _WIN32
    #include <windows.h>
#endif

namespace server_presets {

namespace {

void res_ok(std::unique_ptr<server_http_res> & res, const json & response_data) {
    res->status = 200;
    res->data = safe_json_to_str(response_data);
}

void res_err(std::unique_ptr<server_http_res> & res, const json & error_data) {
    res->status = json_value(error_data, "code", 500);
    res->data = safe_json_to_str({{ "error", error_data }});
}

void fail(std::unique_ptr<server_http_res> & res, const std::string & message, enum error_type type) {
    res_err(res, format_error_response(message, type));
}

std::mutex & store_mutex() {
    static std::mutex mutex;
    return mutex;
}

bool ends_with(const std::string & value, const std::string & suffix) {
    return value.size() >= suffix.size() &&
           value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string to_lower_str(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return (char) std::tolower(c); });
    return value;
}

std::string path_basename(const std::string & path) {
    const size_t pos = path.find_last_of("/\\");
    return pos == std::string::npos ? path : path.substr(pos + 1);
}

// Placeholder "<prefix><file>" -> <file>, or "" when malformed. Mirrors the
// launcher checks: one file name, no subdirectories or separators.
std::string placeholder_file(const std::string & value, const std::string & prefix) {
    if (value.rfind(prefix, 0) != 0) {
        return "";
    }
    const std::string rest = value.substr(prefix.size());
    if (rest.empty() || rest.find_first_of("/\\,;\r\n\t") != std::string::npos) {
        return "";
    }
    for (const unsigned char c : rest) {
        if (c < 0x20 || c == 0x7f) {
            return "";
        }
    }
    return rest;
}

bool parse_long_strict(const std::string & text, long long & out) {
    if (text.empty()) {
        return false;
    }
    size_t pos = 0;
    try {
        out = std::stoll(text, &pos);
    } catch (...) {
        return false;
    }
    return pos == text.size();
}

bool parse_double_strict(const std::string & text, double & out) {
    if (text.empty()) {
        return false;
    }
    size_t pos = 0;
    try {
        out = std::stod(text, &pos);
    } catch (...) {
        return false;
    }
    return pos == text.size() && std::isfinite(out);
}

// INI values are strings in the store/catalog shape; accept JSON numbers
// and bools by rendering them the way the launcher would write them.
std::string ini_string(const json & value) {
    if (value.is_string()) {
        return value.get<std::string>();
    }
    if (value.is_boolean()) {
        return value.get<bool>() ? "true" : "false";
    }
    if (value.is_number_integer()) {
        return value.dump();
    }
    if (value.is_number_float()) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.17g", value.get<double>());
        return buf;
    }
    return "";
}

bool read_gguf_native_context(const std::string & path, uint32_t & out) {
    struct gguf_init_params params = { true, nullptr };
    gguf_context * ctx = gguf_init_from_file(path.c_str(), params);
    if (ctx == nullptr) {
        return false;
    }
    bool ok = false;
    const int64_t arch_id = gguf_find_key(ctx, "general.architecture");
    if (arch_id >= 0 && gguf_get_kv_type(ctx, arch_id) == GGUF_TYPE_STRING) {
        const std::string arch = gguf_get_val_str(ctx, arch_id);
        if (!arch.empty()) {
            const int64_t ctx_id = gguf_find_key(ctx, (arch + ".context_length").c_str());
            if (ctx_id >= 0 && gguf_get_kv_type(ctx, ctx_id) == GGUF_TYPE_UINT32) {
                out = gguf_get_val_u32(ctx, ctx_id);
                ok = out > 0;
            }
        }
    }
    gguf_free(ctx);
    return ok;
}

bool check_gguf_file(const std::string & path, std::string & error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        error = "file does not exist: " + path;
        return false;
    }
    char magic[4] = { 0, 0, 0, 0 };
    in.read(magic, 4);
    if (!in || std::string(magic, 4) != "GGUF") {
        error = "not a GGUF file: " + path;
        return false;
    }
    return true;
}

bool check_template_file(const std::string & path, std::string & error) {
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    if (ec) {
        error = "file does not exist: " + path;
        return false;
    }
    if (size > 1024 * 1024) {
        error = "chat template exceeds the 1 MiB limit: " + path;
        return false;
    }
    return true;
}

std::string json_string_or(const json & obj, const char * key, const std::string & fallback = "") {
    if (obj.is_object() && obj.contains(key) && obj.at(key).is_string()) {
        return obj.at(key).get<std::string>();
    }
    return fallback;
}

std::filesystem::path exe_directory() {
#ifdef _WIN32
    wchar_t buf[MAX_PATH];
    const DWORD len = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (len > 0 && len < MAX_PATH) {
        return std::filesystem::path(std::wstring(buf, len)).parent_path();
    }
#elif defined(__linux__)
    std::error_code ec;
    const auto self = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec) {
        return self.parent_path();
    }
#endif
    return std::filesystem::current_path();
}

std::string read_file_text(const std::filesystem::path & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return "";
    }
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

json read_store_presets(const std::filesystem::path & path, bool & ok) {
    ok = true;
    const std::string text = read_file_text(path);
    if (text.empty()) {
        return json::array();
    }
    try {
        const json store = json::parse(text);
        if (!store.is_object() || !store.contains("presets") || !store.at("presets").is_array()) {
            ok = false;
            return json::array();
        }
        return store.at("presets");
    } catch (...) {
        ok = false;
        return json::array();
    }
}

bool write_store_presets(const std::filesystem::path & path, const json & presets, std::string & error) {
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) {
        error = "cannot create the preset store directory: " + path.parent_path().string();
        return false;
    }
    const json payload = { { "schema", 1 }, { "presets", presets } };
    const std::string text = safe_json_to_str(payload);
#ifdef _WIN32
    const std::string pid_tag = std::to_string(GetCurrentProcessId());
#else
    const std::string pid_tag = std::to_string(getpid());
#endif
    const std::filesystem::path tmp = path.string() + ".tmp." + pid_tag + ".json";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            error = "cannot write the preset store temp file";
            return false;
        }
        out << text;
        if (!out) {
            error = "cannot write the preset store temp file";
            return false;
        }
    }
    bool done = false;
#ifdef _WIN32
    const std::wstring from = tmp.wstring();
    const std::wstring to = path.wstring();
    done = MoveFileExW(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
    if (!done) {
        error = "cannot replace the preset store file";
    }
#else
    std::filesystem::remove(path, ec);
    std::filesystem::rename(tmp, path, ec);
    done = !ec;
    if (!done) {
        error = "cannot replace the preset store file";
    }
#endif
    if (!done) {
        std::filesystem::remove(tmp, ec);
    }
    return done;
}

json load_catalog_presets() {
    const std::filesystem::path catalog = exe_directory() / ".." / "presets" / "models.json";
    json out = json::array();
    const std::string text = read_file_text(catalog);
    if (text.empty()) {
        return out;
    }
    try {
        const json doc = json::parse(text);
        if (doc.is_object() && doc.contains("models") && doc.at("models").is_array()) {
            for (const auto & model : doc.at("models")) {
                if (!model.is_object() || !model.contains("model_id")) {
                    continue;
                }
                json entry = {
                    { "model_id",    model.value("model_id", std::string()) },
                    { "alias",       model.value("alias", model.value("model_id", std::string())) },
                    { "vision",      model.value("vision", false) },
                    { "custom",      false },
                    { "ini",         model.value("ini", json::object()) },
                    { "request",     model.value("request", json::object()) },
                    { "native_context_length", model.value("native_context_length", 0) },
                    { "source",      "catalog" },
                    { "paths",       json::object() },
                };
                out.push_back(entry);
            }
        }
    } catch (...) {
        SRV_WRN("preset catalog could not be parsed: %s\n", catalog.string().c_str());
    }
    return out;
}

bool store_entry_id_ok(const std::string & id) {
    return !id.empty() && id.find_first_of("/\\") == std::string::npos &&
           ends_with(to_lower_str(id), ".gguf") && id.size() <= 255;
}

} // namespace

std::string store_path() {
    const char * archive_dir = std::getenv("LLAMA_MEMORY_ARCHIVE_DIR");
    if (archive_dir == nullptr || archive_dir[0] == '\0') {
        return "";
    }
    const std::filesystem::path parent = std::filesystem::path(archive_dir).parent_path();
    if (parent.empty()) {
        return "";
    }
    return (parent / "custom-presets.json").string();
}

bool validate_custom_preset(const json & preset, const json & paths, std::string & error) {
    // Mirrors Test-Rdna2CustomPreset (RDNA2.Launcher.ps1) range for range.
    static const std::set<std::string> cache_types = {
        "f32", "f16", "bf16", "f8_e4m3", "q8_0", "q4_0", "q4_1", "iq4_nl",
        "q5_0", "q5_1", "q6_0", "q6_1", "q3_0", "q3_1", "q2_0", "q2_1",
        "kvarn2", "kvarn3", "kvarn4", "kvarn5", "kvarn6", "kvarn8",
    };
    static const std::set<std::string> load_modes = {
        "auto", "none", "mmap", "mlock", "mmap+mlock", "dio",
    };
    static const std::set<std::string> spec_types = {
        "none", "draft-simple", "draft-eagle3", "draft-mtp", "draft-dflash",
        "draft-dspark", "draft-dflash2", "draft-lilicorr", "ngram-simple",
        "ngram-map-k", "ngram-map-k4v", "ngram-mod", "ngram-cache",
        "grammar-forced", "archive-suffix", "replay-memo", "sssd", "bitplane",
        "jacobi", "goose", "knapspec",
    };
    static const std::set<std::string> draft_model_types = {
        "draft-simple", "draft-eagle3", "draft-mtp", "draft-dflash",
        "draft-dspark", "draft-dflash2", "draft-lilicorr",
    };

    if (!preset.is_object() || !preset.contains("ini") || !preset.at("ini").is_object() ||
        !preset.contains("request") || !preset.at("request").is_object()) {
        error = "preset must contain ini and request objects";
        return false;
    }
    const json & ini = preset.at("ini");
    const json & request = preset.at("request");
    const std::string id = json_string_or(preset, "model_id");
    if (!store_entry_id_ok(id)) {
        // Legacy launcher customs use custom/<hash>/<file> ids; the store
        // API only accepts plain file names (see Save-Rdna2StoreCustomPreset).
        error = "model_id must be a plain .gguf file name: " + id;
        return false;
    }

    auto ini_value = [&](const char * key) -> std::string {
        if (!ini.contains(key)) {
            return "";
        }
        return ini_string(ini.at(key));
    };
    auto has_ini = [&](const char * key) { return ini.contains(key); };

    auto check_int = [&](const char * key, long long lo, long long hi) -> bool {
        long long value = 0;
        const std::string text = ini_value(key);
        if (!parse_long_strict(text, value) || value < lo || value > hi) {
            error = std::string("ini.") + key + " must be an integer in [" +
                    std::to_string(lo) + ", " + std::to_string(hi) + "], got: " + text;
            return false;
        }
        return true;
    };

    if (cache_types.count(ini_value("cache-type-k")) == 0) {
        error = "ini.cache-type-k is not a server-supported cache type: " + ini_value("cache-type-k");
        return false;
    }
    if (cache_types.count(ini_value("cache-type-v")) == 0) {
        error = "ini.cache-type-v is not a server-supported cache type: " + ini_value("cache-type-v");
        return false;
    }
    if (load_modes.count(ini_value("load-mode")) == 0) {
        error = "ini.load-mode is not a server-supported load mode: " + ini_value("load-mode");
        return false;
    }
    const std::string flash = ini_value("flash-attn");
    if (flash != "on" && flash != "off" && flash != "auto") {
        error = "ini.flash-attn must be on, off or auto: " + flash;
        return false;
    }
    const std::string kv_unified = ini_value("kv-unified");
    if (kv_unified != "true" && kv_unified != "false") {
        error = "ini.kv-unified must be true or false: " + kv_unified;
        return false;
    }
    if (has_ini("jinja") && ini_value("jinja") != "true") {
        error = "ini.jinja must be true (the launcher always passes --jinja)";
        return false;
    }
    const std::string spec_type = has_ini("spec-type") ? ini_value("spec-type") : "none";
    if (spec_types.count(spec_type) == 0) {
        error = "ini.spec-type is not a server-supported speculative type: " + spec_type;
        return false;
    }
    if (has_ini("spec-draft-model") &&
        placeholder_file(ini_value("spec-draft-model"), "@DRAFT_ROOT@/").empty()) {
        error = "ini.spec-draft-model must be @DRAFT_ROOT@/<file>";
        return false;
    }
    if (draft_model_types.count(spec_type) != 0 &&
        placeholder_file(ini_value("spec-draft-model"), "@DRAFT_ROOT@/").empty()) {
        error = "spec-type " + spec_type + " needs a draft model (@DRAFT_ROOT@/<file>)";
        return false;
    }
    if (has_ini("spec-draft-n-max") && !check_int("spec-draft-n-max", 0, INT64_MAX)) {
        return false;
    }
    if (has_ini("spec-draft-n-min") && !check_int("spec-draft-n-min", INT64_MIN, INT64_MAX)) {
        return false;
    }
    if (has_ini("spec-draft-n-ubatch") && !check_int("spec-draft-n-ubatch", 0, INT64_MAX)) {
        return false;
    }
    if (has_ini("spec-draft-ngl")) {
        const std::string ngl = ini_value("spec-draft-ngl");
        long long parsed_ngl = 0;
        if (ngl != "auto" && ngl != "all" && !parse_long_strict(ngl, parsed_ngl)) {
            error = "ini.spec-draft-ngl must be auto, all or an integer: " + ngl;
            return false;
        }
    }
    if (has_ini("spec-draft-threads") && !check_int("spec-draft-threads", INT64_MIN, INT64_MAX)) {
        return false;
    }
    if (has_ini("spec-draft-threads-batch") && !check_int("spec-draft-threads-batch", INT64_MIN, INT64_MAX)) {
        return false;
    }
    for (const char * draft_cache_key : { "spec-draft-type-k", "spec-draft-type-v" }) {
        if (has_ini(draft_cache_key) && cache_types.count(ini_value(draft_cache_key)) == 0) {
            error = std::string("ini.") + draft_cache_key + " is not a server-supported cache type: " + ini_value(draft_cache_key);
            return false;
        }
    }
    for (const char * draft_float_key : { "spec-draft-p-min", "spec-draft-p-split" }) {
        if (has_ini(draft_float_key)) {
            double parsed_float = 0;
            if (!parse_double_strict(ini_value(draft_float_key), parsed_float)) {
                error = std::string("ini.") + draft_float_key + " must be a finite number: " + ini_value(draft_float_key);
                return false;
            }
        }
    }
    if (has_ini("spec-draft-sampling")) {
        const std::string sampling = ini_value("spec-draft-sampling");
        if (sampling != "greedy" && sampling != "probabilistic") {
            error = "ini.spec-draft-sampling must be greedy or probabilistic: " + sampling;
            return false;
        }
    }
    if (has_ini("spec-draft-backend-sampling")) {
        const std::string backend = ini_value("spec-draft-backend-sampling");
        if (backend != "true" && backend != "false") {
            error = "ini.spec-draft-backend-sampling must be true or false: " + backend;
            return false;
        }
    }
    if (has_ini("spec-draft-device")) {
        const std::string device = ini_value("spec-draft-device");
        const bool device_ok = !device.empty() &&
            device.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_,.-") == std::string::npos;
        if (!device_ok) {
            error = "ini.spec-draft-device must be a comma-separated device list: " + device;
            return false;
        }
    }
    if (has_ini("spec-ngram-mod-n-min") && !check_int("spec-ngram-mod-n-min", 0, 1024)) {
        return false;
    }
    if (has_ini("spec-ngram-mod-n-max") && !check_int("spec-ngram-mod-n-max", 0, 1024)) {
        return false;
    }
    if (has_ini("spec-ngram-mod-n-match") && !check_int("spec-ngram-mod-n-match", 1, 1024)) {
        return false;
    }
    if (has_ini("spec-grammar-forced-n-max") && !check_int("spec-grammar-forced-n-max", 1, 1024)) {
        return false;
    }
    if (!check_int("threads", 1, INT64_MAX) || !check_int("threads-batch", 1, INT64_MAX) ||
        !check_int("b", 1, INT64_MAX) || !check_int("ub", 1, INT64_MAX) ||
        !check_int("ctx-checkpoints", 0, INT64_MAX) ||
        !check_int("checkpoint-min-step", 1, INT64_MAX) ||
        !check_int("n-predict", -1, INT64_MAX)) {
        return false;
    }
    if (has_ini("n-gpu-layers") && !check_int("n-gpu-layers", 0, INT64_MAX)) {
        return false;
    }
    if (has_ini("np") && !check_int("np", 1, INT64_MAX)) {
        return false;
    }
    if (has_ini("kv-tail-tokens") && !check_int("kv-tail-tokens", 0, INT64_MAX)) {
        return false;
    }
    if (has_ini("image-max-tokens") && !check_int("image-max-tokens", 0, INT64_MAX)) {
        return false;
    }
    if (has_ini("lazy-mode")) {
        const std::string lazy = ini_value("lazy-mode");
        if (lazy != "on" && lazy != "auto" && lazy != "off") {
            error = "ini.lazy-mode must be on, auto or off: " + lazy;
            return false;
        }
    }

    double ini_temp = 0;
    if (!parse_double_strict(ini_value("temp"), ini_temp) || ini_temp < 0) {
        error = "ini.temp must be a finite number >= 0: " + ini_value("temp");
        return false;
    }
    if (!request.contains("temperature") || !request.at("temperature").is_number()) {
        error = "request.temperature must be a finite number >= 0";
        return false;
    }
    const double req_temp = request.at("temperature").get<double>();
    if (!std::isfinite(req_temp) || req_temp < 0 || std::fabs(ini_temp - req_temp) > 1e-9) {
        error = "ini.temp must equal request.temperature (both finite, >= 0)";
        return false;
    }

    // Native context: prefer the GGUF header itself when the model file is
    // readable; fall back to the client-supplied value (launcher GUI reads
    // the header, so the two agree on the supported flows).
    const std::string model_path = paths.is_object() ? json_string_or(paths, "model") : "";
    uint32_t probed_ctx = 0;
    long long native_context = preset.value("native_context_length", 0LL);
    if (!model_path.empty() && read_gguf_native_context(model_path, probed_ctx)) {
        native_context = probed_ctx;
    }
    if (native_context < 1) {
        error = "preset does not record a usable native context length";
        return false;
    }
    long long context_value = 0;
    if (!parse_long_strict(ini_value("c"), context_value) || context_value < 1) {
        error = "ini.c must be a positive integer: " + ini_value("c");
        return false;
    }
    if (context_value > native_context) {
        error = "ini.c exceeds the native context length";
        return false;
    }
    if (context_value > 750000) {
        error = "ini.c is outside the supported range (max 750000)";
        return false;
    }

    const std::string model_placeholder = ini_value("model");
    const std::string model_file = placeholder_file(model_placeholder, "@MODEL_ROOT@/");
    if (model_file.empty()) {
        error = "ini.model must be @MODEL_ROOT@/<file>";
        return false;
    }
    if (model_file != path_basename(id)) {
        error = "ini.model must name the preset model file";
        return false;
    }
    const bool vision = preset.value("vision", false);
    if (has_ini("mmproj")) {
        if (placeholder_file(ini_value("mmproj"), "@PROJECTOR_ROOT@/").empty()) {
            error = "ini.mmproj must be @PROJECTOR_ROOT@/<file>";
            return false;
        }
        if (!vision) {
            error = "preset has a projector but vision is disabled";
            return false;
        }
    }
    if (has_ini("ple")) {
        if (placeholder_file(ini_value("ple"), "@MODEL_ROOT@/").empty()) {
            error = "ini.ple must be @MODEL_ROOT@/<file>";
            return false;
        }
        if (ini_value("lazy-mode") != "on") {
            error = "ini.ple requires ini.lazy-mode = on";
            return false;
        }
    }

    auto req_int = [&](const char * key, long long lo, long long hi) -> bool {
        if (!request.contains(key) || !request.at(key).is_number()) {
            error = std::string("request.") + key + " must be a whole number";
            return false;
        }
        const double raw = request.at(key).get<double>();
        if (std::floor(raw) != raw || raw < (double) lo || raw > (double) hi) {
            error = std::string("request.") + key + " is outside its supported range";
            return false;
        }
        return true;
    };
    auto req_float = [&](const char * key, double lo, double hi) -> bool {
        if (!request.contains(key) || !request.at(key).is_number()) {
            error = std::string("request.") + key + " must be a number";
            return false;
        }
        const double raw = request.at(key).get<double>();
        if (!std::isfinite(raw) || raw < lo || raw > hi) {
            error = std::string("request.") + key + " is outside its supported range";
            return false;
        }
        return true;
    };
    // Sampler domains (common/sampling.cpp): penalties throw only on
    // non-finite values (repeat also <= 0); top_p/min_p out of range merely
    // disable their samplers, so finite is the engine-true bound.
    const double dbl_max = DBL_MAX;
    if (!req_int("max_tokens", 0, INT64_MAX) || !req_float("top_p", -dbl_max, dbl_max) ||
        !req_int("top_k", 0, INT64_MAX) || !req_float("min_p", -dbl_max, dbl_max) ||
        !req_float("presence_penalty", -dbl_max, dbl_max) ||
        !req_float("frequency_penalty", -dbl_max, dbl_max)) {
        return false;
    }
    if (!req_float("repeat_penalty", 0, dbl_max)) {
        return false;
    }
    if (request.at("repeat_penalty").get<double>() <= 0) {
        error = "request.repeat_penalty must be finite and greater than 0";
        return false;
    }
    if (!request.contains("parallel_tool_calls") || !request.at("parallel_tool_calls").is_boolean()) {
        error = "request.parallel_tool_calls must be true or false";
        return false;
    }
    const std::string tool_choice = json_string_or(request, "tool_choice");
    if (tool_choice != "auto" && tool_choice != "none" && tool_choice != "required") {
        error = "request.tool_choice must be auto, none or required";
        return false;
    }
    if (request.contains("reasoning_effort")) {
        const std::string effort = json_string_or(request, "reasoning_effort");
        if (effort.empty() || effort.size() > 32) {
            error = "request.reasoning_effort is invalid";
            return false;
        }
    }
    if (request.contains("chat_template_kwargs") && !request.at("chat_template_kwargs").is_object()) {
        error = "request.chat_template_kwargs must be an object";
        return false;
    }
    if (preset.contains("preserve_historical_reasoning") &&
        !preset.at("preserve_historical_reasoning").is_boolean()) {
        error = "preserve_historical_reasoning must be true or false";
        return false;
    }

    // File checks mirror Test-Rdna2ModelPaths (existence + GGUF magic +
    // placeholder base names). Paths come from the client; this server is
    // a local single-user runtime, guarded by the loopback/key posture.
    if (!paths.is_object()) {
        error = "paths object is required";
        return false;
    }
    auto path_string = [&](const char * key) { return json_string_or(paths, key); };
    if (model_path.empty() || !check_gguf_file(model_path, error)) {
        return false;
    }
    if (path_basename(model_path) != model_file) {
        error = "model path file name does not match ini.model";
        return false;
    }
    if (has_ini("mmproj")) {
        const std::string projector = path_string("projector");
        if (projector.empty() || !check_gguf_file(projector, error)) {
            return false;
        }
        if (path_basename(projector) != placeholder_file(ini_value("mmproj"), "@PROJECTOR_ROOT@/")) {
            error = "projector path file name does not match ini.mmproj";
            return false;
        }
    }
    if (has_ini("chat-template-file")) {
        const std::string tpl = path_string("template");
        if (tpl.empty() || !check_template_file(tpl, error)) {
            return false;
        }
    }
    if (has_ini("ple")) {
        const std::string ple = path_string("ple");
        if (ple.empty() || !check_gguf_file(ple, error)) {
            return false;
        }
        if (path_basename(ple) != placeholder_file(ini_value("ple"), "@MODEL_ROOT@/")) {
            error = "PLE path file name does not match ini.ple";
            return false;
        }
    }
    if (has_ini("spec-draft-model")) {
        const std::string draft = path_string("draft");
        if (draft.empty() || !check_gguf_file(draft, error)) {
            return false;
        }
        if (path_basename(draft) != placeholder_file(ini_value("spec-draft-model"), "@DRAFT_ROOT@/")) {
            error = "draft path file name does not match ini.spec-draft-model";
            return false;
        }
    }
    return true;
}

namespace {

bool guard_ok(bool loopback_only, bool has_api_keys, std::unique_ptr<server_http_res> & res) {
    if (!loopback_only && !has_api_keys) {
        fail(res, "preset store is only available on loopback or with an API key",
             ERROR_TYPE_PERMISSION);
        return false;
    }
    return true;
}

std::filesystem::path store_file_path() {
    return std::filesystem::path(store_path());
}

server_http_context::handler_t make_handler(bool loopback_only, bool has_api_keys, int operation) {
    // operation: 0=list, 1=create, 2=update, 3=delete
    return [loopback_only, has_api_keys, operation](const server_http_req & req) {
        auto res = std::make_unique<server_http_res>();
        if (!guard_ok(loopback_only, has_api_keys, res)) {
            return res;
        }
        const std::filesystem::path path = store_file_path();
        const bool store_available = !path.empty();

        if (operation == 0) {
            json merged = load_catalog_presets();
            if (store_available) {
                bool ok = true;
                const json stored = read_store_presets(path, ok);
                if (!ok) {
                    fail(res, "preset store file is unreadable", ERROR_TYPE_SERVER);
                    return res;
                }
                // Store wins on ID collision (same precedence as the
                // launcher merge), keeping the catalog slot position.
                for (const auto & entry : stored) {
                    const std::string eid = json_string_or(entry, "model_id");
                    json classified = entry;
                    bool replaced = false;
                    for (auto & existing : merged) {
                        if (json_string_or(existing, "model_id") == eid && !eid.empty()) {
                            classified["source"] = "custom-override";
                            existing = classified;
                            replaced = true;
                            break;
                        }
                    }
                    if (!replaced) {
                        classified["source"] = "store";
                        merged.push_back(classified);
                    }
                }
            }
            res_ok(res, { { "presets", merged }, { "store_available", store_available } });
            return res;
        }

        if (!store_available) {
            fail(res, "preset store unavailable (LLAMA_MEMORY_ARCHIVE_DIR is not set)",
                 ERROR_TYPE_NOT_SUPPORTED);
            return res;
        }

        json body;
        try {
            body = json::parse(req.body);
        } catch (...) {
            fail(res, "request body must be JSON", ERROR_TYPE_INVALID_REQUEST);
            return res;
        }

        if (operation == 3) {
            const std::string target = json_string_or(body, "model_id");
            if (target.empty()) {
                fail(res, "model_id is required", ERROR_TYPE_INVALID_REQUEST);
                return res;
            }
            std::lock_guard<std::mutex> lock(store_mutex());
            bool ok = true;
            json stored = read_store_presets(path, ok);
            if (!ok) {
                fail(res, "preset store file is unreadable", ERROR_TYPE_SERVER);
                return res;
            }
            json kept = json::array();
            bool found = false;
            for (const auto & entry : stored) {
                if (json_string_or(entry, "model_id") == target) {
                    found = true;
                } else {
                    kept.push_back(entry);
                }
            }
            if (!found) {
                for (const auto & entry : load_catalog_presets()) {
                    if (json_string_or(entry, "model_id") == target) {
                        fail(res, "built-in presets are read-only", ERROR_TYPE_PERMISSION);
                        return res;
                    }
                }
                fail(res, "custom preset not found: " + target, ERROR_TYPE_NOT_FOUND);
                return res;
            }
            std::string error;
            if (!write_store_presets(path, kept, error)) {
                fail(res, error, ERROR_TYPE_SERVER);
                return res;
            }
            res_ok(res, { { "success", true } });
            return res;
        }

        if (!body.is_object() || !body.contains("preset") || !body.contains("paths")) {
            fail(res, "body must contain preset and paths objects", ERROR_TYPE_INVALID_REQUEST);
            return res;
        }
        json preset = body.at("preset");
        const json paths = body.at("paths");
        const std::string id = json_string_or(preset, "model_id");
        std::string error;
        if (!validate_custom_preset(preset, paths, error)) {
            fail(res, error, ERROR_TYPE_INVALID_REQUEST);
            return res;
        }
        // Normalize the stored entry shape (same fields the launcher writes).
        json entry = {
            { "model_id", id },
            { "alias", json_string_or(preset, "alias", id) },
            { "vision", preset.value("vision", false) },
            { "custom", true },
            { "native_context_length", preset.value("native_context_length", 0) },
            { "context_capped", preset.value("context_capped", false) },
            { "gguf_architecture", json_string_or(preset, "gguf_architecture") },
            { "gguf_name", json_string_or(preset, "gguf_name") },
            { "has_chat_template", preset.value("has_chat_template", false) },
            { "embedded_vision", preset.value("embedded_vision", false) },
            { "paths", paths },
            { "ini", preset.at("ini") },
            { "request", preset.at("request") },
        };
        if (preset.contains("preserve_historical_reasoning")) {
            entry["preserve_historical_reasoning"] = preset.at("preserve_historical_reasoning");
        }

        std::lock_guard<std::mutex> lock(store_mutex());
        bool ok = true;
        json stored = read_store_presets(path, ok);
        if (!ok) {
            fail(res, "preset store file is unreadable", ERROR_TYPE_SERVER);
            return res;
        }
        bool exists = false;
        json next = json::array();
        for (const auto & existing : stored) {
            if (json_string_or(existing, "model_id") == id) {
                exists = true;
                if (operation == 2) {
                    next.push_back(entry);
                }
            } else {
                next.push_back(existing);
            }
        }
        if (operation == 1 && exists) {
            res->status = 409;
            res->data = safe_json_to_str({{ "error", { { "message", "custom preset already exists: " + id },
                                                        { "type", "conflict_error" },
                                                        { "code", 409 } } }});
            return res;
        }
        if (operation == 2 && !exists) {
            fail(res, "custom preset not found: " + id, ERROR_TYPE_NOT_FOUND);
            return res;
        }
        if (operation == 1) {
            next.push_back(entry);
        }
        if (!write_store_presets(path, next, error)) {
            fail(res, error, ERROR_TYPE_SERVER);
            return res;
        }
        res->status = operation == 1 ? 201 : 200;
        res->data = safe_json_to_str(json{{ "success", true }, { "preset", entry }});
        return res;
    };
}

} // namespace

server_http_context::handler_t make_list_handler(bool loopback_only, bool has_api_keys) {
    return make_handler(loopback_only, has_api_keys, 0);
}
server_http_context::handler_t make_create_handler(bool loopback_only, bool has_api_keys) {
    return make_handler(loopback_only, has_api_keys, 1);
}
server_http_context::handler_t make_update_handler(bool loopback_only, bool has_api_keys) {
    return make_handler(loopback_only, has_api_keys, 2);
}
server_http_context::handler_t make_delete_handler(bool loopback_only, bool has_api_keys) {
    return make_handler(loopback_only, has_api_keys, 3);
}

} // namespace server_presets
