#include "server-media-gen.h"
#include "server-log-service.h"
#include "subproc.h"
#include "server-auto-ssd.h"
#include "base64.hpp"
#include "hash/hash.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cctype>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#include <io.h>
#include <fcntl.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif
namespace server_media_gen {
namespace {
namespace fs = std::filesystem;
std::string digest(const std::string & s) { return hash_sha256_hex(s.data(), s.size()); }
std::string file_hash(const fs::path & p) { return server_auto_ssd::sha_file(p); }
std::string new_id() {
    static std::atomic<uint64_t> serial{0};
    std::random_device rd;
    return digest(std::to_string(rd()) + ":" + std::to_string(rd()) + ":" +
        std::to_string(std::chrono::high_resolution_clock::now().time_since_epoch().count()) +
        ":" + std::to_string(++serial)).substr(0, 32);
}
json failure(const std::string & why) { return {{"ok", false}, {"error", why}}; }
std::string read_text(const fs::path & p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + p.u8string());
    return {std::istreambuf_iterator<char>(in), {}};
}
void flush_artifact(const fs::path & path) {
#ifdef _WIN32
    HANDLE h = CreateFileW(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open media artifact for flush");
    const bool ok = FlushFileBuffers(h);
    CloseHandle(h);
    if (!ok) throw std::runtime_error("cannot flush media artifact");
#else
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open media artifact for flush");
    const bool ok = fsync(fd) == 0;
    close(fd);
    if (!ok) throw std::runtime_error("cannot flush media artifact");
#endif
}
void publish(const fs::path & path, const std::string & bytes) {
    fs::create_directories(path.parent_path());
    const auto tmp = fs::u8path(path.u8string() + "." + new_id() + ".tmp");
#ifdef _WIN32
    HANDLE h = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot create media receipt");
    DWORD written = 0;
    bool ok = bytes.size() <= MAXDWORD && WriteFile(h, bytes.data(), (DWORD)bytes.size(), &written, nullptr)
        && written == bytes.size() && FlushFileBuffers(h);
    CloseHandle(h);
    if (!ok || !MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        DeleteFileW(tmp.c_str());
        throw std::runtime_error("cannot publish media receipt");
    }
#else
    int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0) throw std::runtime_error("cannot create media receipt");
    size_t at = 0;
    while (at < bytes.size()) { auto n = write(fd, bytes.data()+at, bytes.size()-at); if (n <= 0) break; at += n; }
    bool ok = at == bytes.size() && fsync(fd) == 0;
    close(fd);
    if (!ok || rename(tmp.c_str(), path.c_str()) != 0) {
        unlink(tmp.c_str());
        throw std::runtime_error("cannot publish media receipt");
    }
    int dir = open(path.parent_path().c_str(), O_RDONLY);
    if (dir >= 0) { fsync(dir); close(dir); }
#endif
}
bool beneath(const fs::path & path, const fs::path & root) {
    std::error_code ec;
    auto p = fs::weakly_canonical(path, ec);
    if (ec) return false;
    auto r = fs::weakly_canonical(root, ec);
    if (ec) return false;
    auto a = p.begin(), b = r.begin();
    for (; b != r.end(); ++a, ++b) if (a == p.end() || *a != *b) return false;
    return a != p.end();
}
bool looks_like_supported_image(const fs::path & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    unsigned char b[18]{};
    in.read(reinterpret_cast<char *>(b), sizeof(b));
    const auto n = static_cast<size_t>(in.gcount());
    auto starts = [&](const char * m, size_t len) {
        return n >= len && std::memcmp(b, m, len) == 0;
    };
    if (starts("\x89PNG\r\n\x1a\n", 8)) return true;
    if (n >= 3 && b[0] == 0xFF && b[1] == 0xD8 && b[2] == 0xFF) return true;
    if (starts("GIF87a", 6) || starts("GIF89a", 6)) return true;
    if (n >= 2 && b[0] == 'B' && b[1] == 'M') return true;
    if (n >= 2 && b[0] == 'P' && b[1] >= '5' && b[1] <= '6') return true;
    if (starts("8BPS", 4)) return true;
    if (n >= 10 && (std::memcmp(b, "#?RADIANCE", 10) == 0 || std::memcmp(b, "#?RGBE", 6) == 0)) return true;
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    if (ext == ".tga" && n >= 18) return true;
    return false;
}
std::string image_mime_from_header(const std::string & bytes, std::string & ext_out) {
    const auto * b = reinterpret_cast<const unsigned char *>(bytes.data());
    const size_t n = bytes.size();
    auto starts = [&](const char * m, size_t len) { return n >= len && std::memcmp(b, m, len) == 0; };
    if (starts("\x89PNG\r\n\x1a\n", 8)) { ext_out = ".png"; return "image/png"; }
    if (n >= 3 && b[0] == 0xFF && b[1] == 0xD8 && b[2] == 0xFF) { ext_out = ".jpg"; return "image/jpeg"; }
    if (starts("GIF87a", 6) || starts("GIF89a", 6)) { ext_out = ".gif"; return "image/gif"; }
    if (n >= 2 && b[0] == 'B' && b[1] == 'M') { ext_out = ".bmp"; return "image/bmp"; }
    return {};
}
bool looks_like_wav_bytes(const std::string & bytes) {
    if (bytes.size() < 44) return false;
    if (std::memcmp(bytes.data(), "RIFF", 4) != 0 || std::memcmp(bytes.data() + 8, "WAVE", 4) != 0) return false;
    auto u32 = [&](size_t o) -> uint32_t {
        return uint32_t(uint8_t(bytes[o])) | (uint32_t(uint8_t(bytes[o + 1])) << 8) |
               (uint32_t(uint8_t(bytes[o + 2])) << 16) | (uint32_t(uint8_t(bytes[o + 3])) << 24);
    };
    auto u16 = [&](size_t o) -> uint16_t {
        return uint16_t(uint8_t(bytes[o])) | (uint16_t(uint8_t(bytes[o + 1])) << 8);
    };
    const uint32_t riff_sz = u32(4);
    if (riff_sz < 36 || size_t(riff_sz) + 8 > bytes.size() + 1) return false;
    bool saw_fmt = false, saw_data = false;
    for (size_t at = 12; at + 8 <= bytes.size();) {
        const uint32_t sz = u32(at + 4);
        const size_t body = at + 8;
        if (sz > bytes.size() - body) break;
        if (std::memcmp(bytes.data() + at, "fmt ", 4) == 0 && sz >= 16) {
            const uint16_t fmt = u16(body);
            const uint16_t ch = u16(body + 2);
            const uint32_t sr = u32(body + 4);
            const uint16_t bps = u16(body + 14);
            if (((fmt == 1 && bps == 16) || (fmt == 3 && bps == 32)) && ch >= 1 && ch <= 32767 && sr >= 1) saw_fmt = true;
        } else if (std::memcmp(bytes.data() + at, "data", 4) == 0 && sz > 0) {
            saw_data = true;
        }
        const size_t pad = sz & 1u;
        if (pad > bytes.size() - body - sz) break;
        at = body + sz + pad;
    }
    return saw_fmt && saw_data;
}
bool looks_like_wav_file(const fs::path & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    in.seekg(0, std::ios::end);
    const std::streamoff file_end = in.tellg();
    if (file_end < 44) return false;
    in.seekg(0, std::ios::beg);
    unsigned char hdr[12]{};
    if (!in.read(reinterpret_cast<char *>(hdr), 12) ||
        std::memcmp(hdr, "RIFF", 4) != 0 ||
        std::memcmp(hdr + 8, "WAVE", 4) != 0) return false;
    auto u32 = [](const unsigned char * p) -> uint32_t {
        return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    };
    auto u16 = [](const unsigned char * p) -> uint16_t {
        return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
    };
    const uint32_t riff_sz = u32(hdr + 4);
    if (riff_sz < 36 || uint64_t(riff_sz) + 8 > uint64_t(file_end) + 1) return false;
    bool saw_fmt = false, saw_data = false;
    std::streamoff pos = 12;
    while (pos + 8 <= file_end && (!saw_fmt || !saw_data)) {
        in.seekg(pos, std::ios::beg);
        unsigned char chdr[8]{};
        if (!in.read(reinterpret_cast<char *>(chdr), 8)) break;
        const uint32_t sz = u32(chdr + 4);
        const std::streamoff body = pos + 8;
        if (uint64_t(sz) > uint64_t(file_end - body)) break;
        if (std::memcmp(chdr, "fmt ", 4) == 0 && sz >= 16) {
            unsigned char fmtb[16]{};
            if (!in.read(reinterpret_cast<char *>(fmtb), 16)) break;
            const uint16_t fmt = u16(fmtb);
            const uint16_t ch = u16(fmtb + 2);
            const uint32_t sr = u32(fmtb + 4);
            const uint16_t bps = u16(fmtb + 14);
            if (((fmt == 1 && bps == 16) || (fmt == 3 && bps == 32)) && ch >= 1 && ch <= 32767 && sr >= 1) saw_fmt = true;
        } else if (std::memcmp(chdr, "data", 4) == 0 && sz > 0) {
            saw_data = true;
        }
        const uint64_t step = uint64_t(sz) + (sz & 1u);
        if (step > uint64_t(file_end - body)) break;
        pos = body + std::streamoff(step);
    }
    return saw_fmt && saw_data;
}
std::string safe_filename_stem(const std::string & raw) {
    std::string base = fs::u8path(raw).stem().u8string();
    std::string out;
    for (unsigned char c : base) {
        if (std::isalnum(c) || c == '-' || c == '_') out.push_back(char(c));
        else if (c == ' ' || c == '.') out.push_back('-');
    }
    return out.empty() ? "reference" : out;
}
std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return s;
}
std::string current_executable();
fs::path package_root_dir() {
    const std::string exe = current_executable();
    if (!exe.empty()) {
        const fs::path exe_dir = fs::u8path(exe).parent_path();
        const std::string name = to_lower(exe_dir.filename().u8string());
        if (name == "bin") return exe_dir.parent_path();
        return exe_dir;
    }
    return fs::current_path();
}
fs::path default_config_path(const std::string & workspace) {
    const char * env = std::getenv("BEELLAMA_MEDIA_PROFILES_CONFIG");
    if (env && *env) return fs::u8path(env);
    if (!workspace.empty()) return fs::u8path(workspace) / "media-profiles.json";
    return fs::current_path() / "media-profiles.json";
}
fs::path resolve_config_path(const std::string & raw, const fs::path & base_dir) {
    if (raw.empty()) return {};
    fs::path p = fs::u8path(raw);
    if (p.is_absolute()) return fs::weakly_canonical(p);
    return fs::weakly_canonical(base_dir / p);
}
fs::path default_output_root(const std::string & workspace) {
    if (!workspace.empty()) {
        const fs::path ws = fs::u8path(workspace);
        if (to_lower(ws.filename().u8string()) == "workspace" && ws.has_parent_path()) {
            return ws.parent_path() / "media-output";
        }
        return ws / "media-output";
    }
    return package_root_dir() / "user-data" / "media-output";
}
fs::path default_worker_path(const char * exe_name) {
    const std::string exe = current_executable();
    if (!exe.empty()) {
        const fs::path exe_dir = fs::u8path(exe).parent_path();
        const fs::path direct = exe_dir / exe_name;
        if (fs::is_regular_file(direct)) return direct;
    }
    return package_root_dir() / "bin" / exe_name;
}
std::string resolved_media_worker_exe(const json & cfg) {
    const fs::path pkg = package_root_dir();
    if (cfg.contains("worker_path") && cfg.at("worker_path").is_string() && !cfg.at("worker_path").get<std::string>().empty()) {
        return resolve_config_path(cfg.at("worker_path").get<std::string>(), pkg).u8string();
    }
    return default_worker_path("rdna2-media-worker.exe").u8string();
}
std::string resolved_audio_worker_exe(const json & cfg) {
    const fs::path pkg = package_root_dir();
    if (cfg.contains("audio_worker_path") && cfg.at("audio_worker_path").is_string() && !cfg.at("audio_worker_path").get<std::string>().empty()) {
        return resolve_config_path(cfg.at("audio_worker_path").get<std::string>(), pkg).u8string();
    }
    if (cfg.contains("worker_path") && cfg.at("worker_path").is_string() && !cfg.at("worker_path").get<std::string>().empty()) {
        const fs::path media_exe = resolve_config_path(cfg.at("worker_path").get<std::string>(), pkg);
        const fs::path sibling = media_exe.parent_path() / "rdna2-audio-worker.exe";
        if (fs::is_regular_file(sibling)) return sibling.u8string();
    }
    return default_worker_path("rdna2-audio-worker.exe").u8string();
}
fs::path resolved_output_root_dir(const std::string & workspace, const json & cfg) {
    const fs::path pkg = package_root_dir();
    if (cfg.contains("output_root") && cfg.at("output_root").is_string() && !cfg.at("output_root").get<std::string>().empty()) {
        const fs::path raw = fs::u8path(cfg.at("output_root").get<std::string>());
        if (raw.is_absolute()) return raw;
        return fs::weakly_canonical(pkg / raw);
    }
    return default_output_root(workspace);
}
std::vector<fs::path> approved_model_roots(const std::string & workspace, const json & cfg) {
    std::vector<fs::path> roots;
    auto push_if_abs = [&](const fs::path & r) {
        if (r.empty() || !r.is_absolute()) return;
        std::error_code ec;
        const auto c = fs::weakly_canonical(r, ec);
        if (!ec) roots.push_back(c);
    };
    if (cfg.contains("model_roots") && cfg.at("model_roots").is_array()) {
        for (const auto & item : cfg.at("model_roots")) {
            if (item.is_string()) push_if_abs(fs::u8path(item.get<std::string>()));
        }
    }
    const char * env_roots = std::getenv("BEELLAMA_MEDIA_MODEL_ROOTS");
    if (env_roots && *env_roots) {
        std::string s(env_roots);
#ifdef _WIN32
        const char sep = ';';
#else
        const char sep = ':';
#endif
        size_t pos = 0;
        while (pos <= s.size()) {
            const size_t next = s.find(sep, pos);
            const std::string part = s.substr(pos, next == std::string::npos ? std::string::npos : next - pos);
            if (!part.empty()) push_if_abs(fs::u8path(part));
            if (next == std::string::npos) break;
            pos = next + 1;
        }
    }
    if (!workspace.empty()) push_if_abs(fs::u8path(workspace));
    const fs::path pkg = package_root_dir();
    push_if_abs(pkg / "models");
#ifdef _WIN32
    // Respect explicit BEELLAMA_MEDIA_MODEL_ROOTS instead of overriding it with
    // the developer host's D:\models library (fixes isolated empty-root checks).
    if (!env_roots || !*env_roots) {
        push_if_abs(fs::u8path("D:\\models"));
    }
#endif
    // Smart ordering (H1): roots that actually contain model files sort
    // first so UI defaults scanning modelRoots[0] land somewhere populated
    // instead of an empty workspace. Stable within each group, so cfg/env
    // roots keep their priority among populated (and among empty) roots.
    // Membership is unchanged: approved roots still gate every scan path.
    const auto has_model_files = [](const fs::path & root) {
        std::error_code ec;
        if (!fs::is_directory(root, ec) || ec) return false;
        // Shallow bounded probe: breadth-first to depth 2, capped scan.
        std::vector<std::pair<fs::path, int>> pending{{root, 0}};
        size_t scanned = 0;
        while (!pending.empty() && scanned < 512) {
            auto [dir, depth] = pending.back();
            pending.pop_back();
            std::error_code dir_ec;
            fs::directory_iterator it(dir, fs::directory_options::skip_permission_denied, dir_ec);
            if (dir_ec) continue;
            fs::directory_iterator end;
            for (; it != end; it.increment(dir_ec)) {
                if (dir_ec) { dir_ec.clear(); continue; }
                if (++scanned > 512) break;
                try {
                    std::error_code entry_ec;
                    const bool is_file = it->is_regular_file(entry_ec);
                    if (!entry_ec && is_file) {
                        const std::string ext = to_lower(it->path().extension().u8string());
                        if (ext == ".gguf" || ext == ".safetensors") return true;
                    } else if (depth < 2) {
                        entry_ec.clear();
                        if (it->is_directory(entry_ec) && !entry_ec) pending.emplace_back(it->path(), depth + 1);
                    }
                } catch (...) {
                    continue;
                }
            }
        }
        return false;
    };
    std::stable_partition(roots.begin(), roots.end(), has_model_files);
    return roots;
}
bool has_allowed_model_extension(const fs::path & p) {
    const std::string ext = to_lower(p.extension().u8string());
    return ext == ".gguf" || ext == ".safetensors";
}
json config(const std::string & workspace) {
    const char * env = std::getenv("BEELLAMA_MEDIA_PROFILES_CONFIG");
    fs::path path = default_config_path(workspace);
    std::error_code ec;
    if ((!env || !*env) && (!fs::exists(path, ec) || ec)) {
        return {
            {"version", 1},
            {"worker_path", "bin/rdna2-media-worker.exe"},
            {"audio_worker_path", "bin/rdna2-audio-worker.exe"},
            {"output_root", default_output_root(workspace).u8string()},
            {"profiles", json::array()}
        };
    }
    auto j = json::parse(read_text(path));
    if (!j.is_object() || j.value("version",0) != 1 || !j.contains("profiles") || !j.at("profiles").is_array())
        throw std::runtime_error("invalid media profile configuration");
    return j;
}
const std::vector<std::string> & canonical_capabilities() {
    static const std::vector<std::string> caps = {
        "image", "video", "video_audio_conditioned", "video_audio_joint", "audio", "speech", "stt"
    };
    return caps;
}
std::string action_capability(const std::string & id_or_cap) {
    if (id_or_cap == "image" || id_or_cap == "create_image") return "image";
    if (id_or_cap == "video" || id_or_cap == "create_video") return "video";
    if (id_or_cap == "video_audio_conditioned" || id_or_cap == "create_video_from_audio") return "video_audio_conditioned";
    if (id_or_cap == "video_audio_joint" || id_or_cap == "create_video_with_audio") return "video_audio_joint";
    if (id_or_cap == "audio" || id_or_cap == "create_audio") return "audio";
    if (id_or_cap == "speech" || id_or_cap == "generate_speech") return "speech";
    if (id_or_cap == "stt" || id_or_cap == "asr" || id_or_cap == "transcribe") return "stt";
    return {};
}
std::string capability_kind(const std::string & cap) {
    if (cap == "video_audio_conditioned" || cap == "video_audio_joint") return "video";
    return cap;
}
bool has_nonempty_string(const json & obj, const char * key) {
    return obj.is_object() && obj.contains(key) && obj.at(key).is_string() && !obj.at(key).get<std::string>().empty();
}
std::string string_field(const json & obj, const char * key, const std::string & fallback = {}) {
    if (!obj.is_object() || !obj.contains(key) || !obj.at(key).is_string()) return fallback;
    return obj.at(key).get<std::string>();
}
json family_schemas() {
    return json::array({
        {
            {"family", "flux2"}, {"label", "FLUX.2 (Image)"}, {"kind", "image"},
            {"capabilities", json::array({"image"})},
            {"required_fields", json::array({"diffusion_path", "encoder_path", "vae_path"})},
            {"optional_fields", json::array()},
            {"defaults", {{"width", 512}, {"height", 512}, {"steps", 4}, {"guidance", 1.0}, {"sampler", "euler"}, {"scheduler", "flux2"}}},
        },
        {
            {"family", "qwen_image"}, {"label", "Qwen-Image (Image)"}, {"kind", "image"},
            {"capabilities", json::array({"image"})},
            {"required_fields", json::array({"diffusion_path", "encoder_path", "vae_path"})},
            {"optional_fields", json::array()},
            {"defaults", {{"width", 512}, {"height", 512}, {"steps", 8}, {"guidance", 1.0}, {"sampler", "euler"}, {"scheduler", "discrete"}}},
        },
        {
            {"family", "wan_ti2v"}, {"label", "Wan 2.2 TI2V (Video)"}, {"kind", "video"},
            {"capabilities", json::array({"video"})},
            {"required_fields", json::array({"diffusion_path", "encoder_path", "vae_path"})},
            {"optional_fields", json::array()},
            {"placement", {{"params_backend", "diffusion=disk,te=disk"}, {"max_vram_bytes", 16106127360ULL},
                           {"max_ram_bytes", 2147483648ULL}, {"segmented_compute", "on"},
                           {"disable_prefetch", false}, {"enable_mmap", false}, {"auto_fit", false}}},
            {"defaults", {{"width", 512}, {"height", 512}, {"steps", 12}, {"guidance", 1.0}, {"video_frames", 17}, {"fps", 16}}},
        },
        {
            {"family", "wan_s2v"}, {"label", "Wan 2.2 S2V (Video from audio)"}, {"kind", "video"},
            {"capabilities", json::array({"video_audio_conditioned"})},
            {"required_fields", json::array({"diffusion_path", "encoder_path", "vae_path", "audio_encoder_path"})},
            {"optional_fields", json::array()},
            {"defaults", {{"width", 512}, {"height", 512}, {"steps", 12}, {"guidance", 1.0}, {"video_frames", 25}, {"fps", 16}}},
        },
        {
            {"family", "ltx2"}, {"label", "LTX-2.3 / LTX-2.5 (Video + audio joint)"}, {"kind", "video"},
            {"capabilities", json::array({"video_audio_joint"})},
            {"required_fields", json::array({"diffusion_path", "encoder_path", "vae_path", "audio_vae_path", "embeddings_connectors_path"})},
            {"optional_fields", json::array()},
            {"placement", {{"params_backend", "diffusion=disk,te=disk"}, {"max_vram_bytes", 16106127360ULL},
                           {"max_ram_bytes", 6442450944ULL}, {"segmented_compute", "on"},
                           {"disable_prefetch", false}, {"enable_mmap", false}, {"auto_fit", false}}},
            {"defaults", {{"width", 512}, {"height", 512}, {"steps", 8}, {"guidance", 1.0}, {"video_frames", 25}, {"fps", 24},
                          {"latent_interp_2x", false}, {"latent_interp_alpha", 0.70}, {"latent_interp_mode", "slerp"},
                          {"interp_flow_scale", 0.5}, {"interp_rife_weights", ""}}},
        },
        {
            {"family", "stable_audio"}, {"label", "Stable Audio 3 (Music / SFX)"}, {"kind", "audio"},
            {"task", "gen"},
            {"capabilities", json::array({"audio"})},
            {"required_fields", json::array({"model_path"})},
            {"optional_fields", json::array()},
            {"defaults", {{"duration_seconds", 6.0}, {"steps", 8}, {"seed", 42}}},
        },
        {
            {"family", "qwen3_tts"}, {"label", "Qwen3-TTS (Speech)"}, {"kind", "speech"},
            {"task", "tts"},
            {"capabilities", json::array({"speech"})},
            {"required_fields", json::array({"model_path"})},
            {"optional_fields", json::array()},
            {"defaults", {{"speaker", "Ryan"}, {"language", "english"}}},
        },
        {
            {"family", "kokoro_tts"}, {"label", "Kokoro (Speech, CPU)"}, {"kind", "speech"},
            {"task", "tts"},
            {"backend", "cpu"},
            {"capabilities", json::array({"speech"})},
            {"required_fields", json::array({"model_path"})},
            {"optional_fields", json::array()},
            {"defaults", {{"language", "en-us"}, {"voice_id", "af_heart"}, {"threads", 4}}},
        },
        {
            {"family", "crisperwhisper"}, {"label", "Whisper / CrisperWhisper (STT, CPU)"}, {"kind", "stt"},
            {"task", "asr"},
            {"backend", "cpu"},
            {"capabilities", json::array({"stt"})},
            {"required_fields", json::array({"model_path"})},
            {"optional_fields", json::array()},
            {"defaults", {{"language", "en"}, {"threads", 4}}},
        },
        {
            {"family", "canary_asr"}, {"label", "Canary ASR (STT, CPU)"}, {"kind", "stt"},
            {"task", "asr"},
            {"backend", "cpu"},
            {"capabilities", json::array({"stt"})},
            {"required_fields", json::array({"model_path"})},
            {"optional_fields", json::array()},
            {"defaults", {{"language", "en"}, {"threads", 4}}},
        },
        {
            {"family", "kroko_asr"}, {"label", "Kroko ASR (STT, CPU)"}, {"kind", "stt"},
            {"task", "asr"},
            {"backend", "cpu"},
            {"capabilities", json::array({"stt"})},
            {"required_fields", json::array({"model_path"})},
            {"optional_fields", json::array()},
            {"defaults", {{"language", "en"}, {"threads", 4}}},
        },
    });
}
static std::vector<std::string> read_kokoro_voices_gguf(const fs::path & path) {
    std::vector<std::string> voices;
    std::ifstream f(path, std::ios::binary);
    if (!f) return voices;
    f.seekg(0, std::ios::end);
    const std::streamoff file_end = f.tellg();
    if (file_end < 24) return voices;
    f.seekg(0, std::ios::beg);
    char magic[4]{};
    if (!f.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) return voices;
    uint32_t ver = 0; uint64_t nt = 0, nkv = 0;
    if (!f.read(reinterpret_cast<char *>(&ver), 4) ||
        !f.read(reinterpret_cast<char *>(&nt), 8) ||
        !f.read(reinterpret_cast<char *>(&nkv), 8) ||
        (ver != 2 && ver != 3)) return voices;
    auto can_advance = [&](uint64_t bytes) -> bool {
        if (bytes > uint64_t(std::numeric_limits<std::streamoff>::max())) return false;
        const std::streamoff pos = f.tellg();
        if (pos < 0 || pos > file_end) return false;
        return bytes <= uint64_t(file_end - pos);
    };
    auto skip_bytes = [&](uint64_t bytes) -> bool {
        if (!can_advance(bytes)) return false;
        f.seekg(std::streamoff(bytes), std::ios::cur);
        return bool(f);
    };
    auto rstr = [&](std::string & out) -> bool {
        uint64_t n = 0;
        if (!f.read(reinterpret_cast<char *>(&n), 8) || n > (1u << 24) || !can_advance(n)) return false;
        out.resize(size_t(n));
        return n == 0 || bool(f.read(&out[0], std::streamsize(n)));
    };
    auto skip_val = [&](auto && self, uint32_t vt, int depth) -> bool {
        if (depth > 8) return false;
        switch (vt) {
            case 0: case 1: case 7: return skip_bytes(1);
            case 2: case 3: return skip_bytes(2);
            case 4: case 5: case 6: return skip_bytes(4);
            case 10: case 11: case 12: return skip_bytes(8);
            case 8: {
                uint64_t n = 0;
                if (!f.read(reinterpret_cast<char *>(&n), 8)) return false;
                return skip_bytes(n);
            }
            case 9: {
                uint32_t et = 0; uint64_t cnt = 0;
                if (!f.read(reinterpret_cast<char *>(&et), 4) || !f.read(reinterpret_cast<char *>(&cnt), 8) || cnt > (1ull << 29)) return false;
                uint64_t elem_sz = 0;
                if (et == 0 || et == 1 || et == 7) elem_sz = 1;
                else if (et == 2 || et == 3) elem_sz = 2;
                else if (et == 4 || et == 5 || et == 6) elem_sz = 4;
                else if (et == 10 || et == 11 || et == 12) elem_sz = 8;
                if (elem_sz > 0) {
                    if (cnt > uint64_t(std::numeric_limits<std::streamoff>::max()) / elem_sz) return false;
                    return skip_bytes(cnt * elem_sz);
                }
                for (uint64_t i = 0; i < cnt; ++i) if (!self(self, et, depth + 1)) return false;
                return true;
            }
            default: return false;
        }
    };
    for (uint64_t i = 0; i < nkv; ++i) {
        std::string key; uint32_t vt = 0;
        if (!rstr(key) || !f.read(reinterpret_cast<char *>(&vt), 4)) break;
        if (key == "audiocpp.embedded_files.names" && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!f.read(reinterpret_cast<char *>(&et), 4) || !f.read(reinterpret_cast<char *>(&cnt), 8) || et != 8) break;
            for (uint64_t j = 0; j < cnt; ++j) {
                std::string name;
                if (!rstr(name)) return voices;
                if (name.rfind("voices/", 0) == 0 && name.size() > 11 && name.compare(name.size() - 4, 4, ".bin") == 0)
                    voices.push_back(name.substr(7, name.size() - 11));
            }
            std::sort(voices.begin(), voices.end());
            return voices;
        }
        if (!skip_val(skip_val, vt, 0)) break;
    }
    return voices;
}
static json voice_metadata_for_profile(const json & profile) {
    if (!profile.is_object()) return json::object();
    const std::string kind = string_field(profile, "kind");
    if (kind != "speech") return json::object();
    const std::string fam = to_lower(string_field(profile, "family"));
    const std::string mpath = string_field(profile, "model_path");
    const json defs = (profile.contains("defaults") && profile.at("defaults").is_object())
        ? profile.at("defaults") : json::object();
    std::string mlow = mpath;
    std::transform(mlow.begin(), mlow.end(), mlow.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    if (fam == "kokoro_tts" || mlow.find("kokoro") != std::string::npos) {
        auto vs = read_kokoro_voices_gguf(fs::u8path(mpath));
        return {{"voices", vs}, {"supports_blending", true}, {"default_voice", string_field(defs, "voice_id", "af_heart")}};
    }
    if (fam == "qwen3_tts" || mlow.find("qwen3-tts") != std::string::npos || mlow.find("qwen3_tts") != std::string::npos) {
        if (mlow.find("customvoice") != std::string::npos || mlow.find("custom_voice") != std::string::npos) {
            return {{"voices", json::array({"aiden","dylan","eric","ono_anna","ryan","serena","sohee","uncle_fu","vivian"})},
                    {"supports_blending", false}, {"default_voice", string_field(defs, "speaker", "ryan")}};
        }
    }
    return json::object();
}
json find_family_schema(const std::string & family) {
    for (const auto & s : family_schemas()) {
        if (s.value("family", std::string()) == family) return s;
    }
    return {};
}
// Server-owned model bundle catalog. Discovery is data-driven: every bundle
// family, component field, file matcher, default and placement comes from the
// packaged catalog JSON instead of ad-hoc filename branches in scan_models().
fs::path model_catalog_path(const std::string & workspace, const json & cfg) {
    std::vector<fs::path> candidates;
    const fs::path pkg = package_root_dir();
    if (cfg.is_object() && has_nonempty_string(cfg, "model_catalog")) {
        const std::string raw = cfg.at("model_catalog").get<std::string>();
        candidates.push_back(resolve_config_path(raw, pkg));
    }
    if (const char * env = std::getenv("BEELLAMA_MEDIA_MODEL_CATALOG"); env && *env) {
        candidates.push_back(fs::u8path(env));
    }
    const fs::path cfg_path = default_config_path(workspace);
    if (!cfg_path.empty()) candidates.push_back(cfg_path.parent_path() / "media-model-catalog.json");
    candidates.push_back(pkg / "config" / "media-model-catalog.json");
    if (!workspace.empty()) {
        candidates.push_back(fs::u8path(workspace) / "config" / "media-model-catalog.json");
        candidates.push_back(fs::u8path(workspace) / "media-model-catalog.json");
    }
    candidates.push_back(fs::current_path() / "config" / "media-model-catalog.json");
    for (const auto & candidate : candidates) {
        std::error_code ec;
        if (!candidate.empty() && fs::is_regular_file(candidate, ec) && !ec) return candidate;
    }
    return {};
}
json load_model_catalog(const std::string & workspace, const json & cfg, fs::path * source_out = nullptr) {
    const fs::path path = model_catalog_path(workspace, cfg);
    if (path.empty()) throw std::runtime_error("media model catalog not found (expected config/media-model-catalog.json)");
    json catalog;
    try { catalog = json::parse(read_text(path)); }
    catch (const std::exception & e) { throw std::runtime_error(std::string("invalid media model catalog: ") + e.what()); }
    if (!catalog.is_object() || catalog.value("schema", 0) != 1 || !catalog.contains("bundles") ||
            !catalog.at("bundles").is_array() || catalog.at("bundles").empty())
        throw std::runtime_error("invalid media model catalog schema");
    for (const auto & bundle : catalog.at("bundles")) {
        if (!bundle.is_object() || !has_nonempty_string(bundle, "family") || !has_nonempty_string(bundle, "kind") ||
                !bundle.contains("components") || !bundle.at("components").is_array() || bundle.at("components").empty())
            throw std::runtime_error("invalid media model catalog bundle");
    }
    if (source_out) *source_out = path;
    return catalog;
}
json model_catalog_info(const std::string & workspace, const json & cfg) {
    fs::path source;
    auto catalog = load_model_catalog(workspace, cfg, &source);
    json families = json::array();
    for (const auto & bundle : catalog.at("bundles")) families.push_back(bundle.at("family"));
    return {
        {"schema", catalog.value("schema", 1)},
        {"catalog_version", catalog.value("catalog_version", std::string())},
        {"path", source.u8string()},
        {"families", families},
        {"bundle_count", families.size()},
    };
}
bool extension_in(const fs::path & path, const json & comp) {
    const std::string ext = to_lower(path.extension().u8string());
    if (comp.contains("extensions") && comp.at("extensions").is_array()) {
        for (const auto & item : comp.at("extensions"))
            if (item.is_string() && to_lower(item.get<std::string>()) == ext) return true;
        return false;
    }
    return has_allowed_model_extension(path);
}
bool tokens_present(const std::string & lower_name, const json & comp, const char * key) {
    if (!comp.contains(key) || !comp.at(key).is_array()) return true;
    for (const auto & item : comp.at(key)) {
        if (!item.is_string()) continue;
        if (lower_name.find(to_lower(item.get<std::string>())) == std::string::npos) return false;
    }
    return true;
}
bool any_token_present(const std::string & lower_name, const json & comp, const char * key) {
    if (!comp.contains(key) || !comp.at(key).is_array() || comp.at(key).empty()) return true;
    for (const auto & item : comp.at(key)) {
        if (item.is_string() && lower_name.find(to_lower(item.get<std::string>())) != std::string::npos) return true;
    }
    return false;
}
bool excluded_token_present(const std::string & lower_name, const json & comp) {
    if (!comp.contains("exclude_tokens") || !comp.at("exclude_tokens").is_array()) return false;
    for (const auto & item : comp.at("exclude_tokens")) {
        if (item.is_string() && lower_name.find(to_lower(item.get<std::string>())) != std::string::npos) return true;
    }
    return false;
}
int catalog_match_score(const std::pair<fs::path, std::string> & file, const json & comp) {
    if (!comp.is_object() || !extension_in(file.first, comp)) return -1;
    const std::string lower_name = to_lower(file.first.filename().u8string());
    if (!tokens_present(lower_name, comp, "all_tokens") ||
            !any_token_present(lower_name, comp, "any_tokens") ||
            excluded_token_present(lower_name, comp)) return -1;
    int score = 0;
    if (comp.contains("prefer_tokens") && comp.at("prefer_tokens").is_array()) {
        for (const auto & item : comp.at("prefer_tokens")) {
            if (item.is_string() && lower_name.find(to_lower(item.get<std::string>())) != std::string::npos) score += 10;
        }
    }
    return score;
}
std::string select_catalog_component(const std::vector<std::pair<fs::path, std::string>> & files, const json & comp) {
    std::string best_path;
    int best_score = -1;
    for (const auto & file : files) {
        const int score = catalog_match_score(file, comp);
        if (score < 0) continue;
        const std::string path = file.first.u8string();
        if (score > best_score || (score == best_score && (best_path.empty() || path < best_path))) {
            best_score = score;
            best_path = path;
        }
    }
    return best_path;
}
// Zero means unlimited/disabled for every media policy cap. Defaults impose no
// queue depth, retention, output-size, or free-disk limits; users can opt into
// positive values in media-profiles.json.
struct media_policy {
    size_t max_queue_jobs = 0;
    size_t max_jobs = 0;
    double max_age_hours = 0.0;
    uint64_t max_total_bytes = 0;
    uint64_t max_output_bytes_per_job = 0;
    uint64_t min_free_disk_bytes = 0;
    uint64_t max_reference_upload_bytes = 0;
};
uint64_t policy_uint(const json & obj, const char * key, uint64_t fallback) {
    if (!obj.is_object() || !obj.contains(key)) return fallback;
    if (obj.at(key).is_number_unsigned()) return obj.at(key).get<uint64_t>();
    if (obj.at(key).is_number_integer()) {
        const auto value = obj.at(key).get<int64_t>();
        return value >= 0 ? static_cast<uint64_t>(value) : fallback;
    }
    return fallback;
}
media_policy read_media_policy(const json & cfg) {
    media_policy p;
    if (cfg.contains("queue") && cfg.at("queue").is_object())
        p.max_queue_jobs = static_cast<size_t>(policy_uint(cfg.at("queue"), "max_jobs", p.max_queue_jobs));
    if (cfg.contains("retention") && cfg.at("retention").is_object()) {
        p.max_jobs = static_cast<size_t>(policy_uint(cfg.at("retention"), "max_jobs", p.max_jobs));
        p.max_total_bytes = policy_uint(cfg.at("retention"), "max_total_bytes", p.max_total_bytes);
        const auto & age = cfg.at("retention");
        if (age.contains("max_age_hours") && age.at("max_age_hours").is_number())
            p.max_age_hours = std::max(0.0, age.at("max_age_hours").get<double>());
    }
    if (cfg.contains("limits") && cfg.at("limits").is_object()) {
        p.max_output_bytes_per_job = policy_uint(cfg.at("limits"), "max_output_bytes_per_job", p.max_output_bytes_per_job);
        p.min_free_disk_bytes = policy_uint(cfg.at("limits"), "min_free_disk_bytes", p.min_free_disk_bytes);
        p.max_reference_upload_bytes = policy_uint(cfg.at("limits"), "max_reference_upload_bytes", p.max_reference_upload_bytes);
    }
    return p;
}
json media_policy_json(const media_policy & p) {
    return {
        {"queue", {{"max_jobs", p.max_queue_jobs}, {"max_concurrent", 1}}},
        {"retention", {{"max_jobs", p.max_jobs}, {"max_age_hours", p.max_age_hours}, {"max_total_bytes", p.max_total_bytes}}},
        {"limits", {{"max_output_bytes_per_job", p.max_output_bytes_per_job}, {"min_free_disk_bytes", p.min_free_disk_bytes}, {"max_reference_upload_bytes", p.max_reference_upload_bytes}}},
    };
}
int64_t wall_clock_seconds() {
    return std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}
int64_t wall_clock_microseconds() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}
// Explicit, schema-field-driven capability resolution - NO name/id/substring heuristics!
std::vector<std::string> derive_capabilities(const json & profile) {
    std::vector<std::string> caps;
    auto add = [&](const std::string & c) {
        if (!c.empty() && std::find(caps.begin(), caps.end(), c) == caps.end()) caps.push_back(c);
    };
    if (profile.contains("capabilities") && profile.at("capabilities").is_array() && !profile.at("capabilities").empty()) {
        for (const auto & item : profile.at("capabilities")) {
            if (!item.is_string()) continue;
            const std::string c = action_capability(item.get<std::string>());
            if (!c.empty()) add(c);
        }
        return caps;
    }
    if (has_nonempty_string(profile, "family")) {
        const auto schema = find_family_schema(to_lower(profile.at("family").get<std::string>()));
        if (!schema.is_null() && schema.contains("capabilities")) {
            for (const auto & item : schema.at("capabilities")) add(item.get<std::string>());
            return caps;
        }
    }
    const std::string kind = profile.value("kind", std::string());
    if (kind == "image" || kind == "audio" || kind == "speech" || kind == "stt") {
        add(kind);
    } else if (kind == "video") {
        const bool has_audio_enc = has_nonempty_string(profile, "audio_encoder_path");
        const bool has_audio_vae = has_nonempty_string(profile, "audio_vae_path");
        const bool has_emb_conn = has_nonempty_string(profile, "embeddings_connectors_path");
        if (has_audio_enc) add("video_audio_conditioned");
        if (has_audio_vae || has_emb_conn) add("video_audio_joint");
        if (!has_audio_enc && !has_audio_vae && !has_emb_conn) add("video");
    }
    return caps;
}
bool profile_has_capability(const json & profile, const std::string & cap) {
    const auto caps = derive_capabilities(profile);
    return std::find(caps.begin(), caps.end(), cap) != caps.end();
}
fs::path defaults_file_path(const std::string & workspace, const json & cfg) {
    if (cfg.contains("defaults_path") && cfg.at("defaults_path").is_string()) {
        const auto p = fs::u8path(cfg.at("defaults_path").get<std::string>());
        if (p.is_absolute()) return p;
    }
    const fs::path root = resolved_output_root_dir(workspace, cfg);
    if (!root.empty() && root.is_absolute()) return root / "media-defaults.json";
    if (!workspace.empty()) return fs::u8path(workspace) / "media-defaults.json";
    return {};
}
json load_saved_defaults(const fs::path & path) {
    json out = json::object();
    if (path.empty() || !fs::is_regular_file(path)) return out;
    try {
        auto j = json::parse(read_text(path));
        if (j.is_object() && j.contains("defaults") && j.at("defaults").is_object()) {
            return j.at("defaults");
        }
        if (j.is_object()) return j;
    } catch (...) {}
    return out;
}
void validate_profile(const json & p);
json resolve_defaults_map(const json & validated_profiles, const json & saved) {
    json resolved = json::object();
    for (const auto & cap : canonical_capabilities()) {
        std::string chosen;
        if (saved.is_object() && saved.contains(cap) && saved.at(cap).is_string()) {
            const auto candidate_id = saved.at(cap).get<std::string>();
            for (const auto & p : validated_profiles) {
                if (!p.is_object()) continue;
                if (string_field(p, "id") == candidate_id && p.value("valid", false) && profile_has_capability(p, cap)) {
                    chosen = candidate_id;
                    break;
                }
            }
        }
        if (chosen.empty()) {
            for (const auto & p : validated_profiles) {
                if (p.is_object() && p.value("valid", false) && profile_has_capability(p, cap)) {
                    chosen = string_field(p, "id");
                    break;
                }
            }
        }
        resolved[cap] = chosen;
    }
    return resolved;
}
struct action_spec {
    const char * id;
    const char * label;
    const char * capability;
    const char * op;
    const char * icon;
    std::vector<const char *> output_mime;
    std::vector<const char *> required_fields;
    std::vector<const char *> optional_fields;
};
const std::vector<action_spec> & action_specs() {
    static const std::vector<action_spec> specs = {
        {"create_image", "Create image", "image", "media.generate_image", "image",
            {"image/png"}, {"prompt"},
            {"reference_image","width","height","steps","guidance","sampler","scheduler","seed","negative_prompt"}},
        {"create_video", "Create video", "video", "media.generate_video", "clapperboard",
            {"video/x-msvideo"}, {"prompt"},
            {"reference_image","video_frames","fps","width","height","steps","guidance","sampler","scheduler","seed","negative_prompt","latent_interp_2x","latent_interp_alpha","latent_interp_mode","interp_flow_scale","interp_rife_weights"}},
        {"create_video_from_audio", "Create video from audio", "video_audio_conditioned", "media.generate_video", "clapperboard-audio",
            {"video/x-msvideo"}, {"prompt","reference_image","ref_audio"},
            {"video_frames","fps","width","height","steps","guidance","seed","negative_prompt"}},
        {"create_video_with_audio", "Create video + audio", "video_audio_joint", "media.generate_video", "film-audio",
            {"video/x-msvideo"}, {"prompt"},
            {"reference_image","video_frames","fps","width","height","steps","guidance","seed","negative_prompt","latent_interp_2x","latent_interp_alpha","latent_interp_mode","interp_flow_scale","interp_rife_weights"}},
        {"create_audio", "Create audio / music", "audio", "media.generate_audio", "music",
            {"audio/wav"}, {"prompt"},
            {"duration_seconds","steps","guidance","seed","negative_prompt"}},
        {"generate_speech", "Generate speech", "speech", "media.generate_speech", "audio-lines",
            {"audio/wav"}, {"prompt"},
            {"speaker","language","instruct","seed"}},
    };
    return specs;
}
json build_actions_array(const json & validated_profiles, const json & resolved_defaults) {
    const auto & specs = action_specs();
    json arr = json::array();
    for (const auto & s : specs) {
        const std::string def = resolved_defaults.value(s.capability, std::string());
        bool avail = !def.empty();
        if (!avail) {
            for (const auto & p : validated_profiles) {
                if (p.value("valid", false) && profile_has_capability(p, s.capability)) { avail = true; break; }
            }
        }
        arr.push_back({
            {"id", s.id},
            {"label", s.label},
            {"capability", s.capability},
            {"op", s.op},
            {"icon", s.icon},
            {"output_mime", s.output_mime},
            {"required_fields", s.required_fields},
            {"optional_fields", s.optional_fields},
            {"default_profile", def},
            {"available", avail},
        });
    }
    return arr;
}
json build_validated_profiles(const json & cfg) {
    json profiles = cfg.at("profiles");
    for (auto & profile : profiles) {
        if (!profile.is_object()) {
            profile = {{"valid", false}, {"error", "profile must be an object"}, {"capabilities", json::array()}};
            continue;
        }
        try {
            profile["capabilities"] = derive_capabilities(profile);
            validate_profile(profile);
            profile["valid"] = true;
            profile["validation"] = "configuration_only";
            const auto vm = voice_metadata_for_profile(profile);
            if (vm.is_object() && !vm.empty()) {
                profile["voices"] = vm.at("voices");
                profile["supports_blending"] = vm.at("supports_blending");
                profile["default_voice"] = vm.at("default_voice");
            }
        }
        catch (const std::exception & e) { profile["valid"] = false; profile["error"] = e.what(); }
    }
    return profiles;
}
void validate_profile(const json & p) {
    if (!p.is_object() || p.value("id",std::string()).empty())
        throw std::runtime_error("profile must specify id");
    const std::string kind = p.value("kind",std::string());
    if (kind != "image" && kind != "video" && kind != "audio" && kind != "speech" && kind != "stt")
        throw std::runtime_error("profile kind must be image, video, audio, speech, or stt");
    const std::string backend = p.value("backend", std::string());
    if (backend == "cpu") {
        if (kind != "audio" && kind != "speech" && kind != "stt")
            throw std::runtime_error("CPU backend is only supported for audio, speech, and stt profiles");
        if (p.contains("threads")) {
            const auto & tv = p.at("threads");
            if (tv.is_number_unsigned()) {
                const uint64_t u = tv.get<uint64_t>();
                if (u < 1) throw std::runtime_error("threads must be a positive integer");
            } else if (tv.is_number_integer()) {
                const int64_t t = tv.get<int64_t>();
                if (t < 1) throw std::runtime_error("threads must be a positive integer");
            } else {
                throw std::runtime_error("threads must be a positive integer");
            }
        }
    } else if (backend != "hip" || p.value("architecture",std::string()) != "gfx1030" || p.value("device",-1) != 0) {
        throw std::runtime_error("profile must specify HIP gfx1030 device 0 (or CPU for audio/speech/stt)");
    }
    const std::string wfmt = p.value("weight_format",std::string("q8"));
    if (wfmt != "q8" && wfmt != "auto" && wfmt != "safetensors" && wfmt != "mixed")
        throw std::runtime_error("unsupported weight_format");
    if (p.contains("family")) {
        if (!p.at("family").is_string() || p.at("family").get<std::string>().empty())
            throw std::runtime_error("profile family must be a non-empty string");
        const std::string fam = to_lower(p.at("family").get<std::string>());
        const auto schema = find_family_schema(fam);
        if (schema.is_null())
            throw std::runtime_error("unsupported profile family: " + fam);
        if (schema.value("kind", std::string()) != kind)
            throw std::runtime_error("profile family does not match kind: " + fam);
        if (schema.contains("task") && p.contains("task") &&
                (!p.at("task").is_string() || p.at("task").get<std::string>() != schema.at("task").get<std::string>()))
            throw std::runtime_error("profile task does not match family: " + fam);
        for (const auto & req_key : schema.at("required_fields")) {
            const std::string rk = req_key.get<std::string>();
            if (!has_nonempty_string(p, rk.c_str()) ||
                !fs::u8path(p.at(rk).get<std::string>()).is_absolute() ||
                !fs::is_regular_file(fs::u8path(p.at(rk).get<std::string>())))
                throw std::runtime_error("missing profile component for " + fam + ": " + rk);
        }
    }
    if (p.contains("capabilities")) {
        if (!p.at("capabilities").is_array() || p.at("capabilities").empty())
            throw std::runtime_error("capabilities must be a non-empty array");
        for (const auto & item : p.at("capabilities")) {
            if (!item.is_string()) throw std::runtime_error("capability entry must be a string");
            const std::string c = item.get<std::string>();
            const std::string norm = action_capability(c);
            if (norm.empty() || norm != c)
                throw std::runtime_error("unknown capability: " + c);
            if (capability_kind(c) != kind)
                throw std::runtime_error("capability does not match profile kind: " + c);
            if (c == "video_audio_conditioned" && !has_nonempty_string(p, "audio_encoder_path"))
                throw std::runtime_error("video_audio_conditioned requires audio_encoder_path");
            if (c == "video_audio_joint" && (!has_nonempty_string(p, "audio_vae_path") || !has_nonempty_string(p, "embeddings_connectors_path")))
                throw std::runtime_error("video_audio_joint requires audio_vae_path and embeddings_connectors_path");
        }
    }
    if (kind == "audio" || kind == "speech" || kind == "stt") {
        // Standalone audio/speech/stt profiles (Stable Audio 3 / Qwen3-TTS / Kokoro / Whisper / Canary / Kroko)
        // run in rdna2-audio-worker.exe built from the pinned deps/audio.cpp C ABI.
        if (p.contains("task")) {
            const std::string expected_task = kind == "audio" ? "gen" : (kind == "speech" ? "tts" : "asr");
            if (!p.at("task").is_string() || p.at("task").get<std::string>() != expected_task)
                throw std::runtime_error("profile task must be " + expected_task + " for kind " + kind);
        }
        if (!p.contains("model_path") || !p.at("model_path").is_string() ||
                !fs::u8path(p.at("model_path").get<std::string>()).is_absolute() ||
                !fs::is_regular_file(fs::u8path(p.at("model_path").get<std::string>())))
            throw std::runtime_error("missing audio profile component: model_path");
    } else {
        for (const char * k : {"diffusion_path","encoder_path","vae_path"})
            if (!p.contains(k) || !p.at(k).is_string() || !fs::u8path(p.at(k).get<std::string>()).is_absolute() ||
                    !fs::is_regular_file(fs::u8path(p.at(k).get<std::string>())))
                throw std::runtime_error(std::string("missing profile component: ") + k);
        for (const char * k : {"audio_encoder_path","audio_vae_path","embeddings_connectors_path"}) {
            if (!p.contains(k)) continue;
            if (!p.at(k).is_string() || p.at(k).get<std::string>().empty()) continue;
            if (!fs::u8path(p.at(k).get<std::string>()).is_absolute() ||
                    !fs::is_regular_file(fs::u8path(p.at(k).get<std::string>())))
                throw std::runtime_error(std::string("missing optional profile component: ") + k);
        }
    }
    if (p.contains("placement")) {
        const auto & pl = p.at("placement");
        if (!pl.is_object()) throw std::runtime_error("placement must be an object");
        static const std::set<std::string> pl_keys = {
            "params_backend","max_vram_bytes","max_ram_bytes","segmented_compute",
            "disable_prefetch","enable_mmap","auto_fit"
        };
        for (auto it = pl.begin(); it != pl.end(); ++it)
            if (!pl_keys.count(it.key())) throw std::runtime_error("unsupported placement option: " + it.key());
        if (pl.contains("params_backend") && !pl.at("params_backend").is_string())
            throw std::runtime_error("placement.params_backend must be a string");
        if (pl.contains("segmented_compute")) {
            if (!pl.at("segmented_compute").is_string())
                throw std::runtime_error("placement.segmented_compute must be auto, on, or off");
            const auto sc = pl.at("segmented_compute").get<std::string>();
            if (sc != "auto" && sc != "on" && sc != "off")
                throw std::runtime_error("placement.segmented_compute must be auto, on, or off");
        }
        for (const char * bk : {"disable_prefetch","enable_mmap","auto_fit"})
            if (pl.contains(bk) && !pl.at(bk).is_boolean())
                throw std::runtime_error(std::string("placement.") + bk + " must be a boolean");
        for (const char * uk : {"max_vram_bytes","max_ram_bytes"})
            if (pl.contains(uk) && (!pl.at(uk).is_number_unsigned() && !(pl.at(uk).is_number_integer() && pl.at(uk).get<int64_t>() >= 0)))
                throw std::runtime_error(std::string("placement.") + uk + " must be a nonnegative integer");
    }
    if (p.contains("cache")) {
        const auto & cache = p.at("cache");
        if (!cache.is_object()) throw std::runtime_error("cache must be an object");
        const auto mode = string_field(cache, "mode", "disabled");
        if (cache.contains("mode") && !cache.at("mode").is_string())
            throw std::runtime_error("cache.mode must be a string");
        if (cache.contains("conditioning_cache_size") && !cache.at("conditioning_cache_size").is_number_integer())
            throw std::runtime_error("cache.conditioning_cache_size must be an integer");
        const auto capacity = cache.contains("conditioning_cache_size") ? cache.at("conditioning_cache_size").get<int64_t>() : int64_t(0);
        if (mode == "persistent") {
            const auto dir = cache.contains("cache_dir") && cache.at("cache_dir").is_string()
                ? cache.at("cache_dir").get<std::string>()
                : (cache.contains("path") && cache.at("path").is_string()
                    ? cache.at("path").get<std::string>()
                    : string_field(p, "cache_dir"));
            if (dir.empty() || !fs::u8path(dir).is_absolute())
                throw std::runtime_error("persistent cache requires an absolute cache_dir");
        }
        if ((mode != "disabled" && mode != "memory" && mode != "persistent") || (mode == "disabled" && capacity != 0) ||
                (mode == "memory" && capacity <= 0) || (mode == "persistent" && capacity < 0))
            throw std::runtime_error("invalid conditioning cache mode or capacity");
    }
}// Query the model-free worker health endpoint before taking the GPU lease.
int64_t monotonic_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
}
int64_t timeout_setting(const char * key, int64_t fallback) {
    const char * value = std::getenv(key);
    if (!value || !*value) return fallback;
    try {
        size_t used = 0;
        const auto n = std::stoll(value,&used);
        if (used == std::strlen(value) && (n == 0 || n >= 100)) return n;
    } catch (...) {}
    return fallback;
}
int64_t protocol_timeout() { return timeout_setting("BEELLAMA_MEDIA_PROTOCOL_TIMEOUT_MS",0); }
int64_t generation_timeout() { return timeout_setting("BEELLAMA_MEDIA_GENERATION_TIMEOUT_MS",0); }
int64_t cancel_grace() { return timeout_setting("BEELLAMA_MEDIA_CANCEL_GRACE_MS",10000); }
// RAM ceiling env is passed through only when explicitly configured in
// this process's environment (launcher/profile); otherwise it stays unset
// so the worker's own settings resolution (env, then settings.json limits)
// governs, including saved lower limits. Never inject a default here.
void ensure_ram_ceiling_env() {
}

#ifdef _WIN32
std::wstring wide(const std::string & s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w((size_t) n, L'\0');
    if (MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), w.data(), n) != n) return {};
    return w;
}
std::string narrow(const std::wstring & w) {
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int) w.size(), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string s((size_t) n, '\0');
    if (WideCharToMultiByte(CP_UTF8, 0, w.data(), (int) w.size(), s.data(), n, nullptr, nullptr) != n) return {};
    return s;
}
int64_t ft_ticks(const FILETIME & ft) {
    return (int64_t) ((uint64_t(ft.dwHighDateTime) << 32) | uint64_t(ft.dwLowDateTime));
}
int64_t process_start_ticks(HANDLE h) {
    FILETIME created{}, exited{}, kernel{}, user{};
    if (!GetProcessTimes(h, &created, &exited, &kernel, &user)) return 0;
    return ft_ticks(created);
}
int64_t current_process_start() { return process_start_ticks(GetCurrentProcess()); }
std::string current_executable() {
    wchar_t buf[32768];
    DWORD n = (DWORD) (sizeof(buf) / sizeof(buf[0]));
    if (!QueryFullProcessImageNameW(GetCurrentProcess(), 0, buf, &n) || !n) return {};
    return narrow(std::wstring(buf, n));
}
// Checks whether the recorded durable-job owner is still the same live
// process. Never terminates or signals any process by PID alone.
bool process_owner_alive(uint32_t pid, int64_t started, const std::string & exe) {
    if (!pid || !started) return false;
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, FALSE, (DWORD) pid);
    if (!h) return false;
    const bool same_start = process_start_ticks(h) == started;
    bool same_exe = false;
    wchar_t buf[32768];
    DWORD n = (DWORD) (sizeof(buf) / sizeof(buf[0]));
    if (QueryFullProcessImageNameW(h, 0, buf, &n) && n) {
        const std::string path = narrow(std::wstring(buf, n));
        same_exe = !exe.empty() && _stricmp(path.c_str(), exe.c_str()) == 0;
    }
    const bool running = WaitForSingleObject(h, 0) == WAIT_TIMEOUT;
    CloseHandle(h);
    return same_start && same_exe && running;
}

std::string hex_bytes(const unsigned char * p, size_t n) {
    static const char hex[] = "0123456789abcdef";
    std::string s;
    s.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) { s += hex[p[i] >> 4]; s += hex[p[i] & 15]; }
    return s;
}
struct bcrypt_api {
    HMODULE module = LoadLibraryW(L"bcrypt.dll");
    NTSTATUS (WINAPI * open)(BCRYPT_ALG_HANDLE *, LPCWSTR, LPCWSTR, ULONG) = nullptr;
    NTSTATUS (WINAPI * close)(BCRYPT_ALG_HANDLE, ULONG) = nullptr;
    NTSTATUS (WINAPI * get_property)(BCRYPT_HANDLE, LPCWSTR, PUCHAR, ULONG, ULONG *, ULONG) = nullptr;
    NTSTATUS (WINAPI * create)(BCRYPT_ALG_HANDLE, BCRYPT_HASH_HANDLE *, PUCHAR, ULONG, PUCHAR, ULONG, ULONG) = nullptr;
    NTSTATUS (WINAPI * update)(BCRYPT_HASH_HANDLE, PUCHAR, ULONG, ULONG) = nullptr;
    NTSTATUS (WINAPI * finish)(BCRYPT_HASH_HANDLE, PUCHAR, ULONG, ULONG) = nullptr;
    NTSTATUS (WINAPI * destroy)(BCRYPT_HASH_HANDLE) = nullptr;
    bcrypt_api() {
        if (!module) return;
        open = reinterpret_cast<decltype(open)>(GetProcAddress(module, "BCryptOpenAlgorithmProvider"));
        close = reinterpret_cast<decltype(close)>(GetProcAddress(module, "BCryptCloseAlgorithmProvider"));
        get_property = reinterpret_cast<decltype(get_property)>(GetProcAddress(module, "BCryptGetProperty"));
        create = reinterpret_cast<decltype(create)>(GetProcAddress(module, "BCryptCreateHash"));
        update = reinterpret_cast<decltype(update)>(GetProcAddress(module, "BCryptHashData"));
        finish = reinterpret_cast<decltype(finish)>(GetProcAddress(module, "BCryptFinishHash"));
        destroy = reinterpret_cast<decltype(destroy)>(GetProcAddress(module, "BCryptDestroyHash"));
    }
};
std::mutex digest_cache_mu;
std::map<std::string,std::string> digest_cache;
// Hashes a file once per stable file identity and keeps a deny-write handle
// open for the whole media job. The runtime hands the verified digest to the
// worker, so the worker can skip re-reading model files while they remain
// unmodifiable until the job completes.
std::string hash_file_held(const fs::path & path, const cancelled_fn & cancelled, std::vector<HANDLE> & held) {
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
            FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path.u8string());
    bool keep = false;
    struct guard_t {
        HANDLE h; bool & keep;
        ~guard_t() { if (!keep && h != INVALID_HANDLE_VALUE) CloseHandle(h); }
    } guard{h, keep};
    FILE_ID_INFO id{};
    FILE_BASIC_INFO basic{};
    FILE_STANDARD_INFO standard{};
    if (!GetFileInformationByHandleEx(h, FileIdInfo, &id, sizeof(id)) ||
        !GetFileInformationByHandleEx(h, FileBasicInfo, &basic, sizeof(basic)) ||
        !GetFileInformationByHandleEx(h, FileStandardInfo, &standard, sizeof(standard)))
        throw std::runtime_error("cannot identify " + path.u8string());
    const std::string key = hex_bytes(reinterpret_cast<const unsigned char *>(&id.VolumeSerialNumber), sizeof(id.VolumeSerialNumber)) +
        ":" + hex_bytes(id.FileId.Identifier, sizeof(id.FileId.Identifier)) +
        ":" + std::to_string(standard.EndOfFile.QuadPart) +
        ":" + std::to_string((int64_t) basic.ChangeTime.QuadPart);
    std::string result;
    {
        std::lock_guard<std::mutex> lock(digest_cache_mu);
        auto it = digest_cache.find(key);
        if (it != digest_cache.end()) result = it->second;
    }
    if (result.empty()) {
        static const bcrypt_api cng;
        if (!cng.open || !cng.close || !cng.get_property || !cng.create || !cng.update || !cng.finish || !cng.destroy)
            throw std::runtime_error("SHA-256 provider unavailable");
        BCRYPT_ALG_HANDLE alg = nullptr;
        BCRYPT_HASH_HANDLE hash = nullptr;
        struct hash_guard_t {
            const bcrypt_api & api; BCRYPT_ALG_HANDLE & alg; BCRYPT_HASH_HANDLE & hash;
            ~hash_guard_t() { if (hash) api.destroy(hash); if (alg) api.close(alg, 0); }
        } hash_guard{cng, alg, hash};
        if (cng.open(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) < 0) throw std::runtime_error("SHA-256 provider unavailable");
        ULONG object_bytes = 0, digest_bytes = 0, copied = 0;
        if (cng.get_property(alg, BCRYPT_OBJECT_LENGTH, reinterpret_cast<PUCHAR>(&object_bytes), sizeof(object_bytes), &copied, 0) < 0 ||
            cng.get_property(alg, BCRYPT_HASH_LENGTH, reinterpret_cast<PUCHAR>(&digest_bytes), sizeof(digest_bytes), &copied, 0) < 0 ||
            digest_bytes != 32) throw std::runtime_error("SHA-256 properties unavailable");
        std::vector<unsigned char> object(object_bytes);
        if (cng.create(alg, &hash, object.data(), (ULONG) object.size(), nullptr, 0, 0) < 0)
            throw std::runtime_error("SHA-256 hash init failed");
        std::vector<unsigned char> buffer(1u << 20);
        for (;;) {
            if (cancelled && cancelled()) throw std::runtime_error("cancelled");
            DWORD got = 0;
            if (!ReadFile(h, buffer.data(), (DWORD) buffer.size(), &got, nullptr))
                throw std::runtime_error("model file read failed");
            if (!got) break;
            if (cng.update(hash, buffer.data(), got, 0) < 0) throw std::runtime_error("SHA-256 update failed");
        }
        unsigned char out[32]{};
        if (cng.finish(hash, out, 32, 0) < 0) throw std::runtime_error("SHA-256 final failed");
        result = hex_bytes(out, 32);
        { std::lock_guard<std::mutex> lock(digest_cache_mu); digest_cache[key] = result; }
    }
    keep = true;
    held.push_back(h);
    return result;
}

// Worker process created suspended, assigned to a kill-on-close Job Object,
// then resumed. A hard runtime kill closes the job handle and kills the worker.
struct owned_process {
    HANDLE job = nullptr, process = nullptr, thread = nullptr;
    FILE * in_stream = nullptr, * out_stream = nullptr, * err_stream = nullptr;
    static FILE * wrap(HANDLE & h, const char * mode) {
        int fd = _open_osfhandle((intptr_t) h, _O_BINARY);
        if (fd < 0) return nullptr;
        FILE * f = _fdopen(fd, mode);
        if (!f) { _close(fd); return nullptr; }
        h = nullptr;
        return f;
    }
    static void close_handle(HANDLE & h) { if (h) { CloseHandle(h); h = nullptr; } }
    bool create(const std::string & executable) {
        SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
        HANDLE in_r = nullptr, in_w = nullptr, out_r = nullptr, out_w = nullptr, err_r = nullptr, err_w = nullptr;
        auto cleanup = [&]() {
            close_handle(in_r); close_handle(in_w); close_handle(out_r); close_handle(out_w);
            close_handle(err_r); close_handle(err_w);
        };
        if (!CreatePipe(&in_r, &in_w, &sa, 0) || !SetHandleInformation(in_w, HANDLE_FLAG_INHERIT, 0) ||
            !CreatePipe(&out_r, &out_w, &sa, 0) || !SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0) ||
            !CreatePipe(&err_r, &err_w, &sa, 0) || !SetHandleInformation(err_r, HANDLE_FLAG_INHERIT, 0)) {
            cleanup(); return false;
        }
        const std::wstring wexe = wide(executable);
        if (wexe.empty()) { cleanup(); return false; }
        std::wstring cmdline = L"\"" + wexe + L"\"";
        SIZE_T attr_size = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &attr_size);
        std::vector<unsigned char> attr_storage(attr_size ? attr_size : 1);
        auto attr = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attr_storage.data());
        if (!attr_size || !InitializeProcThreadAttributeList(attr, 1, 0, &attr_size)) { cleanup(); return false; }
        HANDLE inherited[3] = {in_r, out_w, err_w};
        const bool attr_ok = UpdateProcThreadAttribute(attr, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                inherited, sizeof(inherited), nullptr, nullptr) != 0;
        STARTUPINFOEXW si{};
        si.StartupInfo.cb = sizeof(si);
        si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        si.StartupInfo.hStdInput = in_r;
        si.StartupInfo.hStdOutput = out_w;
        si.StartupInfo.hStdError = err_w;
        si.lpAttributeList = attr;
        PROCESS_INFORMATION pi{};
        const bool ok = attr_ok && CreateProcessW(wexe.c_str(), cmdline.data(), nullptr, nullptr, TRUE,
                CREATE_SUSPENDED | CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT,
                nullptr, nullptr, reinterpret_cast<LPSTARTUPINFOW>(&si), &pi);
        DeleteProcThreadAttributeList(attr);
        close_handle(in_r); close_handle(out_w); close_handle(err_w);
        if (!ok) { close_handle(in_w); close_handle(out_r); close_handle(err_r); return false; }
        process = pi.hProcess;
        thread = pi.hThread;
        job = CreateJobObjectW(nullptr, nullptr);
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        JOBOBJECT_BASIC_UI_RESTRICTIONS ui{};
        ui.UIRestrictionsClass = JOB_OBJECT_UILIMIT_DESKTOP | JOB_OBJECT_UILIMIT_DISPLAYSETTINGS |
            JOB_OBJECT_UILIMIT_EXITWINDOWS | JOB_OBJECT_UILIMIT_GLOBALATOMS |
            JOB_OBJECT_UILIMIT_HANDLES | JOB_OBJECT_UILIMIT_READCLIPBOARD |
            JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS | JOB_OBJECT_UILIMIT_WRITECLIPBOARD;
        const bool assigned = job &&
            SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof(limits)) &&
            SetInformationJobObject(job, JobObjectBasicUIRestrictions, &ui, sizeof(ui)) &&
            AssignProcessToJobObject(job, process);
        if (!assigned || ResumeThread(thread) == (DWORD) -1) {
            terminate();
            WaitForSingleObject(process, 5000);
            close_handle(thread); close_handle(process); close_handle(job);
            close_handle(in_w); close_handle(out_r); close_handle(err_r);
            return false;
        }
        close_handle(thread);
        in_stream = wrap(in_w, "wb");
        out_stream = wrap(out_r, "rb");
        err_stream = wrap(err_r, "rb");
        if (!in_stream || !out_stream || !err_stream) {
            if (in_stream) { fclose(in_stream); in_stream = nullptr; }
            if (out_stream) { fclose(out_stream); out_stream = nullptr; }
            if (err_stream) { fclose(err_stream); err_stream = nullptr; }
            close_handle(in_w); close_handle(out_r); close_handle(err_r);
            terminate();
            WaitForSingleObject(process, 5000);
            close_handle(process); close_handle(job);
            return false;
        }
        return true;
    }
    ~owned_process() { if (process) join(); }
    FILE * stdin_file() { return in_stream; }
    FILE * stdout_file() { return out_stream; }
    FILE * stderr_file() { return err_stream; }
    void close_stdin() { if (in_stream) { fclose(in_stream); in_stream = nullptr; } }
    void terminate() { if (process) TerminateProcess(process, 1); }
    int join() {
        close_stdin();
        int code = -1;
        if (process) {
            WaitForSingleObject(process, INFINITE);
            DWORD value = 0;
            if (GetExitCodeProcess(process, &value)) code = (int) value;
            if (out_stream) { fclose(out_stream); out_stream = nullptr; }
            if (err_stream) { fclose(err_stream); err_stream = nullptr; }
            close_handle(thread); close_handle(process); close_handle(job);
        }
        return code;
    }
};
#else
int64_t current_process_start() { return 0; }
std::string current_executable() { return {}; }
bool process_owner_alive(uint32_t, int64_t, const std::string &) { return false; }
std::string hash_file_held(const fs::path & path, const cancelled_fn & cancelled, std::vector<int> & held) {
    if (cancelled && cancelled()) throw std::runtime_error("cancelled");
    (void) held;
    return file_hash(path);
}
struct owned_process {
    common_subproc proc;
    bool create(const std::string & exe) {
        return proc.create({exe}, subprocess_option_no_window | subprocess_option_inherit_environment);
    }
    FILE * stdin_file() { return proc.stdin_file(); }
    FILE * stdout_file() { return proc.stdout_file(); }
    FILE * stderr_file() { return proc.stderr_file(); }
    void close_stdin() { proc.close_stdin(); }
    void terminate() { proc.terminate(); }
    int join() { return proc.join(); }
};
#endif

#ifdef _WIN32
using held_handle_t = HANDLE;
#else
using held_handle_t = int;
#endif
struct held_guard {
    std::vector<held_handle_t> & handles;
    ~held_guard() {
        for (auto h : handles) {
#ifdef _WIN32
            if (h != INVALID_HANDLE_VALUE && h != nullptr) CloseHandle(h);
#else
            (void) h;
#endif
        }
    }
};

json probe_worker(const std::string & executable, const json & trusted, const cancelled_fn & cancelled) {
    ensure_ram_ceiling_env();
    owned_process proc;
    if (!proc.create(executable))
        throw std::runtime_error("cannot start media worker health probe");
#ifdef _WIN32
    _setmode(_fileno(proc.stdin_file()), _O_BINARY);
    _setmode(_fileno(proc.stdout_file()), _O_BINARY);
#endif
    std::thread diagnostics([&] { char buf[4096]; while (fread(buf,1,sizeof(buf),proc.stderr_file())) {} });
    std::atomic<bool> done{false};
    std::atomic<int> forced{0};
    const int64_t probe_to = protocol_timeout();
    std::atomic<int64_t> deadline{probe_to > 0 ? monotonic_ms() + probe_to : 0};
    std::thread watchdog([&] {
        while (!done.load()) {
            const int64_t dl = deadline.load();
            if (cancelled() || (dl > 0 && monotonic_ms() >= dl)) {
                forced = cancelled() ? 2 : 1;
                proc.terminate();
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
    });
    auto exchange = [&](const std::string & command) {
        const json params = command == "health" ? json{{"trusted", trusted}} : json::object();
        const auto line = json{{"protocol",1},{"id",command},{"command",command},{"params",params}}.dump() + "\n";
        if (fwrite(line.data(),1,line.size(),proc.stdin_file()) != line.size() || fflush(proc.stdin_file()) != 0)
            throw std::runtime_error("media health input closed");
        std::string frame;
        for (;;) {
            int c = fgetc(proc.stdout_file());
            if (c == EOF) throw std::runtime_error("media health worker exited");
            if (c != '\n') { frame.push_back(char(c)); if (frame.size() > (1u << 20)) throw std::runtime_error("oversized health frame"); continue; }
            auto value = json::parse(frame); frame.clear();
            if (value.value("protocol",0) != 1 || value.value("id",std::string()) != command ||
                    value.value("event",std::string()) != "result" || !value.value("ok",false) ||
                    !value.contains("metrics") || !value.at("metrics").is_object())
                throw std::runtime_error("invalid media health response");
            return value.at("metrics");
        }
    };
    json health;
    try {
        health = exchange("health");
        exchange("shutdown");
        deadline = monotonic_ms() + 5000;
        proc.close_stdin(); diagnostics.join(); proc.join();
        done = true; watchdog.join();
    } catch (...) {
        proc.terminate();
        deadline = monotonic_ms() + 5000;
        diagnostics.join(); proc.join();
        done = true; watchdog.join();
        if (forced == 2) throw std::runtime_error("cancelled");
        if (forced == 1) throw std::runtime_error("media worker health timeout");
        throw;
    }
    const std::string hb = health.value("backend", std::string());
    if (hb != "cpu" && (hb != "hip" || health.value("architecture",std::string()) != "gfx1030"))
        throw std::runtime_error("media worker backend mismatch");
    return health;
}
struct worker_session {
    owned_process proc;
    std::string key;
    std::thread stderr_reader;
    bool started = false;
    bool torn_down = false;
    void teardown() {
        if (torn_down) return;
        torn_down = true;
        if (started) proc.terminate();
        if (stderr_reader.joinable()) stderr_reader.join();
        if (started) proc.join();
    }
    ~worker_session() { teardown(); }
};
std::mutex & gpu_session_mutex() { static std::mutex mu; return mu; }
std::unique_ptr<worker_session> & gpu_session_slot() { static std::unique_ptr<worker_session> s; return s; }
std::mutex & cpu_session_mutex() { static std::mutex mu; return mu; }
std::unique_ptr<worker_session> & cpu_session_slot() { static std::unique_ptr<worker_session> s; return s; }
void release_gpu_worker_session() {
    std::lock_guard<std::mutex> lock(gpu_session_mutex());
    auto & s = gpu_session_slot();
    if (!s) return;
    s->teardown();
    s.reset();
}
json run_worker(const std::string & executable, const json & profile, const json & request,
        const progress_fn & progress, const cancelled_fn & cancelled) {
    // Persistent worker-process session: jobs are serialized by the service
    // chain, so one idle worker process is reused across jobs with the same
    // executable+profile (including trusted identities). The model is still
    // unloaded after every job below, so the GPU lease/park-restore contract
    // and resident_after_unload receipts are unchanged; reuse only avoids a
    // process spawn and HIP context rebuild per job. Any error, profile
    // change, or dead process discards the session and the next job respawns.
    const bool is_cpu_session = profile.value("backend", std::string("hip")) == "cpu";
    std::mutex & session_mu = is_cpu_session ? cpu_session_mutex() : gpu_session_mutex();
    std::unique_ptr<worker_session> & session = is_cpu_session ? cpu_session_slot() : gpu_session_slot();
    std::lock_guard<std::mutex> session_lock(session_mu);
    auto teardown_session = [&]() {
        if (!session) return;
        session->teardown();
        session.reset();
    };
    const std::string session_key = executable + "|" + digest(profile.dump());
    bool fresh_session = false;
#ifdef _WIN32
    const bool session_dead = session && session->key == session_key && session->proc.process &&
        WaitForSingleObject(session->proc.process, 0) != WAIT_TIMEOUT;
#else
    const bool session_dead = false;
#endif
    if (!session || session->key != session_key || session_dead) {
        teardown_session();
        session = std::make_unique<worker_session>();
        session->key = session_key;
        ensure_ram_ceiling_env();
        if (!session->proc.create(executable)) {
            session.reset();
            throw std::runtime_error("cannot start media worker");
        }
        session->started = true;
#ifdef _WIN32
        _setmode(_fileno(session->proc.stdin_file()), _O_BINARY);
        _setmode(_fileno(session->proc.stdout_file()), _O_BINARY);
#endif
        worker_session * raw = session.get();
        session->stderr_reader = std::thread([raw] { char buf[4096]; while (fread(buf,1,sizeof(buf),raw->proc.stderr_file())) {} });
        fresh_session = true;
    }
    owned_process & proc = session->proc;
    std::mutex write_mu;
    auto send = [&](const std::string & id, const std::string & cmd, const json & params) {
        auto line = json{{"protocol",1},{"id",id},{"command",cmd},{"params",params}}.dump() + "\n";
        std::lock_guard<std::mutex> lock(write_mu);
        if (fwrite(line.data(),1,line.size(),proc.stdin_file()) != line.size() || fflush(proc.stdin_file()) != 0)
            throw std::runtime_error("media worker input closed");
    };
    std::atomic<bool> done{false};
    std::atomic<int> forced{0};
    const int64_t init_to = protocol_timeout();
    std::atomic<int64_t> deadline{init_to > 0 ? monotonic_ms() + init_to : 0};
    std::atomic<bool> generating{false};
    std::thread cancel_reader([&] {
        int64_t cancel_at = 0, next_status = monotonic_ms() + 2000;
        while (!done.load()) {
            const auto now = monotonic_ms();
            if (cancelled() && !cancel_at) {
                cancel_at = now;
                try { send("cancel","cancel",{{"target_id","generate"}}); } catch (...) {}
            }
            const int64_t dl = deadline.load();
            const int64_t cg = cancel_grace();
            if ((cancel_at && cg > 0 && now - cancel_at >= cg) || (dl > 0 && now >= dl)) {
                forced = cancel_at ? 2 : 1;
                proc.terminate();
                break;
            }
            if (!cancel_at && generating && now >= next_status) {
                next_status = now + 2000;
                try { send("status","status",json::object()); } catch (...) {}
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
    });
    auto read_result = [&](const std::string & id) -> json {
        generating = id == "generate";
        const int64_t cmd_to = (id == "generate" ? generation_timeout() : protocol_timeout());
        deadline = cmd_to > 0 ? monotonic_ms() + cmd_to : 0;
        std::string line;
        for (;;) {
            int c = fgetc(proc.stdout_file());
            if (c == EOF) {
                if (forced == 2) throw std::runtime_error("cancelled; unresponsive media worker terminated");
                if (forced == 1) throw std::runtime_error("media worker protocol or generation timeout");
                throw std::runtime_error("media worker exited before result");
            }
            if (c != '\n') {
                line.push_back((char)c);
                if (line.size() > (16u << 20)) throw std::runtime_error("oversized worker frame");
                continue;
            }
            auto frame = json::parse(line); line.clear();
            if (frame.value("protocol",0) != 1) throw std::runtime_error("media protocol mismatch");
            if (frame.value("id",std::string()) == "status" && frame.value("event",std::string()) == "result") {
                if (progress && frame.value("ok",false) && frame.contains("metrics") && frame.at("metrics").is_object()) {
                    const auto & metrics = frame.at("metrics");
                    progress({{"stage",metrics.value("stage",std::string("loading"))},{"worker_status",metrics}});
                }
                continue;
            }
            if (frame.value("id",std::string()) != id) continue;
            if (frame.value("event",std::string()) == "progress") { if (progress) progress(frame); continue; }
            if (frame.value("event",std::string()) != "result") throw std::runtime_error("unexpected worker frame");
            return frame;
        }
    };
    json result;
    try {
        auto p = profile;
        p["device"] = 0;
        if (request.contains("threads") && request.at("threads").is_number_integer()) {
            p["threads"] = request.at("threads");
        } else if (!p.contains("threads") && p.contains("defaults") && p.at("defaults").is_object() &&
                   p.at("defaults").contains("threads") && p.at("defaults").at("threads").is_number_integer()) {
            p["threads"] = p.at("defaults").at("threads");
        }
        p.erase("defaults");
        if (p.contains("cache")) {
            p["cache_mode"] = p["cache"].value("mode",std::string("disabled"));
            if (p["cache_mode"] == "persistent")
                p["cache_dir"] = p["cache"].value("cache_dir",p["cache"].value("path",p.value("cache_dir",std::string())));
            p["conditioning_cache_size"] = p["cache"].value("conditioning_cache_size",0);
            p.erase("cache");
        }
        send("health","health", json{{"trusted", profile.value("trusted_identities", json::object())}});
        auto health_res = read_result("health");
        if (!health_res.value("ok", false) || !health_res.contains("metrics") || !health_res.at("metrics").is_object())
            throw std::runtime_error("invalid media worker health response");
        auto health = health_res.at("metrics");
        if (request.contains("__expected_fingerprint") &&
                (!health.contains("fingerprint") || health.at("fingerprint") != request.at("__expected_fingerprint")))
            throw std::runtime_error("worker runtime fingerprint changed before loading");
        json pre_status = json::object();
        try {
            send("pre-status","status",json::object());
            auto pre_res = read_result("pre-status");
            if (pre_res.value("ok", false) && pre_res.contains("metrics") && pre_res.at("metrics").is_object())
                pre_status = pre_res.at("metrics");
        } catch (...) {}
        send("load","load_model",{{"profile",p}});
        auto loaded = read_result("load");
        if (!loaded.value("ok",false)) throw std::runtime_error(loaded["error"].dump());
        if (cancelled()) throw std::runtime_error("cancelled");
        auto args = request;
        auto cmd = args.at("command").get<std::string>();
        args.erase("command"); args.erase("__expected_fingerprint"); args.erase("threads");
        send("generate",cmd,args);
        result = read_result("generate");
        // Capture final worker cache/residency counters even for short jobs
        // that finish before the periodic status poll fires.
        try {
            send("final-status","status",json::object());
            auto final_status = read_result("final-status");
            if (final_status.value("ok",false) && final_status.contains("metrics") && final_status.at("metrics").is_object() &&
                    result.is_object() && result.contains("metrics") && result.at("metrics").is_object()) {
                result["metrics"]["cache"] = final_status.at("metrics").value("cache",json::object());
                result["metrics"]["worker_status"] = final_status.at("metrics");
                if (pre_status.contains("hip_memory")) result["metrics"]["hip_memory_before_load"] = pre_status.at("hip_memory");
            }
        } catch (...) {}
        send("unload","unload_model",json::object());
        auto unloaded = read_result("unload");
        if (!unloaded.value("ok",false)) throw std::runtime_error("worker failed to release model");
        try {
            send("post-status","status",json::object());
            auto post_res = read_result("post-status");
            if (post_res.value("ok", false) && post_res.contains("metrics") && post_res.at("metrics").is_object() &&
                    result.is_object() && result.contains("metrics") && result.at("metrics").is_object()) {
                auto post_status = post_res.at("metrics");
                result["metrics"]["hip_memory_after_unload"] = post_status.value("hip_memory",json::object());
                result["metrics"]["resident_after_unload"] = post_status.value("resident",json(true));
            }
        } catch (...) {}
        // Model is unloaded above (GPU released for park/restore); keep the
        // idle process for the next job with the same session key instead of
        // shutting it down. Teardown happens on key change or any error.
        if (result.is_object() && result.contains("metrics")) {
            result["metrics"]["worker_session_reused"] = !fresh_session;
            result["metrics"]["worker_process_persistent"] = true;
        }
    } catch (...) {
        done = true; cancel_reader.join();
        teardown_session();
        throw;
    }
    done = true; cancel_reader.join();
    return result;
}
} // namespace

json tool_schemas() {
    struct tool_def {
        const char * name;
        const char * description;
        std::vector<const char *> actions;
    };
    static const std::vector<tool_def> tools = {
        {"generate_image", "Generate visual media with a configured profile (or server default when profile_id is omitted) and return verified artifact receipts after restoring the model.", {"create_image"}},
        {"generate_video", "Generate video with a configured video profile (plain, S2V audio-conditioned, or LTX joint video+audio) using a server default when profile_id is omitted and return verified artifact receipts after restoring the model.", {"create_video", "create_video_from_audio", "create_video_with_audio"}},
        {"generate_audio", "Generate standalone audio or TTS speech with a configured audio.cpp profile (or server default when profile_id is omitted) and return verified WAV artifact receipts after restoring the model.", {"create_audio"}},
        {"generate_speech", "Generate speech with a configured TTS audio.cpp profile (or server default when profile_id is omitted) and return verified WAV artifact receipts after restoring the model.", {"generate_speech"}},
    };
    auto field_type = [](const std::string & key) -> const char * {
        if (key == "width" || key == "height" || key == "steps" || key == "video_frames" || key == "seed")
            return "integer";
        if (key == "guidance" || key == "fps" || key == "duration_seconds")
            return "number";
        if (key == "replay" || key == "checkpoint" || key == "resume" || key == "latent_interp_2x")
            return "boolean";
        if (key == "latent_interp_alpha" || key == "interp_flow_scale")
            return "number";
        return "string";
    };
    json out = json::array();
    for (const auto & tool : tools) {
        json properties = json::object();
        properties["profile_id"] = {{"type", "string"}};
        properties["prompt"] = {{"type", "string"}};
        json actions = json::array();
        json capabilities = json::array();
        std::set<std::string> fields;
        for (const auto & spec : action_specs()) {
            bool include = false;
            for (const char * wanted : tool.actions)
                if (std::string(wanted) == spec.id) { include = true; break; }
            if (!include) continue;
            actions.push_back(spec.id);
            capabilities.push_back(spec.capability);
            for (const char * f : spec.required_fields) fields.insert(f);
            for (const char * f : spec.optional_fields) fields.insert(f);
        }
        properties["action"] = {{"type", "string"}, {"enum", actions}};
        properties["capability"] = {{"type", "string"}, {"enum", capabilities}};
        properties["replay"] = {{"type", "boolean"}};
        properties["text"] = {{"type", "string"}};
        for (const auto & field : fields) {
            if (field == "prompt" || field == "seed") continue;
            properties[field] = {{"type", field_type(field)}};
        }
        if (fields.count("seed")) properties["seed"] = {{"type", "integer"}};
        out.push_back({
            {"type", "function"},
            {"function", {
                {"name", tool.name},
                {"description", tool.description},
                {"parameters", {
                    {"type", "object"},
                    {"properties", properties},
                    {"required", json::array({"prompt"})},
                }},
            }},
        });
    }
    return out;
}

bool terminal_state(const std::string & state) {
    return state == "completed" || state == "failed" || state == "cancelled" || state == "interrupted";
}
fs::path job_record_path(const fs::path & root, const std::string & id) {
    return root / "jobs" / id / "job.json";
}

struct tracked_thread {
    std::thread thread;
    std::shared_ptr<std::atomic<bool>> done;
};
struct service::impl {
    worker_fn worker;
    bool injected;
    lifecycle hooks;
    std::mutex mu;
    std::vector<tracked_thread> chain_threads;
    std::vector<tracked_thread> cpu_threads;
    std::map<std::string,json> jobs;
    std::map<std::string,std::shared_ptr<std::atomic<bool>>> cancel_tokens;
    std::set<std::string> approved_discovered_files;
    std::string active;
    std::deque<std::string> queue;
    std::map<std::string,std::shared_ptr<std::function<void()>>> launches;
    std::string last_workspace;
    std::map<std::string,int64_t> reconcile_at_ms;
    fs::path last_root;
    size_t active_cpu_ops = 0;
    bool chain_running = false;
    bool recovery_required = false;
    std::atomic<bool> stopping{false};
    uint64_t next_finish_seq = 1;
    explicit impl(worker_fn fn) : worker(fn ? fn : worker_fn(run_worker)), injected(bool(fn)) {}
    std::vector<std::thread> take_finished_threads() {
        std::vector<std::thread> finished;
        auto reap = [&](std::vector<tracked_thread> & list) {
            auto it = list.begin();
            while (it != list.end()) {
                if (!it->done || it->done->load()) {
                    if (it->thread.joinable()) finished.push_back(std::move(it->thread));
                    it = list.erase(it);
                } else {
                    ++it;
                }
            }
        };
        reap(chain_threads);
        reap(cpu_threads);
        return finished;
    }
    ~impl() {
        stopping = true;
        {
            std::lock_guard<std::mutex> lock(mu);
            for (auto & kv : cancel_tokens) if (kv.second) kv.second->store(true);
        }
        for (auto & t : chain_threads) if (t.thread.joinable()) t.thread.join();
        for (auto & t : cpu_threads) if (t.thread.joinable()) t.thread.join();
    }
};
service::service(worker_fn worker) : p(new impl(std::move(worker))) {}
service::~service() { stop(); }
void service::stop() {
    std::vector<tracked_thread> workers;
    {
        std::lock_guard<std::mutex> lock(p->mu);
        p->stopping = true;
        for (auto & kv : p->cancel_tokens) if (kv.second) kv.second->store(true);
        workers.swap(p->chain_threads);
        for (auto & ct : p->cpu_threads) workers.push_back(std::move(ct));
        p->cpu_threads.clear();
    }
    for (auto & worker : workers) if (worker.thread.joinable()) worker.thread.join();
}
void service::set_lifecycle(lifecycle hooks) {
    std::lock_guard<std::mutex> lock(p->mu); p->hooks = std::move(hooks);
}
void service::run_queued(std::string first_id) {
    std::string id = std::move(first_id);
    while (!id.empty()) {
        std::shared_ptr<std::function<void()>> work;
        std::string workspace;
        {
            std::lock_guard<std::mutex> lock(p->mu);
            p->active = id;
            workspace = p->last_workspace;
            auto lit = p->launches.find(id);
            if (lit != p->launches.end()) {
                work = lit->second;
                p->launches.erase(lit);
            }
        }
        if (work) {
            try { (*work)(); } catch (...) {}
        }
        std::string next;
        std::vector<json> cancelled_jobs;
        {
            std::lock_guard<std::mutex> lock(p->mu);
            p->cancel_tokens.erase(id);
            p->active.clear();
            while (!p->queue.empty()) {
                const std::string candidate = p->queue.front();
                p->queue.pop_front();
                auto jt = p->jobs.find(candidate);
                if (jt == p->jobs.end() || jt->second.value("terminal", false) ||
                        jt->second.value("state", std::string()) != "queued") continue;
                if (p->stopping) {
                    auto & job = jt->second;
                    job["state"] = "cancelled";
                    job["stage"] = "cancelled";
                    job["terminal"] = true;
                    job["finished_at"] = monotonic_ms();
                    job["finished_unix"] = wall_clock_seconds();
                    job["finished_unix_us"] = wall_clock_microseconds();
                    job["finished_seq"] = p->next_finish_seq++;
                    job["error"] = "runtime stopped while job was queued";
                    try {
                        if (!p->last_root.empty()) publish(job_record_path(p->last_root, candidate), job.dump());
                    } catch (...) {}
                    cancelled_jobs.push_back(job);
                    p->launches.erase(candidate);
                    p->cancel_tokens.erase(candidate);
                    continue;
                }
                next = candidate;
                break;
            }
            if (next.empty()) p->chain_running = false;
        }
        if (!workspace.empty()) prune_jobs(workspace);
        if (!cancelled_jobs.empty()) {
            lifecycle hooks;
            { std::lock_guard<std::mutex> lock(p->mu); hooks = p->hooks; }
            if (hooks.on_terminal) {
                for (const auto & job : cancelled_jobs) {
                    try { hooks.on_terminal(job); } catch (...) {}
                }
            }
        }
        id = std::move(next);
    }
}
void service::prune_jobs(const std::string & workspace) {
    try {
        auto cfg = config(workspace);
        const auto policy = read_media_policy(cfg);
        if (policy.max_jobs == 0 && policy.max_age_hours <= 0.0 && policy.max_total_bytes == 0) return;
        const fs::path root = resolved_output_root_dir(workspace, cfg);
        if (!root.is_absolute()) return;
        struct terminal_entry { int64_t finished_us = 0; uint64_t finished_seq = 0; std::string id; uint64_t bytes = 0; };
        std::vector<terminal_entry> terminal;
        {
            std::lock_guard<std::mutex> lock(p->mu);
            for (const auto & kv : p->jobs) {
                const auto & rec = kv.second;
                if (!rec.value("terminal", false) || kv.first == p->active) continue;
                if (std::find(p->queue.begin(), p->queue.end(), kv.first) != p->queue.end()) continue;
                terminal_entry entry;
                entry.finished_us = rec.value("finished_unix_us", int64_t(0));
                if (entry.finished_us <= 0) entry.finished_us = rec.value("finished_unix", int64_t(0)) * 1000000LL;
                entry.finished_seq = rec.value("finished_seq", uint64_t(0));
                entry.id = kv.first;
                if (rec.contains("artifacts") && rec.at("artifacts").is_array()) {
                    for (const auto & artifact : rec.at("artifacts")) {
                        if (!artifact.is_object() || !artifact.contains("path") || !artifact.at("path").is_string()) continue;
                        std::error_code ec;
                        const auto size = fs::file_size(fs::u8path(artifact.at("path").get<std::string>()), ec);
                        if (!ec) entry.bytes += size;
                    }
                }
                terminal.push_back(std::move(entry));
            }
            std::sort(terminal.begin(), terminal.end(), [](const terminal_entry & a, const terminal_entry & b) {
                if (a.finished_us != b.finished_us) return a.finished_us < b.finished_us;
                if (a.finished_seq != b.finished_seq) return a.finished_seq < b.finished_seq;
                return a.id < b.id;
            });
            std::set<std::string> drop;
            const int64_t now_us = wall_clock_microseconds();
            if (policy.max_age_hours > 0.0) {
                const double cutoff = static_cast<double>(now_us) - policy.max_age_hours * 3600.0 * 1e6;
                for (const auto & entry : terminal)
                    if (entry.finished_us > 0 && static_cast<double>(entry.finished_us) < cutoff) drop.insert(entry.id);
            }
            if (policy.max_jobs > 0) {
                size_t remaining = terminal.size() - drop.size();
                for (const auto & entry : terminal) {
                    if (remaining <= policy.max_jobs) break;
                    if (drop.insert(entry.id).second) --remaining;
                }
            }
            if (policy.max_total_bytes > 0) {
                uint64_t total = 0;
                for (const auto & entry : terminal)
                    if (!drop.count(entry.id)) total += entry.bytes;
                for (const auto & entry : terminal) {
                    if (total <= policy.max_total_bytes) break;
                    if (drop.insert(entry.id).second) {
                        total = total > entry.bytes ? total - entry.bytes : 0;
                    }
                }
            }
            for (const auto & id : drop) {
                // Delete the durable record while still holding the service
                // lock so a concurrent status()/reconcile() cannot reload and
                // resurrect a job that retention just pruned.
                std::error_code remove_ec;
                fs::remove_all(root / "jobs" / id, remove_ec);
                p->jobs.erase(id);
                p->launches.erase(id);
            }
        }
    } catch (...) {}
}
void service::reconcile(const std::string & workspace) {
    fs::path root;
    try {
        auto cfg = config(workspace);
        root = resolved_output_root_dir(workspace, cfg);
    } catch (...) { return; }
    if (!root.is_absolute()) return;
    std::error_code ec;
    if (!fs::is_directory(root / "jobs", ec) || ec) return;
    std::vector<std::pair<std::string,json>> loaded;
    for (auto & entry : fs::directory_iterator(root / "jobs", ec)) {
        if (ec) break;
        if (!entry.is_directory(ec)) continue;
        auto rec_path = entry.path() / "job.json";
        if (!fs::is_regular_file(rec_path, ec)) continue;
        json rec;
        try { rec = json::parse(read_text(rec_path)); } catch (...) { continue; }
        if (!rec.is_object() || !rec.contains("id") || !rec.at("id").is_string()) continue;
        const auto id = rec.at("id").get<std::string>();
        {
            std::lock_guard<std::mutex> lk(p->mu);
            if (id == p->active) continue;
        }
        const auto state = rec.value("state", std::string());
        if (!terminal_state(state)) {
            const auto pid = rec.value("owner_pid", uint32_t(0));
            const auto started = rec.value("owner_started", int64_t(0));
            const auto exe = rec.value("owner_executable", std::string());
            if (!process_owner_alive(pid, started, exe)) {
                bool completed = false;
                auto prov_path = entry.path() / "provenance.json";
                if (fs::is_regular_file(prov_path, ec)) {
                    try {
                        auto prov = json::parse(read_text(prov_path));
                        if (prov.at("artifacts").is_array() && !prov.at("artifacts").empty()) {
                            rec["artifacts"] = prov.at("artifacts");
                            rec["state"] = "completed";
                            rec["stage"] = "complete";
                            rec["error"] = nullptr;
                            completed = true;
                        }
                    } catch (...) {}
                }
                if (!completed) {
                    rec["state"] = "interrupted";
                    rec["stage"] = "interrupted";
                    rec["artifacts"] = json::array();
                    rec["error"] = "runtime restarted during active media job";
                }
                // A hard-killed worker cannot run its own cleanup. Remove any
                // unpromoted partial artifact left inside this job directory.
                std::error_code clean_ec;
                for (const auto & f : fs::directory_iterator(entry.path(), clean_ec)) {
                    if (f.is_regular_file(clean_ec) && f.path().extension() == ".partial")
                        fs::remove(f.path(), clean_ec);
                }
                rec["terminal"] = true;
                rec["resolved_after_restart"] = true;
                try { publish(rec_path, rec.dump()); } catch (...) {}
            }
        }
        loaded.emplace_back(id, std::move(rec));
    }
    std::lock_guard<std::mutex> lk(p->mu);
    for (auto & entry : loaded) {
        // Do not resurrect a job that retention pruned while this scan was
        // running: prune erases the map entry and removes the directory
        // under p->mu, so re-check the record file under the same lock.
        std::error_code exist_ec;
        if (p->jobs.count(entry.first) != 0 || !fs::is_regular_file(job_record_path(root, entry.first), exist_ec)) continue;
        p->jobs[entry.first] = std::move(entry.second);
    }
}
namespace {
// Friendly-defaults auto-create (fix17-profiles): when the config file is
// missing (config() synthetic empty-profiles path) or the profiles array is
// empty with no friendly_defaults_seeded marker, models() seeds the same
// friendly profiles the packaging creator writes (create_portable_release.py
// seed_local_media_profiles) from complete catalog bundles discovered by
// scan_models. The marker is persisted only after a successful seed, so
// profiles the user later deletes are never resurrected. Templates are
// mirrored in the creator — keep the two in sync; validation here is the
// server's validate_profile, the runtime source of truth.
void ensure_server_owned_config_fields(json & cfg, const std::string & workspace);
std::string friendly_candidate_key(const json & cand) {
    std::string key = cand.value("family", std::string()) + "|";
    if (has_nonempty_string(cand, "diffusion_path")) key += cand.at("diffusion_path").get<std::string>();
    else if (has_nonempty_string(cand, "model_path")) key += cand.at("model_path").get<std::string>();
    return key;
}
json friendly_pick(const json & discovered, const std::string & family, const std::string & prefer_token) {
    std::vector<json> pool;
    for (const auto & cand : discovered) {
        if (cand.is_object() && cand.value("family", std::string()) == family) pool.push_back(cand);
    }
    if (pool.empty()) return {};
    if (!prefer_token.empty()) {
        std::vector<json> tagged;
        for (const auto & cand : pool) {
            if (to_lower(friendly_candidate_key(cand)).find(prefer_token) != std::string::npos) tagged.push_back(cand);
        }
        if (!tagged.empty()) pool = tagged;
    }
    std::sort(pool.begin(), pool.end(), [](const json & a, const json & b) {
        return friendly_candidate_key(a) < friendly_candidate_key(b);
    });
    return pool.front();
}
json friendly_make_profile(const json & candidate, const std::string & id, const json & default_overrides) {
    if (candidate.is_null()) return {};
    json p = candidate;
    p.erase("label"); p.erase("already_configured");
    p.erase("valid"); p.erase("validation"); p.erase("error");
    p["id"] = id;
    json defs = p.value("defaults", json::object());
    if (!defs.is_object()) defs = json::object();
    for (auto it = default_overrides.begin(); it != default_overrides.end(); ++it) defs[it.key()] = it.value();
    p["defaults"] = defs;
    try { validate_profile(p); } catch (const std::exception &) { return {}; }
    return p;
}
json build_friendly_profiles(const json & discovered) {
    const json interp = {{"latent_interp_2x", true}, {"latent_interp_alpha", 0.7},
                         {"latent_interp_mode", "rife_hip"}, {"interp_flow_scale", 0.5},
                         {"interp_rife_weights", ""}};
    json profiles = json::array();
    auto add = [&](const json & p) { if (!p.is_null() && p.is_object()) profiles.push_back(p); };
    add(friendly_make_profile(friendly_pick(discovered, "flux2", ""), "image-1024",
                              {{"width", 1024}, {"height", 1024}, {"steps", 4}}));
    const json wan = friendly_pick(discovered, "wan_ti2v", "");
    add(friendly_make_profile(wan, "video-720p-30-to-60",
                              {{"width", 1280}, {"height", 720}, {"video_frames", 81}, {"fps", 30},
                               {"steps", 12}, {"latent_interp_2x", true}, {"latent_interp_alpha", 0.7},
                               {"latent_interp_mode", "rife_hip"}, {"interp_flow_scale", 0.5},
                               {"interp_rife_weights", ""}}));
    json hi = friendly_pick(discovered, "ltx2", "");
    if (hi.is_null()) hi = wan;
    json hi_overrides = {{"width", 1920}, {"height", 1080}, {"video_frames", 81}, {"fps", 30}};
    for (auto it = interp.begin(); it != interp.end(); ++it) hi_overrides[it.key()] = it.value();
    add(friendly_make_profile(hi, "video-1080p-30-to-60", hi_overrides));
    add(friendly_make_profile(friendly_pick(discovered, "stable_audio", "medium"), "audio-music", json::object()));
    json speech = friendly_pick(discovered, "kokoro_tts", "");
    if (speech.is_null()) speech = friendly_pick(discovered, "qwen3_tts", "");
    if (!speech.is_null() && to_lower(speech.value("family", std::string())) == "kokoro_tts") {
        speech["backend"] = "cpu";
        speech["architecture"] = "cpu";
    }
    add(friendly_make_profile(speech, "speech", json::object()));
    json stt = friendly_pick(discovered, "crisperwhisper", "");
    if (stt.is_null()) stt = friendly_pick(discovered, "canary_asr", "");
    if (stt.is_null()) stt = friendly_pick(discovered, "kroko_asr", "");
    if (!stt.is_null()) {
        stt["backend"] = "cpu";
        stt["architecture"] = "cpu";
        add(friendly_make_profile(stt, "stt", json::object()));
    }
    return profiles;
}
bool friendly_marker_on(const json & cfg) {
    return cfg.is_object() && cfg.contains("friendly_defaults_seeded") &&
           cfg.at("friendly_defaults_seeded").is_boolean() && cfg.at("friendly_defaults_seeded").get<bool>();
}
bool friendly_profiles_empty(const json & cfg) {
    return !cfg.contains("profiles") || !cfg.at("profiles").is_array() || cfg.at("profiles").empty();
}
} // namespace
json service::models(const std::string & workspace) {
    reconcile(workspace);
    try {
        auto cfg = config(workspace);
        std::string friendly_error;
        // Fail-soft friendly auto-create: discovery/persist errors record an
        // error field and still return the (empty) models response.
        if (!friendly_marker_on(cfg) && friendly_profiles_empty(cfg)) {
            static std::mutex friendly_mu;
            std::lock_guard<std::mutex> friendly_lock(friendly_mu);
            try {
                auto cfg2 = config(workspace);
                if (!friendly_marker_on(cfg2) && friendly_profiles_empty(cfg2)) {
                    json discovered = json::array();
                    std::set<std::string> seen_keys;
                    std::vector<fs::path> scanned_roots = approved_model_roots(workspace, cfg2);
                    auto merge_scan = [&](const json & scan) {
                        if (!scan.is_object() || !scan.value("ok", false) || !scan.contains("discovered")) return;
                        for (const auto & cand : scan.at("discovered")) {
                            if (seen_keys.insert(friendly_candidate_key(cand)).second) discovered.push_back(cand);
                        }
                    };
                    merge_scan(scan_models(workspace, json::object()));
                    if (const char * env_root = std::getenv("LLAMA_RUNTIME_MODELS_DIR"); env_root && *env_root) {
                        const fs::path extra = fs::u8path(env_root);
                        std::error_code ec;
                        const fs::path canon = fs::weakly_canonical(extra, ec);
                        if (!ec && fs::is_directory(canon, ec)) {
                            bool already = false;
                            for (const auto & r : scanned_roots) if (r == canon) already = true;
                            if (!already) {
                                scanned_roots.push_back(canon);
                                merge_scan(scan_models(workspace, {{"directory", canon.u8string()}}));
                            }
                        }
                    }
                    auto seeded = build_friendly_profiles(discovered);
                    if (!seeded.empty()) {
                        ensure_server_owned_config_fields(cfg2, workspace);
                        if (!cfg2.contains("model_roots") || !cfg2.at("model_roots").is_array() || cfg2.at("model_roots").empty()) {
                            json roots = json::array();
                            for (const auto & r : scanned_roots) roots.push_back(r.u8string());
                            cfg2["model_roots"] = roots;
                        }
                        cfg2["profiles"] = seeded;
                        cfg2["friendly_defaults_seeded"] = true;
                        publish(default_config_path(workspace), cfg2.dump(2));
                        cfg = cfg2;
                    } else {
                        friendly_error = "no complete media model bundles found under approved model roots";
                    }
                }
            } catch (const std::exception & e) {
                friendly_error = e.what();
            }
        }
        auto profiles = build_validated_profiles(cfg);
        auto saved = load_saved_defaults(defaults_file_path(workspace, cfg));
        auto resolved = resolve_defaults_map(profiles, saved);
        auto actions = build_actions_array(profiles, resolved);
        const std::string media_exe = resolved_media_worker_exe(cfg);
        const std::string audio_exe = resolved_audio_worker_exe(cfg);
        const fs::path out_root = resolved_output_root_dir(workspace, cfg);
        json model_roots = json::array();
        for (const auto & r : approved_model_roots(workspace, cfg)) model_roots.push_back(r.u8string());
        const auto catalog = model_catalog_info(workspace, cfg);
        const auto policy = read_media_policy(cfg);
        json queue_ids = json::array();
        size_t active_queue = 0;
        {
            std::lock_guard<std::mutex> lock(p->mu);
            for (const auto & id : p->queue) queue_ids.push_back(id);
            active_queue = p->active.empty() ? 0 : 1;
        }
        return {
            {"ok", true},
            {"profiles", profiles},
            {"actions", actions},
            {"defaults", resolved},
            {"voice_roles", (saved.is_object() && saved.contains("voice_roles") && saved.at("voice_roles").is_object()) ? saved.at("voice_roles") : json::object()},
            {"schemas", family_schemas()},
            {"model_catalog", catalog},
            {"model_roots", model_roots},
            {"policy", media_policy_json(policy)},
            {"queue", {{"active", active_queue}, {"queued", queue_ids.size()}, {"job_ids", queue_ids}}},
            {"friendly_defaults_seeded", friendly_marker_on(cfg)},
            {"friendly_auto_create_error", friendly_error.empty() ? json(nullptr) : json(friendly_error)},
            {"worker_info", {
                {"config_path", default_config_path(workspace).u8string()},
                {"worker_path", media_exe},
                {"worker_exists", fs::is_regular_file(fs::u8path(media_exe))},
                {"audio_worker_path", audio_exe},
                {"audio_worker_exists", fs::is_regular_file(fs::u8path(audio_exe))},
                {"output_root", out_root.u8string()},
                {"model_catalog_path", catalog.value("path", std::string())},
            }},
        };
    } catch (const std::exception & e) { return failure(e.what()); }
}
namespace {
bool has_forbidden_server_field(const json & obj, std::string & bad_key) {
    static const char * forbidden[] = {
        "worker_path", "audio_worker_path", "output_root",
        "defaults_path", "reference_roots", "model_roots"
    };
    for (const char * k : forbidden) {
        if (obj.contains(k)) { bad_key = k; return true; }
    }
    return false;
}
json sanitize_profile_payload(const json & raw, std::string & err) {
    if (!raw.is_object()) { err = "profile object is required"; return {}; }
    std::string bad_key;
    if (has_forbidden_server_field(raw, bad_key)) {
        err = "server-owned field cannot be set by client: " + bad_key;
        return {};
    }
    const std::string id = raw.value("id", std::string());
    if (id.empty()) { err = "profile id must not be empty"; return {}; }
    for (unsigned char c : id) {
        if (!(std::isalnum(c) || c == '-' || c == '_' || c == '.')) {
            err = "profile id may only contain letters, digits, '-', '_', '.'";
            return {};
        }
    }
    json p = raw;
    p["id"] = id;
    if (!p.contains("backend")) {
        const std::string pf = to_lower(p.value("family", std::string()));
        const std::string pk = to_lower(p.value("kind", std::string()));
        p["backend"] = (pf == "kokoro_tts" || pk == "stt") ? "cpu" : "hip";
    }
    if (!p.contains("architecture")) p["architecture"] = (p.value("backend", std::string()) == "cpu") ? "cpu" : "gfx1030";
    if (!p.contains("device")) p["device"] = 0;
    if (!p.contains("weight_format")) p["weight_format"] = "q8";
    if (has_nonempty_string(p, "family")) {
        const std::string fam = to_lower(p.at("family").get<std::string>());
        const auto schema = find_family_schema(fam);
        if (schema.is_null()) { err = "unsupported profile family: " + fam; return {}; }
        p["family"] = fam;
        if (!p.contains("kind")) p["kind"] = schema.at("kind");
        if (schema.contains("task") && !p.contains("task")) p["task"] = schema.at("task");
        if (!p.contains("capabilities")) p["capabilities"] = schema.at("capabilities");
        if (!p.contains("defaults") && schema.contains("defaults")) p["defaults"] = schema.at("defaults");
    }
    if (p.contains("cache") && !p.at("cache").is_object()) { err = "cache must be an object"; return {}; }
    if (!p.contains("cache") && (p.value("kind", std::string()) == "image" || p.value("kind", std::string()) == "video")) {
        p["cache"] = {{"mode", "disabled"}, {"conditioning_cache_size", 0}};
    }
    if (p.contains("defaults") && !p.at("defaults").is_object()) { err = "defaults must be an object"; return {}; }
    // Strip transient read-only metadata returned by media.models.
    p.erase("valid"); p.erase("validation"); p.erase("error"); p.erase("already_configured");
    return p;
}
void check_profile_model_paths_allowed(const json & profile,
        const std::vector<fs::path> & roots,
        const std::set<std::string> & discovered_files) {
    static const char * path_keys[] = {
        "model_path", "diffusion_path", "encoder_path", "vae_path",
        "audio_encoder_path", "audio_vae_path", "embeddings_connectors_path"
    };
    for (const char * k : path_keys) {
        if (!has_nonempty_string(profile, k)) continue;
        const fs::path raw = fs::u8path(profile.at(k).get<std::string>());
        if (!raw.is_absolute())
            throw std::runtime_error(std::string("model component must be an absolute path: ") + k);
        std::error_code ec;
        const fs::path canon = fs::weakly_canonical(raw, ec);
        if (ec || !fs::is_regular_file(canon, ec) || ec)
            throw std::runtime_error(std::string("model component file not found: ") + k);
        if (!has_allowed_model_extension(canon))
            throw std::runtime_error(std::string("model component must be a .gguf or .safetensors file: ") + k);
        bool allowed = discovered_files.count(to_lower(canon.u8string())) > 0;
        if (!allowed) {
            for (const auto & r : roots) {
                if (beneath(canon, r)) { allowed = true; break; }
            }
        }
        if (!allowed)
            throw std::runtime_error(std::string("model component is outside approved model roots (scan folder first or set BEELLAMA_MEDIA_MODEL_ROOTS): ") + k);
    }
}
void ensure_server_owned_config_fields(json & cfg, const std::string & workspace) {
    cfg["version"] = 1;
    if (!has_nonempty_string(cfg, "worker_path")) cfg["worker_path"] = "bin/rdna2-media-worker.exe";
    if (!has_nonempty_string(cfg, "audio_worker_path")) cfg["audio_worker_path"] = "bin/rdna2-audio-worker.exe";
    if (!has_nonempty_string(cfg, "output_root")) cfg["output_root"] = default_output_root(workspace).u8string();
    if (!cfg.contains("profiles") || !cfg.at("profiles").is_array()) cfg["profiles"] = json::array();
}
void reconcile_defaults_file(const fs::path & dpath, const json & validated_profiles) {
    if (dpath.empty() || !fs::is_regular_file(dpath)) return;
    auto saved = load_saved_defaults(dpath);
    if (!saved.is_object()) return;
    json cleaned = json::object();
    bool changed = false;
    for (auto it = saved.begin(); it != saved.end(); ++it) {
        if (!it.value().is_string()) { changed = true; continue; }
        const std::string pid = it.value().get<std::string>();
        bool valid_match = false;
        for (const auto & p : validated_profiles) {
            if (p.value("id", std::string()) == pid && p.value("valid", false) && profile_has_capability(p, it.key())) {
                valid_match = true;
                break;
            }
        }
        if (valid_match) cleaned[it.key()] = pid;
        else changed = true;
    }
    if (changed) {
        publish(dpath, json{{"version", 1}, {"defaults", cleaned}}.dump(2));
    }
}
} // namespace
json service::add_profile(const std::string & workspace, const json & params) {
    try {
        if (!params.is_object()) return failure("profile payload is required");
        std::string bad_top;
        if (has_forbidden_server_field(params, bad_top))
            return failure("server-owned field cannot be set by client: " + bad_top);
        const json raw = params.contains("profile") ? params.at("profile") : params;
        std::string err;
        json profile = sanitize_profile_payload(raw, err);
        if (!err.empty()) return failure(err);
        std::lock_guard<std::mutex> lock(p->mu);
        if (!p->active.empty() || !p->queue.empty() || p->chain_running || p->active_cpu_ops > 0) return failure("cannot modify media profiles while a media job is active or queued");
        auto cfg = config(workspace);
        ensure_server_owned_config_fields(cfg, workspace);
        const auto roots = approved_model_roots(workspace, cfg);
        check_profile_model_paths_allowed(profile, roots, p->approved_discovered_files);
        validate_profile(profile);
        const std::string id = profile.at("id").get<std::string>();
        for (const auto & existing : cfg.at("profiles")) {
            if (!existing.is_object()) continue;
            if (string_field(existing, "id") == id)
                return failure("a media profile with this id already exists: " + id);
        }
        cfg["profiles"].push_back(profile);
        const fs::path cfg_path = default_config_path(workspace);
        publish(cfg_path, cfg.dump(2));
        auto profiles = build_validated_profiles(cfg);
        const auto dpath = defaults_file_path(workspace, cfg);
        reconcile_defaults_file(dpath, profiles);
        auto saved = load_saved_defaults(dpath);
        auto resolved = resolve_defaults_map(profiles, saved);
        auto actions = build_actions_array(profiles, resolved);
        return {{"ok", true}, {"profile", profile}, {"profiles", profiles},
                {"actions", actions}, {"defaults", resolved}, {"schemas", family_schemas()},
                {"config_path", cfg_path.u8string()}};
    } catch (const std::exception & e) { return failure(e.what()); }
}
json service::update_profile(const std::string & workspace, const json & params) {
    try {
        if (!params.is_object()) return failure("profile payload is required");
        std::string bad_top;
        if (has_forbidden_server_field(params, bad_top))
            return failure("server-owned field cannot be set by client: " + bad_top);
        const json raw = params.contains("profile") ? params.at("profile") : params;
        const std::string target_id = params.value("original_id", raw.is_object() ? raw.value("id", std::string()) : std::string());
        std::string err;
        json profile = sanitize_profile_payload(raw, err);
        if (!err.empty()) return failure(err);
        std::lock_guard<std::mutex> lock(p->mu);
        if (!p->active.empty() || !p->queue.empty() || p->chain_running || p->active_cpu_ops > 0) return failure("cannot modify media profiles while a media job is active or queued");
        auto cfg = config(workspace);
        ensure_server_owned_config_fields(cfg, workspace);
        const auto roots = approved_model_roots(workspace, cfg);
        check_profile_model_paths_allowed(profile, roots, p->approved_discovered_files);
        validate_profile(profile);
        const std::string new_id = profile.at("id").get<std::string>();
        int idx = -1;
        for (size_t i = 0; i < cfg.at("profiles").size(); ++i) {
            if (!cfg.at("profiles")[i].is_object()) continue;
            const std::string eid = string_field(cfg.at("profiles")[i], "id");
            if (eid == target_id) idx = static_cast<int>(i);
            else if (eid == new_id) return failure("another media profile already uses id: " + new_id);
        }
        if (idx < 0) return failure("unknown media profile: " + target_id);
        cfg["profiles"][static_cast<size_t>(idx)] = profile;
        const fs::path cfg_path = default_config_path(workspace);
        publish(cfg_path, cfg.dump(2));
        auto profiles = build_validated_profiles(cfg);
        const auto dpath = defaults_file_path(workspace, cfg);
        reconcile_defaults_file(dpath, profiles);
        auto saved = load_saved_defaults(dpath);
        auto resolved = resolve_defaults_map(profiles, saved);
        auto actions = build_actions_array(profiles, resolved);
        return {{"ok", true}, {"profile", profile}, {"profiles", profiles},
                {"actions", actions}, {"defaults", resolved}, {"schemas", family_schemas()},
                {"config_path", cfg_path.u8string()}};
    } catch (const std::exception & e) { return failure(e.what()); }
}
json service::remove_profile(const std::string & workspace, const json & params) {
    try {
        if (!params.is_object()) return failure("profile id is required");
        const std::string id = params.value("id", params.value("profile_id", std::string()));
        if (id.empty()) return failure("profile id is required");
        std::lock_guard<std::mutex> lock(p->mu);
        if (!p->active.empty() || !p->queue.empty() || p->chain_running || p->active_cpu_ops > 0) return failure("cannot modify media profiles while a media job is active or queued");
        auto cfg = config(workspace);
        ensure_server_owned_config_fields(cfg, workspace);
        json kept = json::array();
        bool removed = false;
        for (const auto & item : cfg.at("profiles")) {
            if (item.is_object() && string_field(item, "id") == id) { removed = true; continue; }
            kept.push_back(item);
        }
        if (!removed) return failure("unknown media profile: " + id);
        cfg["profiles"] = kept;
        const fs::path cfg_path = default_config_path(workspace);
        publish(cfg_path, cfg.dump(2));
        auto profiles = build_validated_profiles(cfg);
        const auto dpath = defaults_file_path(workspace, cfg);
        reconcile_defaults_file(dpath, profiles);
        auto saved = load_saved_defaults(dpath);
        auto resolved = resolve_defaults_map(profiles, saved);
        auto actions = build_actions_array(profiles, resolved);
        return {{"ok", true}, {"removed_id", id}, {"profiles", profiles},
                {"actions", actions}, {"defaults", resolved}, {"schemas", family_schemas()},
                {"config_path", cfg_path.u8string()}};
    } catch (const std::exception & e) { return failure(e.what()); }
}
json service::scan_models(const std::string & workspace, const json & params) {
    try {
        auto cfg = config(workspace);
        std::vector<fs::path> scan_dirs;
        if (params.is_object() && has_nonempty_string(params, "directory")) {
            fs::path d = fs::u8path(params.at("directory").get<std::string>());
            if (!d.is_absolute()) return failure("directory must be an absolute path");
            std::error_code ec;
            const fs::path canon = fs::weakly_canonical(d, ec);
            if (ec || !fs::is_directory(canon, ec) || ec)
                return failure("directory does not exist");
            scan_dirs.push_back(canon);
        } else {
            for (const auto & r : approved_model_roots(workspace, cfg)) {
                std::error_code ec;
                if (fs::is_directory(r, ec)) scan_dirs.push_back(r);
            }
        }
        std::vector<std::pair<fs::path, std::string>> files;
        std::set<std::string> seen_canon;
        for (const auto & root : scan_dirs) {
            std::error_code ec;
            for (auto it = fs::recursive_directory_iterator(root, fs::directory_options::skip_permission_denied, ec);
                 it != fs::recursive_directory_iterator(); it.increment(ec)) {
                if (ec) { ec.clear(); continue; }
                try {
                    std::error_code entry_ec;
                    if (!it->is_regular_file(entry_ec) || entry_ec) continue;
                    if (!has_allowed_model_extension(it->path())) continue;
                    const fs::path canon = fs::weakly_canonical(it->path(), entry_ec);
                    if (entry_ec) continue;
                    const std::string key = to_lower(canon.u8string());
                    if (seen_canon.insert(key).second) {
                        files.emplace_back(canon, to_lower(canon.filename().u8string()));
                    }
                } catch (...) {
                    continue;
                }
            }
        }
        const json catalog = load_model_catalog(workspace, cfg);
        const fs::path catalog_source = model_catalog_path(workspace, cfg);
        const auto & bundles = catalog.at("bundles");
        std::set<std::string> existing_ids;
        for (const auto & ep : cfg.at("profiles")) {
            if (!ep.is_object()) continue;
            const std::string eid = string_field(ep, "id");
            if (!eid.empty()) existing_ids.insert(eid);
        }
        std::set<std::string> used_ids = existing_ids;
        std::set<std::string> discovered_approve;
        auto approve_paths = [&](const json & prof) {
            for (const char * k : {"model_path", "diffusion_path", "encoder_path", "vae_path",
                                   "audio_encoder_path", "audio_vae_path", "embeddings_connectors_path"}) {
                if (has_nonempty_string(prof, k)) {
                    std::error_code aec;
                    const auto canon = fs::weakly_canonical(fs::u8path(prof.at(k).get<std::string>()), aec);
                    if (!aec) discovered_approve.insert(to_lower(canon.u8string()));
                }
            }
        };
        json discovered = json::array();
        for (const auto & bundle : bundles) {
            try {
                if (!bundle.is_object()) continue;
                const std::string family = to_lower(bundle.value("family", std::string()));
                const std::string kind = bundle.value("kind", std::string());
                const auto schema = find_family_schema(family);
                if (schema.is_null()) continue;
                if (!bundle.contains("components") || !bundle.at("components").is_array() || bundle.at("components").empty()) continue;
                const auto & components = bundle.at("components");
                const std::string primary_field = bundle.value("primary",
                        components.at(0).is_object() ? components.at(0).value("field", std::string()) : std::string());
                if (primary_field.empty()) continue;
                const json * primary = nullptr;
                for (const auto & comp : components) {
                    if (comp.is_object() && comp.value("field", std::string()) == primary_field) { primary = &comp; break; }
                }
                if (!primary) continue;
                for (const auto & file : files) {
                    if (catalog_match_score(file, *primary) < 0) continue;
                    const std::string primary_path = file.first.u8string();
                    std::string id = safe_filename_stem(primary_path);
                    if (used_ids.count(id)) {
                        const std::string base = id;
                        for (size_t suffix = 2; used_ids.count(base + "-" + std::to_string(suffix)); ++suffix)
                            id = base + "-" + std::to_string(suffix);
                    }
                    json prof = {{"id", id}, {"kind", kind}, {"family", family},
                                 {"capabilities", schema.value("capabilities", json::array())}};
                    if (schema.contains("task")) prof["task"] = schema.at("task");
                    if (has_nonempty_string(bundle, "weight_format")) prof["weight_format"] = bundle.at("weight_format");
                    bool complete = true;
                    for (const auto & comp : components) {
                        if (!comp.is_object() || !has_nonempty_string(comp, "field")) { complete = false; break; }
                        const std::string field = comp.at("field").get<std::string>();
                        if (field == primary_field) {
                            // Each matching primary file defines its own
                            // bundle; never replace it with the "best" file
                            // elsewhere in the folder (e.g. multiple audio
                            // checkpoints of the same family).
                            prof[field] = primary_path;
                            continue;
                        }
                        const std::string selected = select_catalog_component(files, comp);
                        if (selected.empty()) { complete = false; break; }
                        prof[field] = selected;
                    }
                    if (!complete) continue;
                    if (bundle.contains("defaults") && bundle.at("defaults").is_object()) prof["defaults"] = bundle.at("defaults");
                    if (bundle.contains("cache") && bundle.at("cache").is_object()) prof["cache"] = bundle.at("cache");
                    if (bundle.contains("placement") && bundle.at("placement").is_object()) prof["placement"] = bundle.at("placement");
                    if (bundle.contains("variant_defaults") && bundle.at("variant_defaults").is_array()) {
                        const std::string lower_primary = to_lower(file.first.filename().u8string());
                        for (const auto & variant : bundle.at("variant_defaults")) {
                            if (!variant.is_object() || !variant.contains("tokens") || !variant.at("tokens").is_array()) continue;
                            bool matched = true;
                            for (const auto & tok : variant.at("tokens")) {
                                if (!tok.is_string() || lower_primary.find(to_lower(tok.get<std::string>())) == std::string::npos) {
                                    matched = false; break;
                                }
                            }
                            if (matched && variant.contains("defaults") && variant.at("defaults").is_object()) {
                                json merged = prof.value("defaults", json::object());
                                for (auto it = variant.at("defaults").begin(); it != variant.at("defaults").end(); ++it)
                                    merged[it.key()] = it.value();
                                prof["defaults"] = merged;
                            }
                        }
                    }
                    std::string default_backend = (family == "kokoro_tts" || kind == "stt") ? "cpu" : "hip";
                    if (has_nonempty_string(bundle, "backend")) {
                        const std::string bb = to_lower(bundle.at("backend").get<std::string>());
                        if (bb == "cpu" || bb == "hip") default_backend = bb;
                    }
                    prof["backend"] = default_backend;
                    prof["architecture"] = (default_backend == "cpu") ? "cpu" : "gfx1030";
                    prof["device"] = 0;
                    if (!prof.contains("weight_format")) prof["weight_format"] = "q8";
                    bool matched_existing = existing_ids.count(id) > 0;
                    if (!matched_existing && cfg.contains("profiles") && cfg.at("profiles").is_array()) {
                        const std::string lower_primary_path = to_lower(primary_path);
                        for (const auto & ep : cfg.at("profiles")) {
                            if (!ep.is_object()) continue;
                            if (to_lower(ep.value("family", std::string())) != family) continue;
                            if (to_lower(ep.value(primary_field, std::string())) == lower_primary_path) {
                                matched_existing = true;
                                break;
                            }
                        }
                    }
                    prof["already_configured"] = matched_existing;
                    prof["label"] = bundle.value("label", family);
                    try { validate_profile(prof); } catch (const std::exception &) { continue; }
                    approve_paths(prof);
                    used_ids.insert(id);
                    discovered.push_back(std::move(prof));
                }
            } catch (const std::exception &) { continue; }
        }
        {
            std::lock_guard<std::mutex> lock(p->mu);
            for (const auto & fp : discovered_approve) p->approved_discovered_files.insert(fp);
        }
        json scanned = json::array();
        for (const auto & d : scan_dirs) scanned.push_back(d.u8string());
        json file_list = json::array();
        for (const auto & f : files) file_list.push_back(f.first.u8string());
        return {{"ok", true}, {"scanned_directories", scanned}, {"discovered", discovered}, {"files", file_list},
                {"catalog_version", catalog.value("catalog_version", std::string())},
                {"catalog_source", catalog_source.u8string()}};
    } catch (const std::exception & e) { return failure(e.what()); }
}
json service::upload_reference(const std::string & workspace, const json & params) {
    try {
        if (!params.is_object()) return failure("data_base64 and kind are required");
        const std::string kind = params.value("kind", std::string());
        if (kind != "image" && kind != "audio") return failure("kind must be 'image' or 'audio'");
        if (!has_nonempty_string(params, "data_base64")) return failure("data_base64 is required");
        const std::string b64 = params.at("data_base64").get<std::string>();
        auto cfg = config(workspace);
        const media_policy policy = read_media_policy(cfg);
        // Zero means unlimited; operators can opt in to limits.max_reference_upload_bytes.
        if (policy.max_reference_upload_bytes > 0) {
            if (policy.max_reference_upload_bytes <= (UINT64_MAX - 16) / 4 &&
                    b64.size() > (policy.max_reference_upload_bytes * 4) / 3 + 16) {
                return failure("reference file exceeds configured max_reference_upload_bytes limit");
            }
        }
        const std::string bytes = base64::decode(b64);
        if (bytes.empty()) return failure("invalid or empty reference file");
        if (policy.max_reference_upload_bytes > 0 && bytes.size() > policy.max_reference_upload_bytes) {
            return failure("reference file exceeds configured max_reference_upload_bytes limit");
        }
        std::string ext, mime;
        if (kind == "image") {
            mime = image_mime_from_header(bytes, ext);
            if (mime.empty()) return failure("unsupported image header (use PNG, JPEG, GIF, or BMP)");
        } else {
            if (!looks_like_wav_bytes(bytes)) return failure("invalid WAV file (PCM/float RIFF WAVE required)");
            ext = ".wav";
            mime = "audio/wav";
        }
        const fs::path refs_dir = resolved_output_root_dir(workspace, cfg) / "references";
        const std::string sha = digest(bytes);
        const std::string stem = safe_filename_stem(params.value("filename", kind));
        const std::string fname = sha.substr(0, 16) + "-" + stem + ext;
        const fs::path target = refs_dir / fname;
        publish(target, bytes);
        return {{"ok", true}, {"path", fs::weakly_canonical(target).u8string()}, {"filename", fname},
                {"kind", kind}, {"mime", mime}, {"bytes", bytes.size()}, {"sha256", sha}};
    } catch (const std::exception & e) { return failure(e.what()); }
}
json service::list_references(const std::string & workspace) {
    try {
        auto cfg = config(workspace);
        const fs::path refs_dir = resolved_output_root_dir(workspace, cfg) / "references";
        json refs = json::array();
        std::error_code ec;
        if (fs::is_directory(refs_dir, ec)) {
            for (const auto & entry : fs::directory_iterator(refs_dir, ec)) {
                if (ec) break;
                if (!entry.is_regular_file(ec)) continue;
                const std::string ext = to_lower(entry.path().extension().u8string());
                std::string kind, mime;
                if (ext == ".wav") { kind = "audio"; mime = "audio/wav"; }
                else if (ext == ".png") { kind = "image"; mime = "image/png"; }
                else if (ext == ".jpg" || ext == ".jpeg") { kind = "image"; mime = "image/jpeg"; }
                else if (ext == ".gif") { kind = "image"; mime = "image/gif"; }
                else if (ext == ".bmp") { kind = "image"; mime = "image/bmp"; }
                else continue;
                refs.push_back({
                    {"path", fs::weakly_canonical(entry.path()).u8string()},
                    {"filename", entry.path().filename().u8string()},
                    {"kind", kind},
                    {"mime", mime},
                    {"bytes", entry.file_size(ec)},
                });
            }
        }
        return {{"ok", true}, {"references", refs}, {"directory", refs_dir.u8string()}};
    } catch (const std::exception & e) { return failure(e.what()); }
}
json service::attach_conversation(const std::string & workspace, const json & params) {
    try {
        if (!params.is_object()) return failure("conversation_id is required");
        const std::string conv_id = params.value("conversation_id", std::string());
        if (conv_id.empty()) return failure("conversation_id is required");
        const std::string from_conv = params.value("from_conversation_id", std::string());
        std::set<std::string> targets;
        if (params.contains("job_ids") && params.at("job_ids").is_array()) {
            for (const auto & item : params.at("job_ids")) {
                if (item.is_string() && !item.get<std::string>().empty()) targets.insert(item.get<std::string>());
            }
        }
        if (targets.empty() && from_conv.empty()) return failure("job_ids or from_conversation_id is required");
        reconcile(workspace);
        auto cfg = config(workspace);
        const fs::path root = resolved_output_root_dir(workspace, cfg);
        json attached = json::array();
        std::vector<json> attached_jobs;
        lifecycle observed_hooks;
        {
            std::lock_guard<std::mutex> lock(p->mu);
            observed_hooks = p->hooks;
            for (auto & kv : p->jobs) {
                auto & job = kv.second;
                const bool match_id = targets.count(kv.first) > 0;
                const bool match_from = !from_conv.empty() && string_field(job, "conversation_id") == from_conv;
                if (!match_id && !match_from) continue;
                job["conversation_id"] = conv_id;
                if (has_nonempty_string(params, "branch_id")) job["branch_id"] = params.at("branch_id").get<std::string>();
                try { publish(job_record_path(root, kv.first), job.dump()); } catch (...) {}
                attached.push_back(kv.first);
                attached_jobs.push_back(job);
            }
        }
        if (observed_hooks.on_attached) {
            for (const auto & job : attached_jobs) {
                try { observed_hooks.on_attached(job); } catch (...) {}
            }
        }
        return {{"ok", true}, {"conversation_id", conv_id}, {"attached_job_ids", attached}};
    } catch (const std::exception & e) { return failure(e.what()); }
}
json service::defaults(const std::string & workspace) {
    reconcile(workspace);
    try {
        auto cfg = config(workspace);
        auto profiles = build_validated_profiles(cfg);
        auto saved = load_saved_defaults(defaults_file_path(workspace, cfg));
        auto resolved = resolve_defaults_map(profiles, saved);
        json voice_roles = (saved.is_object() && saved.contains("voice_roles") && saved.at("voice_roles").is_object()) ? saved.at("voice_roles") : json::object();
        return {{"ok",true},{"defaults",resolved},{"configured",saved},{"voice_roles",voice_roles}};
    } catch (const std::exception & e) { return failure(e.what()); }
}
json service::set_default(const std::string & workspace, const json & params) {
    try {
        if (!params.is_object()) return failure("capability and profile_id are required");
        if (params.contains("voice_role") && params.at("voice_role").is_string()) {
            const std::string role = params.at("voice_role").get<std::string>();
            if (role != "main" && role != "argus" && role != "round_table")
                return failure("voice_role must be main, argus, or round_table");
            const std::string vid = params.value("voice_id", std::string());
            auto cfg = config(workspace);
            const auto dpath = defaults_file_path(workspace, cfg);
            std::lock_guard<std::mutex> lock(p->mu);
            auto saved = load_saved_defaults(dpath);
            if (!saved.is_object()) saved = json::object();
            if (!saved.contains("voice_roles") || !saved.at("voice_roles").is_object()) saved["voice_roles"] = json::object();
            if (vid.empty()) saved["voice_roles"].erase(role);
            else saved["voice_roles"][role] = vid;
            if (!dpath.empty()) publish(dpath, json{{"version",1},{"defaults",saved}}.dump(2));
            return {{"ok",true},{"voice_role",role},{"voice_id",vid},{"voice_roles",saved["voice_roles"]}};
        }
        std::string raw_cap = params.value("capability", std::string());
        if (raw_cap.empty()) raw_cap = params.value("action", std::string());
        const std::string cap = action_capability(raw_cap);
        if (cap.empty()) return failure("unknown media capability or action");
        if (!params.contains("profile_id") || !params.at("profile_id").is_string())
            return failure("profile_id string is required");
        const std::string profile_id = params.at("profile_id").get<std::string>();
        auto cfg = config(workspace);
        auto profiles = build_validated_profiles(cfg);
        if (!profile_id.empty()) {
            json matched;
            for (const auto & p : profiles) {
                if (!p.is_object()) continue;
                if (string_field(p, "id") == profile_id) {
                    if (!matched.is_null()) return failure("duplicate profile ID");
                    matched = p;
                }
            }
            if (matched.is_null()) return failure("unknown media profile");
            if (!matched.value("valid", false))
                return failure(std::string("invalid media profile: ") + matched.value("error", std::string("validation failed")));
            if (!profile_has_capability(matched, cap))
                return failure("profile does not support capability: " + cap);
        }
        const auto dpath = defaults_file_path(workspace, cfg);
        std::lock_guard<std::mutex> lock(p->mu);
        auto saved = load_saved_defaults(dpath);
        if (!saved.is_object()) saved = json::object();
        if (profile_id.empty()) saved.erase(cap);
        else saved[cap] = profile_id;
        if (!dpath.empty()) {
            publish(dpath, json{{"version",1},{"defaults",saved}}.dump(2));
        }
        auto resolved = resolve_defaults_map(profiles, saved);
        return {{"ok",true},{"capability",cap},{"profile_id",profile_id},{"defaults",resolved},
                {"actions",build_actions_array(profiles, resolved)}};
    } catch (const std::exception & e) { return failure(e.what()); }
}
json service::status(const json & params, const std::string & workspace) {
    try {
    if (!params.is_object()) return failure("status params must be an object");
    // Reconcile scans and parses every durable job record, so polling it on
    // every status call is O(retained jobs) per poll. Throttle it per
    // workspace: in-memory job state (the hot poll path) is authoritative
    // for known jobs, and an unknown job id always forces a reconcile so
    // disk-only records after a restart are still discovered immediately.
    {
        const std::string queried = string_field(params, "job_id");
        bool must_reconcile = false;
        {
            std::lock_guard<std::mutex> lock(p->mu);
            if (!queried.empty() && !p->jobs.count(queried) && p->active != queried) must_reconcile = true;
            if (!must_reconcile) {
                const auto now = monotonic_ms();
                auto it = p->reconcile_at_ms.find(workspace);
                if (it == p->reconcile_at_ms.end() || now - it->second >= 5000) {
                    p->reconcile_at_ms[workspace] = now;
                    must_reconcile = true;
                }
            }
        }
        if (must_reconcile) reconcile(workspace);
    }
    std::lock_guard<std::mutex> lock(p->mu);
    json queue_ids = json::array();
    for (const auto & queued : p->queue) queue_ids.push_back(queued);
    auto decorate = [&](json job, const std::string & id) {
        if (p->active == id) job["queue_position"] = 0;
        else {
            for (size_t i = 0; i < p->queue.size(); ++i)
                if (p->queue[i] == id) { job["queue_position"] = i + 1; break; }
        }
        return job;
    };
    const auto id = string_field(params, "job_id");
    if (!id.empty()) {
        auto it = p->jobs.find(id);
        if (it == p->jobs.end()) return failure("unknown media job");
        return {{"ok",true},{"job",decorate(it->second, id)},{"active_job_id",p->active},
                {"queue",queue_ids},{"queue_length",p->queue.size()},
                {"recovery_required",p->recovery_required}};
    }
    const std::string filter_conv = string_field(params, "conversation_id");
    const std::string filter_draft = string_field(params, "draft_id");
    json filtered = json::object();
    for (const auto & kv : p->jobs) {
        if (!filter_conv.empty() || !filter_draft.empty()) {
            const std::string jc = string_field(kv.second, "conversation_id");
            if (!((!filter_conv.empty() && jc == filter_conv) || (!filter_draft.empty() && jc == filter_draft)))
                continue;
        }
        filtered[kv.first] = decorate(kv.second, kv.first);
    }
    return {{"ok",true},{"active_job_id",p->active},{"queue",queue_ids},
            {"queue_length",p->queue.size()},{"recovery_required",p->recovery_required},
            {"jobs",filtered}};
    } catch (const std::exception & e) { return failure(e.what()); }
}
json service::cancel(const json & params) {
    try {
    if (!params.is_object()) return failure("job is not active or queued");
    json terminal_job;
    lifecycle hooks;
    bool notify = false;
    std::string active_id;
    const auto id = string_field(params, "job_id");
    if (id.empty()) return failure("job is not active or queued");
    {
        std::lock_guard<std::mutex> lock(p->mu);
        if (id == p->active) {
            auto cit = p->cancel_tokens.find(id);
            if (cit != p->cancel_tokens.end() && cit->second) cit->second->store(true);
            server_log_service::buffer().add(server_log_service::level::warn, "media",
                "media job " + id + " cancel requested");
            return {{"ok",true},{"job_id",id},{"state","cancelling"}};
        }
        auto it = p->jobs.find(id);
        if (it == p->jobs.end() || it->second.value("terminal", false))
            return failure("job is not active or queued");
        auto & q = p->queue;
        auto qit = std::find(q.begin(), q.end(), id);
        if (qit == q.end()) {
            auto cit = p->cancel_tokens.find(id);
            if (cit != p->cancel_tokens.end() && cit->second) {
                cit->second->store(true);
                server_log_service::buffer().add(server_log_service::level::warn, "media",
                    "media job " + id + " cancel requested");
                return {{"ok",true},{"job_id",id},{"state","cancelling"}};
            }
            return failure("job is not active or queued");
        }
        auto & job = it->second;
        job["state"] = "cancelled";
        job["stage"] = "complete";
        job["terminal"] = true;
        job["error"] = "cancelled before start";
        job["finished_at"] = monotonic_ms();
        job["finished_unix"] = wall_clock_seconds();
        job["finished_unix_us"] = wall_clock_microseconds();
        job["finished_seq"] = p->next_finish_seq++;
        q.erase(qit);
        p->launches.erase(id);
        p->cancel_tokens.erase(id);
        try { if (!p->last_root.empty()) publish(job_record_path(p->last_root, id), job.dump()); } catch (...) {}
        terminal_job = job;
        hooks = p->hooks;
        notify = static_cast<bool>(hooks.on_terminal);
        active_id = p->active;
    }
    if (notify) {
        try { hooks.on_terminal(terminal_job); } catch (...) {}
    }
    return {{"ok",true},{"job_id",id},{"state","cancelled"},
            {"active_job_id",active_id}};
    } catch (const std::exception & e) { return failure(e.what()); }
}
json service::submit(const std::string & workspace, const std::string & kind,
        const json & params, const json & scope) {
    try {
        const bool is_audio = (kind == "audio" || kind == "speech");
        if (kind != "image" && kind != "video" && !is_audio) return failure("invalid media kind");
        if (!params.is_object()) return failure("prompt is required");
        const std::string prompt_text = params.contains("prompt") && params.at("prompt").is_string()
                ? params.at("prompt").get<std::string>()
                : (is_audio && params.contains("text") && params.at("text").is_string() ? params.at("text").get<std::string>() : std::string());
        if (prompt_text.empty()) return failure("prompt is required");
        reconcile(workspace);
        prune_jobs(workspace);
        auto cfg = config(workspace);
        const auto policy = read_media_policy(cfg);
        const std::string req_action = params.value("action", std::string());
        std::string req_cap = params.value("capability", std::string());
        if (req_cap.empty() && !req_action.empty()) req_cap = action_capability(req_action);
        if (!req_action.empty() && req_cap.empty()) return failure("unknown media action");
        if (!req_cap.empty() && action_capability(req_cap).empty()) return failure("unknown media capability");
        const std::string effective_cap = req_cap.empty() ? kind : action_capability(req_cap);
        if (capability_kind(effective_cap) != kind) return failure("action/capability kind mismatch");
        auto profile_id = params.value("profile_id", std::string());
        if (profile_id.empty()) {
            auto validated = build_validated_profiles(cfg);
            auto saved = load_saved_defaults(defaults_file_path(workspace, cfg));
            auto resolved = resolve_defaults_map(validated, saved);
            profile_id = resolved.value(effective_cap, std::string());
            if (profile_id.empty()) return failure("no default media profile configured for " + effective_cap);
        }
        json profile;
        for (const auto & candidate : cfg.at("profiles")) {
            if (!candidate.is_object()) continue;
            if (string_field(candidate, "id") == profile_id) {
                if (!profile.is_null()) return failure("duplicate profile ID");
                profile = candidate;
            }
        }
        if (profile.is_null()) return failure("unknown media profile");
        validate_profile(profile);
        if (profile.at("kind") != kind) return failure("profile kind mismatch");
        if (!req_cap.empty() && !profile_has_capability(profile, effective_cap))
            return failure("profile does not support capability: " + effective_cap);
        if (effective_cap == "video_audio_conditioned" &&
                (!params.contains("ref_audio") || !params.at("ref_audio").is_string() ||
                 params.at("ref_audio").get<std::string>().empty()))
            return failure("ref_audio is required for create_video_from_audio");
        const std::string req_conv_id = params.value("conversation_id", std::string());
        const std::string req_branch_id = params.value("branch_id", std::string());
        std::string exe = is_audio ? resolved_audio_worker_exe(cfg) : resolved_media_worker_exe(cfg);
        auto root = resolved_output_root_dir(workspace, cfg);
        if (!root.is_absolute() || !fs::u8path(exe).is_absolute() || !fs::is_regular_file(fs::u8path(exe)))
            return failure("absolute output root and existing worker executable required");
        const bool replay = params.value("replay",false);
        bool seeded = params.contains("seed") && params.at("seed").is_number_unsigned();
        if (!seeded && params.contains("seed") && params.at("seed").is_number_integer())
            seeded = params.at("seed").get<int64_t>() >= 0;
        if (params.contains("seed") && (!seeded ||
                (params.at("seed").is_number_unsigned() && params.at("seed").get<uint64_t>() > INT64_MAX)))
            return failure("seed must be a nonnegative signed 64-bit integer");
        if (replay && !seeded) return failure("replay requires an explicit seed");
        json args = profile.value("defaults",json::object());
        if (!args.is_object()) return failure("invalid profile defaults");
        for (auto it = params.begin(); it != params.end(); ++it) {
            if (it.key() != "profile_id" && it.key() != "replay" && it.key() != "action" &&
                it.key() != "capability" && it.key() != "conversation_id" && it.key() != "branch_id")
                args[it.key()] = it.value();
        }
        // Output locations and command are owned by the service.
        args.erase("output_root"); args.erase("command");
        if (!seeded) args.erase("seed");
        const std::set<std::string> allowed = is_audio
            ? std::set<std::string>{"prompt","text","negative_prompt","seed","duration","duration_seconds","steps","guidance","speaker","voice","voice_id","language","instruct","format","threads"}
            : std::set<std::string>{"prompt","negative_prompt","seed","width","height","steps",
                "sampler","scheduler","guidance","video_frames","fps","reference_image","ref_audio","cache","checkpoint","resume",
                "latent_interp_2x","latent_interp_alpha","latent_interp_mode","interp_flow_scale","interp_rife_weights"};
        for (auto it=args.begin(); it!=args.end(); ++it)
            if (!allowed.count(it.key())) return failure("unsupported media parameter: " + it.key());
        if (is_audio) {
            if (args.contains("threads")) {
                const auto & tv = args.at("threads");
                bool ok_threads = false;
                if (tv.is_number_unsigned()) ok_threads = tv.get<uint64_t>() >= 1;
                else if (tv.is_number_integer()) ok_threads = tv.get<int64_t>() >= 1;
                if (!ok_threads) return failure("threads must be a positive integer");
            }
            if (args.contains("duration") && (!args.at("duration").is_number() ||
                    !std::isfinite(args.at("duration").get<double>()) ||
                    args.at("duration").get<double>() <= 0.0))
                return failure("invalid audio duration");
            if (args.contains("duration_seconds") && (!args.at("duration_seconds").is_number() ||
                    !std::isfinite(args.at("duration_seconds").get<double>()) ||
                    args.at("duration_seconds").get<double>() <= 0.0))
                return failure("invalid audio duration_seconds");
            if (args.contains("format") && (!args.at("format").is_string() || args.at("format").get<std::string>() != "wav"))
                return failure("only wav audio format is supported");
        }
        if (args.contains("cache")) {
            const auto & cache = args.at("cache");
            static const std::set<std::string> cache_modes = {"disabled","easycache","ucache","dbcache","taylorseer","cache_dit","spectrum"};
            static const std::set<std::string> cache_keys = {"mode","reuse_threshold","start_percent","end_percent",
                "error_decay_rate","use_relative_threshold","reset_error_on_compute","fn_compute_blocks","bn_compute_blocks",
                "residual_diff_threshold","max_warmup_steps","max_cached_steps","max_continuous_cached_steps",
                "taylorseer_n_derivatives","taylorseer_skip_interval","scm_mask","scm_policy_dynamic",
                "spectrum_w","spectrum_m","spectrum_lam","spectrum_window_size","spectrum_flex_window",
                "spectrum_warmup_steps","spectrum_stop_percent"};
            if (!cache.is_object() || !cache.contains("mode") || !cache.at("mode").is_string() ||
                    !cache_modes.count(cache.at("mode").get<std::string>()))
                return failure("invalid cache mode");
            for (auto it=cache.begin(); it!=cache.end(); ++it)
                if (!cache_keys.count(it.key())) return failure("unsupported cache option: " + it.key());
        }
        for (const char * key : {"checkpoint","resume"})
            if (args.contains(key) && !args.at(key).is_boolean()) return failure(std::string("invalid ") + key);
        const bool wants_checkpoint = args.value("checkpoint",false);
        const bool wants_resume = args.value("resume",false);
        if ((wants_checkpoint || wants_resume) && !seeded)
            return failure("checkpoint/resume requires an explicit seed");
        if ((wants_checkpoint || wants_resume) && args.contains("cache") &&
                args.at("cache").value("mode",std::string("disabled")) != "disabled")
            return failure("checkpoint/resume cannot be combined with a diffusion-step cache");
        for (const char * key : {"negative_prompt","sampler","scheduler","reference_image","ref_audio"})
            if (args.contains(key) && !args.at(key).is_string()) return failure(std::string("invalid ") + key);
        if (args.contains("ref_audio")) {
            if (kind != "video") return failure("ref_audio requires a video request");
            fs::path audio_path = fs::u8path(args.at("ref_audio").get<std::string>());
            if (!audio_path.is_absolute()) return failure("ref_audio must be an existing absolute WAV file");
            std::error_code aec;
            const auto canonical_audio = fs::weakly_canonical(audio_path, aec);
            if (aec || !fs::is_regular_file(canonical_audio, aec) || aec)
                return failure("ref_audio must be an existing absolute WAV file");
            std::vector<fs::path> allowed_roots;
            if (!workspace.empty()) allowed_roots.push_back(fs::u8path(workspace));
            allowed_roots.push_back(root);
            if (cfg.contains("reference_roots") && cfg.at("reference_roots").is_array()) {
                for (const auto & item : cfg.at("reference_roots")) {
                    if (item.is_string() && fs::u8path(item.get<std::string>()).is_absolute())
                        allowed_roots.push_back(fs::u8path(item.get<std::string>()));
                }
            }
            bool audio_allowed = false;
            for (const auto & allowed_root : allowed_roots) {
                if (beneath(canonical_audio, allowed_root)) { audio_allowed = true; break; }
            }
            if (!audio_allowed) return failure("ref_audio must be inside an allowed root");
            auto ext = canonical_audio.extension().u8string();
            std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c){ return char(std::tolower(c)); });
            if (ext != ".wav") return failure("ref_audio must be a .wav file");
            args["ref_audio"] = canonical_audio.u8string();
        }
        if (args.contains("reference_image")) {
            const auto & raw = args.at("reference_image").get<std::string>();
            fs::path image_path = fs::u8path(raw);
            if (!image_path.is_absolute()) return failure("reference_image must be an existing absolute file");
            std::error_code ref_ec;
            const auto canonical = fs::weakly_canonical(image_path, ref_ec);
            if (ref_ec || !fs::is_regular_file(canonical, ref_ec) || ref_ec)
                return failure("reference_image must be an existing absolute file");
            std::vector<fs::path> allowed_roots;
            if (!workspace.empty()) allowed_roots.push_back(fs::u8path(workspace));
            allowed_roots.push_back(root);
            if (cfg.contains("reference_roots")) {
                if (!cfg.at("reference_roots").is_array()) return failure("reference_roots must be an array");
                for (const auto & item : cfg.at("reference_roots")) {
                    if (!item.is_string() || !fs::u8path(item.get<std::string>()).is_absolute())
                        return failure("reference_roots entries must be absolute paths");
                    allowed_roots.push_back(fs::u8path(item.get<std::string>()));
                }
            }
            bool allowed = false;
            for (const auto & allowed_root : allowed_roots) {
                if (beneath(canonical, allowed_root)) { allowed = true; break; }
            }
            if (!allowed) return failure("reference_image must be inside an allowed root");
            if (!looks_like_supported_image(canonical)) return failure("reference_image must be a supported image file");
            args["reference_image"] = canonical.u8string();
        }
        auto integer_range = [&](const char * key, int64_t low, int64_t high, int64_t multiple) {
            if (!args.contains(key)) return true;
            if (!args.at(key).is_number_integer()) return false;
            const auto n = args.at(key).get<int64_t>();
            return n >= low && n <= high && n % multiple == 0;
        };
        // Spatial dimensions must be >= 16 and multiples of 8 (VAE latent divisibility).
        // Steps, video_frames, and fps have no arbitrary policy ceiling beyond signed 32-bit
        // protocol/buffer safety (format-inherent RIFF/AVI/WAV limits still apply in workers).
        if (!integer_range("width", 16, INT32_MAX, 8) || !integer_range("height", 16, INT32_MAX, 8) ||
                !integer_range("steps", 1, INT32_MAX, 1) || !integer_range("video_frames", 1, INT32_MAX, 1) ||
                !integer_range("fps", 1, INT32_MAX, 1)) return failure("invalid generation dimensions or settings");
        if (args.contains("width") && args.contains("height")) {
            const int64_t w = args.at("width").get<int64_t>();
            const int64_t h = args.at("height").get<int64_t>();
            if (w > 0 && h > 0 && w > INT64_MAX / h / 4) return failure("generation dimensions overflow buffer arithmetic");
        }
        if (args.contains("guidance") && (!args.at("guidance").is_number() ||
                !std::isfinite(args.at("guidance").get<double>()) ||
                args.at("guidance").get<double>() < 0.0))
            return failure("invalid guidance");
        if (args.contains("latent_interp_2x") || args.contains("latent_interp_alpha") || args.contains("latent_interp_mode") ||
            args.contains("interp_flow_scale") || args.contains("interp_rife_weights")) {
            if (kind != "video") return failure("latent_interp_2x requires an LTXAV video model");
            if (args.contains("latent_interp_2x") && !args.at("latent_interp_2x").is_boolean())
                return failure("latent_interp_2x must be a boolean");
            if (args.contains("latent_interp_alpha") && (!args.at("latent_interp_alpha").is_number() ||
                    !std::isfinite(args.at("latent_interp_alpha").get<double>()) ||
                    args.at("latent_interp_alpha").get<double>() < 0.0 || args.at("latent_interp_alpha").get<double>() > 1.0))
                return failure("latent_interp_alpha must be in [0,1]");
            if (args.contains("latent_interp_mode") && args.at("latent_interp_mode").is_string() &&
                    args.at("latent_interp_mode").get<std::string>() == "rife_vulkan")
                return failure("latent_interp_mode 'rife_vulkan' is unsupported and removed; use 'rife_hip' with interp_rife_weights instead");
            if (args.contains("latent_interp_mode") && (!args.at("latent_interp_mode").is_string() ||
                    (args.at("latent_interp_mode").get<std::string>() != "slerp" &&
                     args.at("latent_interp_mode").get<std::string>() != "lerp" &&
                     args.at("latent_interp_mode").get<std::string>() != "cog" &&
                     args.at("latent_interp_mode").get<std::string>() != "block_flow" &&
                     args.at("latent_interp_mode").get<std::string>() != "dis_flow" &&
                     args.at("latent_interp_mode").get<std::string>() != "fsr3_of" &&
                     args.at("latent_interp_mode").get<std::string>() != "rife_hip")))
                return failure("latent_interp_mode must be slerp, lerp, cog, block_flow, dis_flow, fsr3_of, or rife_hip");
            if (args.contains("interp_flow_scale") && (!args.at("interp_flow_scale").is_number() ||
                    !std::isfinite(args.at("interp_flow_scale").get<double>())))
                return failure("interp_flow_scale must be one of 0.25, 0.5, or 1.0");
            if (args.value("latent_interp_2x", false) && args.contains("interp_flow_scale")) {
                const double fs_val = args.at("interp_flow_scale").get<double>();
                if (std::abs(fs_val - 0.25) > 1e-6 && std::abs(fs_val - 0.5) > 1e-6 && std::abs(fs_val - 1.0) > 1e-6)
                    return failure("interp_flow_scale must be one of 0.25, 0.5, or 1.0");
            }
            if (args.contains("interp_rife_weights") && !args.at("interp_rife_weights").is_string())
                return failure("interp_rife_weights must be a string");
            if (args.value("latent_interp_2x", false) &&
                args.value("latent_interp_mode", std::string("slerp")) == "rife_hip") {
                std::string rife_weights = args.value("interp_rife_weights", std::string());
                if (rife_weights.empty()) {
                    // Packaged default (licenses/rife/rife-4.25.packed shipped with the
                    // runtime): beside the executable, or one level up (bin/ layout).
                    // Resolved into args here so replay identity and worker dispatch
                    // both see the concrete content path.
                    const auto exe_dir = fs::u8path(exe).parent_path();
                    for (const auto& cand : {exe_dir / "licenses" / "rife" / "rife-4.25.packed",
                                             exe_dir / ".." / "licenses" / "rife" / "rife-4.25.packed"}) {
                        std::error_code cec;
                        const auto resolved = fs::weakly_canonical(cand, cec);
                        if (!cec && fs::is_regular_file(resolved, cec)) { rife_weights = resolved.u8string(); break; }
                    }
                    if (!rife_weights.empty()) args["interp_rife_weights"] = rife_weights;
                }
                if (rife_weights.empty())
                    return failure("interp_rife_weights is required when latent_interp_mode=rife_hip (packed flat-binary weights from tools/pack_rife_weights.py, or the packaged licenses/rife/rife-4.25.packed)");
                std::error_code rec_ec;
                if (!fs::is_regular_file(fs::u8path(rife_weights), rec_ec))
                    return failure("interp_rife_weights '" + rife_weights + "' does not exist or is not a regular file");
            }
            if (args.value("latent_interp_2x", false) && args.contains("video_frames") &&
                    args.at("video_frames").is_number_integer() &&
                    (args.at("video_frames").get<int64_t>() - 1) / 8 + 1 < 2)
                return failure("latent_interp_2x requires at least 2 latent frames");
        }
        args["command"] = kind == "speech" ? "generate_speech" : (kind == "audio" ? "generate_audio" : "generate_" + kind);
        {
            std::error_code space_ec;
            fs::create_directories(root, space_ec);
            space_ec.clear();
            const auto space = fs::space(root, space_ec);
            if (!space_ec && policy.min_free_disk_bytes > 0 && space.available < policy.min_free_disk_bytes)
                return failure("insufficient free disk space for media output");
        }
        std::vector<std::thread> finished_threads;
        {
            std::lock_guard<std::mutex> lock(p->mu);
            finished_threads = p->take_finished_threads();
        }
        for (auto & t : finished_threads) if (t.joinable()) t.join();
        std::lock_guard<std::mutex> lock(p->mu);
        if (p->stopping) return failure("media service is stopping");
        if (p->recovery_required) return failure("agent restore requires recovery before further media jobs");
        const bool is_cpu_job = is_audio && profile.value("backend", std::string("hip")) == "cpu";
        const bool start_now = is_cpu_job ? true : (p->active.empty() && !p->chain_running);
        if (!is_cpu_job && !start_now && policy.max_queue_jobs > 0 && p->queue.size() >= policy.max_queue_jobs)
            return failure("media job queue is full");
        const auto id = new_id();
        const auto hooks = p->hooks;
        auto cancel_token = std::make_shared<std::atomic<bool>>(false);
        p->cancel_tokens[id] = cancel_token;
        if (!is_cpu_job && start_now) { p->active = id; }
        p->last_workspace = workspace;
        p->last_root = root;
        auto job_root = root / "jobs" / id;
        uint32_t owner_pid = 0;
#ifdef _WIN32
        owner_pid = GetCurrentProcessId();
#endif
        p->jobs[id] = {{"id",id},{"kind",kind},{"capability",effective_cap},{"profile_id",profile_id},
            {"action", req_action.empty() ? json(nullptr) : json(req_action)},
            {"prompt", prompt_text},
            {"conversation_id", req_conv_id.empty() ? json(nullptr) : json(req_conv_id)},
            {"branch_id", req_branch_id.empty() ? json(nullptr) : json(req_branch_id)},
            {"native_tool", !scope.empty()},
            {"scope_profile_id", scope.is_object() && scope.contains("profile_id") && scope.at("profile_id").is_string()
                    ? scope.at("profile_id") : json(nullptr)},
            {"state","queued"},{"stage","queued"},{"terminal",false},
            {"created_unix",wall_clock_seconds()},
            {"started_at",monotonic_ms()},{"owner_pid",owner_pid},{"owner_started",current_process_start()},
            {"owner_executable",current_executable()},{"origin","runtime"},{"artifacts",json::array()},{"error",nullptr}};
        // The durable job record is written before any GPU work so a restart
        // during preparation, park or generation leaves an interrupted state.
        try {
            fs::create_directories(job_root);
            publish(job_record_path(root,id), p->jobs[id].dump());
        } catch (const std::exception & e) {
            p->jobs.erase(id);
            p->cancel_tokens.erase(id);
            if (!is_cpu_job && start_now) p->active.clear();
            return failure(std::string("cannot persist media job record: ") + e.what());
        }
        if (!is_cpu_job && !start_now) p->queue.push_back(id);
        if (is_cpu_job) { p->jobs[id]["backend"] = "cpu"; p->jobs[id]["parked"] = false; }
        args["output_root"] = job_root.u8string();
        const std::string cmd_name = args.at("command").get<std::string>();
        auto request = json{{"job_id",id},{"command",cmd_name},{"params",args},{"scope",scope}};
        auto work = std::make_shared<std::function<void()>>([this,id,kind,effective_cap,profile_id,req_action,prompt_text,req_conv_id,req_branch_id,is_audio,is_cpu_job,root,job_root,profile,exe,args,request,hooks,seeded,replay,wants_checkpoint,wants_resume,policy,cancel_token]() mutable {
                auto update = [&](const char * state, const std::string & stage) {
                    bool changed = false;
                    {
                        std::lock_guard<std::mutex> lk(p->mu);
                        auto & record = p->jobs[id];
                        if (record.value("state",std::string()) == state && record.value("stage",std::string()) == stage) return;
                        record["state"] = state; record["stage"] = stage;
                        try { publish(job_record_path(root,id), record.dump()); } catch (...) {}
                        changed = true;
                    }
                    if (changed) {
                        server_log_service::buffer().add(server_log_service::level::debug, "media",
                            "media job " + id + " state=" + state + " stage=" + stage);
                    }
                };
                auto notify_terminal = [&](const json & job) {
                    if (!hooks.on_terminal) return;
                    try { hooks.on_terminal(job); } catch (...) {}
                };
                std::vector<held_handle_t> held;
                held_guard held_scope{held};
                json checkpoint, artifacts = json::array();
                bool parked = false;
                std::string error;
                auto cancelled_now = [cancel_token, this] { return cancel_token->load() || p->stopping.load(); };
                try {
                    update("preparing","hashing");
                    json identities = {{"worker_sha256",hash_file_held(fs::u8path(exe),cancelled_now,held)}};
                    json libraries = json::object();
                    for (const auto & entry : fs::directory_iterator(fs::u8path(exe).parent_path())) {
                        if (cancelled_now()) throw std::runtime_error("cancelled");
                        auto ext = entry.path().extension().u8string();
                        std::transform(ext.begin(),ext.end(),ext.begin(),[](unsigned char c) { return char(std::tolower(c)); });
                        if (ext == ".dll" && entry.is_regular_file())
                            libraries[entry.path().filename().u8string()] = hash_file_held(entry.path(),cancelled_now,held);
                    }
                    identities["worker_libraries"] = std::move(libraries);
                    const json trusted_identity = {{"worker_sha256",identities.at("worker_sha256")},
                        {"worker_libraries",identities.at("worker_libraries")}};
                    // Release any idle persistent GPU media worker so its exclusive
                    // Global\RDNA2MediaWorkerLeaseV1 mutex does not block probe_worker().
                    if (!is_audio) release_gpu_worker_session();
                    auto health = p->injected ? json{{"fingerprint",{{"available",true},{"fixture",true}}}} :
                        probe_worker(exe,trusted_identity,cancelled_now);
                    identities["worker_health"] = health;
                    if (is_audio) {
                        if (cancelled_now()) throw std::runtime_error("cancelled");
                        identities["model_path"] = hash_file_held(fs::u8path(profile.at("model_path").get<std::string>()),cancelled_now,held);
                    } else {
                        for (const char * k : {"diffusion_path","encoder_path","vae_path"}) {
                            if (cancelled_now()) throw std::runtime_error("cancelled");
                            identities[k] = hash_file_held(fs::u8path(profile.at(k).get<std::string>()),cancelled_now,held);
                        }
                    }
                    // 9.12 - every output-affecting optional component is
                    // content-hashed BEFORE the replay/checkpoint lookup: a
                    // same-path content replacement is a miss, never a false
                    // replay hit. Files stay held (bound) through the job.
                    for (const char * k : {"audio_encoder_path","audio_vae_path","embeddings_connectors_path"}) {
                        if (profile.contains(k) && profile.at(k).is_string() &&
                                !profile.at(k).get<std::string>().empty()) {
                            if (cancelled_now()) throw std::runtime_error("cancelled");
                            identities[k] = hash_file_held(fs::u8path(profile.at(k).get<std::string>()),cancelled_now,held);
                        }
                    }
                    if (args.contains("ref_audio") && args.at("ref_audio").is_string() &&
                            !args.at("ref_audio").get<std::string>().empty()) {
                        if (cancelled_now()) throw std::runtime_error("cancelled");
                        identities["ref_audio"] = hash_file_held(fs::u8path(args.at("ref_audio").get<std::string>()),cancelled_now,held);
                    }
                    if (args.contains("reference_image"))
                        identities["reference_image"] = hash_file_held(fs::u8path(args.at("reference_image").get<std::string>()),cancelled_now,held);
                    if (args.contains("interp_rife_weights"))
                        identities["interp_rife_weights"] = hash_file_held(fs::u8path(args.at("interp_rife_weights").get<std::string>()),cancelled_now,held);
                    auto keyed_args = args;
                    keyed_args.erase("output_root");
                    auto key = digest(json{{"schema",1},{"profile",profile},{"request",keyed_args},{"identities",identities}}.dump());
                    auto checkpoint_args = keyed_args;
                    checkpoint_args.erase("checkpoint");
                    checkpoint_args.erase("resume");
                    const auto checkpoint_key = digest(json{{"schema",1},{"profile",profile},{"request",checkpoint_args},{"identities",identities}}.dump());
                    const auto checkpoint_file = root / "checkpoints" / (checkpoint_key + ".ckpt");
                    const bool save_checkpoint = wants_checkpoint || wants_resume;
                    auto index = root / "replay" / (key + ".json");
                    const bool fingerprint_complete = health.contains("fingerprint") &&
                        health.at("fingerprint").is_object() && health.at("fingerprint").value("available",false);
                    if (replay && !fingerprint_complete)
                        throw std::runtime_error("worker runtime fingerprint is incomplete; exact replay unavailable");
                    if (replay && fs::is_regular_file(index)) {
                        json cached;
                        try {
                            auto receipt = json::parse(read_text(index));
                            if (receipt.at("key") != key) throw std::runtime_error("invalid replay key");
                            cached = receipt.at("artifacts");
                            if (!cached.is_array() || cached.empty()) throw std::runtime_error("empty replay");
                            for (const auto & a : cached) {
                                auto path = fs::u8path(a.at("path").get<std::string>());
                                if (!beneath(path,root) || !fs::is_regular_file(path) || file_hash(path) != a.at("sha256"))
                                    throw std::runtime_error("invalid replay artifact");
                            }
                        } catch (...) { cached = nullptr; }
                        if (!cached.is_null()) {
                            json terminal_job;
                            {
                                std::lock_guard<std::mutex> lk(p->mu);
                                auto & rec = p->jobs[id];
                                rec["state"] = cancelled_now() ? "cancelled" : "completed";
                                rec["stage"] = "complete";
                                rec["terminal"] = true;
                                rec["artifacts"] = cancelled_now() ? json::array() : cached;
                                rec["error"] = nullptr;
                                rec["replayed"] = true;
                                rec["finished_at"] = monotonic_ms();
                                rec["finished_unix"] = wall_clock_seconds();
                                rec["finished_unix_us"] = wall_clock_microseconds();
                                rec["finished_seq"] = p->next_finish_seq++;
                                terminal_job = rec;
                                try { publish(job_record_path(root,id), rec.dump()); } catch (...) {}
                            }
                            notify_terminal(terminal_job);
                            return;
                        }
                    }
                    if (health.contains("fingerprint")) args["__expected_fingerprint"] = health.at("fingerprint");
                    if (!is_cpu_job) {
                        if (!hooks.park || !hooks.restore)
                            throw std::runtime_error("durable GPU handoff is unavailable in this server mode");
                        update("parking","checkpoint");
                        if (cancelled_now()) throw std::runtime_error("cancelled");
                        if (!hooks.park(request,checkpoint,error))
                            throw std::runtime_error(error.empty() ? "durable park refused" : error);
                        parked = true;
                        error.clear();
                    }
                    if (cancelled_now()) throw std::runtime_error("cancelled");
                    fs::create_directories(job_root);
                    update("generating","loading");
                    json worker_profile = profile;
                    if (is_audio) {
                        worker_profile["trusted_identities"] = {
                            {"worker_sha256", identities.at("worker_sha256")},
                            {"worker_libraries", identities.at("worker_libraries")},
                            {"components", {{"model", identities.at("model_path")}}}};
                    } else {
                        json components = {{"diffusion", identities.at("diffusion_path")},
                                           {"encoder", identities.at("encoder_path")},
                                           {"vae", identities.at("vae_path")}};
                        for (const char * k : {"audio_encoder_path","audio_vae_path","embeddings_connectors_path"}) {
                            if (identities.contains(k)) components[k] = identities.at(k);
                        }
                        worker_profile["trusted_identities"] = {
                            {"worker_sha256", identities.at("worker_sha256")},
                            {"worker_libraries", identities.at("worker_libraries")},
                            {"components", std::move(components)}};
                    }
                    json worker_args = args;
                    worker_args.erase("checkpoint");
                    worker_args.erase("resume");
                    if (save_checkpoint) {
                        fs::create_directories(checkpoint_file.parent_path());
                        worker_args["checkpoint_path"] = checkpoint_file.u8string();
                        if (wants_resume) {
                            if (!fs::is_regular_file(checkpoint_file))
                                throw std::runtime_error("checkpoint not found for resume");
                            worker_args["resume_checkpoint"] = checkpoint_file.u8string();
                        }
                    }
                    auto result = p->worker(exe,worker_profile,worker_args,[&](const json & frame) {
                        const std::string stage = frame.value("stage",std::string("sampling"));
                        update("generating",stage);
                        if (frame.contains("current") && frame.contains("total")) {
                            server_log_service::buffer().add(server_log_service::level::trace, "media",
                                "media job " + id + " stage=" + stage + " progress=" +
                                frame.at("current").dump() + "/" + frame.at("total").dump());
                        }
                        std::lock_guard<std::mutex> lk(p->mu);
                        for (const char * field : {"current","total","worker_status"}) if (frame.contains(field)) p->jobs[id][field] = frame.at(field);
                    },cancelled_now);
                    if (!result.value("ok",false)) throw std::runtime_error(result["error"].dump());
                    if (result.contains("metrics") && result.at("metrics").contains("worker_status")) {
                        std::lock_guard<std::mutex> lk(p->mu);
                        p->jobs[id]["worker_status"] = result.at("metrics").at("worker_status");
                        if (result.at("metrics").contains("peak_vram_used_bytes") ||
                            result.at("metrics").contains("hip_memory_after_unload"))
                            p->jobs[id]["metrics"] = result.at("metrics");
                    }
                    if (cancelled_now()) throw std::runtime_error("cancelled");
                    artifacts = result.at("artifacts");
                    if (!artifacts.is_array() || artifacts.empty()) throw std::runtime_error("worker returned no artifacts");
                    uint64_t output_bytes = 0;
                    for (const auto & a : artifacts) {
                        auto path = fs::u8path(a.at("path").get<std::string>());
                        if (!beneath(path,job_root) || !fs::is_regular_file(path) || fs::file_size(path) == 0 ||
                            file_hash(path) != a.at("sha256")) throw std::runtime_error("artifact validation failed");
                        output_bytes += fs::file_size(path);
                        if (policy.max_output_bytes_per_job > 0 && output_bytes > policy.max_output_bytes_per_job)
                            throw std::runtime_error("media artifacts exceed configured per-job output limit");
                        flush_artifact(path);
                        if (!is_audio && a.contains("settings") && a.at("settings").contains("component_sha256")) {
                            const auto & hashes = a.at("settings").at("component_sha256");
                            if (hashes.at("diffusion") != identities.at("diffusion_path") ||
                                hashes.at("encoder") != identities.at("encoder_path") ||
                                hashes.at("vae") != identities.at("vae_path"))
                                throw std::runtime_error("model component changed during generation");
                        }
                        if (!is_audio && identities.contains("reference_image") && a.at("settings").contains("reference_sha256") &&
                            a.at("settings").at("reference_sha256") != identities.at("reference_image"))
                            throw std::runtime_error("reference image changed during generation");
                        if (is_audio) {
                            for (const char * field : {"mime","sample_rate","channels","frames","duration_seconds","seed","settings"})
                                if (!a.contains(field)) throw std::runtime_error("incomplete audio artifact receipt");
                        } else {
                            for (const char * field : {"mime","width","height","frames","seed","settings"})
                                if (!a.contains(field)) throw std::runtime_error("incomplete artifact receipt");
                        }
                    }
                    json receipt = {{"schema",1},{"job_id",id},{"key",key},{"profile_id",profile_id},
                        {"capability",effective_cap},{"action",req_action.empty() ? json(nullptr) : json(req_action)},
                        {"conversation_id",req_conv_id.empty() ? json(nullptr) : json(req_conv_id)},
                        {"branch_id",req_branch_id.empty() ? json(nullptr) : json(req_branch_id)},
                        {"prompt",prompt_text},
                        {"profile",profile},{"request",args},
                        {"identities",identities},{"artifacts",artifacts},{"metrics",result.value("metrics",json::object())}};
                    publish(job_root / "provenance.json",receipt.dump(2));
                    if (seeded && fingerprint_complete) publish(index,receipt.dump());
                    if (save_checkpoint) {
                        std::error_code ck_ec;
                        fs::remove(checkpoint_file, ck_ec);
                    }
                } catch (const std::exception & e) { error = e.what(); }
                  catch (...) { error = "unknown media generation failure"; }
                if (!error.empty()) {
                    std::error_code clean_ec;
                    for (const auto & f : fs::directory_iterator(job_root, clean_ec)) {
                        if (f.is_regular_file(clean_ec) && f.path().extension() == ".partial")
                            fs::remove(f.path(), clean_ec);
                    }
                }
                if (parked) {
                    update("restoring","restore");
                    std::string restore_error;
                    try {
                        if (!hooks.restore(checkpoint,restore_error) && restore_error.empty()) restore_error = "restore refused";
                    } catch (const std::exception & e) { restore_error = e.what(); }
                      catch (...) { restore_error = "unknown restore failure"; }
                    if (!restore_error.empty()) {
                        { std::lock_guard<std::mutex> lk(p->mu); p->recovery_required = true; }
                        error += (error.empty() ? "" : "; ") + std::string("agent restore failed: ") + restore_error;
                    }
                }
                json terminal_job;
                {
                    std::lock_guard<std::mutex> lk(p->mu);
                    auto & job = p->jobs[id];
                    job["state"] = !error.empty() ? (cancelled_now() && error.find("restore failed") == std::string::npos ? "cancelled" : "failed") : "completed";
                    if (job.contains("worker_status")) job["worker_status"]["resident"] = false;
                    job["stage"] = "complete"; job["error"] = error.empty() ? json(nullptr) : json(error);
                    job["artifacts"] = error.empty() ? artifacts : json::array();
                    job["terminal"] = true;
                    job["finished_at"] = monotonic_ms();
                    job["finished_unix"] = wall_clock_seconds();
                    job["finished_unix_us"] = wall_clock_microseconds();
                    job["finished_seq"] = p->next_finish_seq++;
                    terminal_job = job;
                    try { publish(job_record_path(root,id), job.dump()); } catch (...) {}
                }
                notify_terminal(terminal_job);
        });
        p->launches[id] = work;
        if (is_cpu_job) {
            // CPU speech/audio runs independently without blocking the GPU queue or parking the LLM.
            auto done_flag = std::make_shared<std::atomic<bool>>(false);
            ++p->active_cpu_ops;
            try {
                tracked_thread entry;
                entry.done = done_flag;
                entry.thread = std::thread([this, id, workspace, work, done_flag]() {
                    try { (*work)(); } catch (...) {}
                    {
                        std::lock_guard<std::mutex> lk(p->mu);
                        p->launches.erase(id);
                        p->cancel_tokens.erase(id);
                        if (p->active_cpu_ops > 0) --p->active_cpu_ops;
                    }
                    if (!workspace.empty()) prune_jobs(workspace);
                    done_flag->store(true);
                });
                p->cpu_threads.push_back(std::move(entry));
            } catch (...) {
                if (p->active_cpu_ops > 0) --p->active_cpu_ops;
                p->launches.erase(id);
                p->cancel_tokens.erase(id);
                p->jobs.erase(id);
                throw;
            }
        } else if (start_now) {
            p->chain_running = true;
            auto done_flag = std::make_shared<std::atomic<bool>>(false);
            try {
                tracked_thread entry;
                entry.done = done_flag;
                entry.thread = std::thread([this, id, done_flag]() {
                    try { run_queued(id); } catch (...) {}
                    done_flag->store(true);
                });
                p->chain_threads.push_back(std::move(entry));
            } catch (...) {
                p->launches.erase(id);
                p->cancel_tokens.erase(id);
                p->chain_running = false;
                p->active.clear();
                p->jobs.erase(id);
                throw;
            }
        }
        server_log_service::buffer().add(server_log_service::level::debug, "media",
            "media job " + id + " queued kind=" + kind + " capability=" + effective_cap +
            " profile=" + profile_id + " queue_position=" + std::to_string(start_now ? 0 : static_cast<int64_t>(p->queue.size())));
        return {{"ok",true},{"job_id",id},{"state","queued"},
                {"queue_position", start_now ? 0 : static_cast<int64_t>(p->queue.size())}};
    } catch (const std::exception & e) { return failure(e.what()); }
}
json service::transcribe(const std::string & workspace, const json & params) {
    try {
        if (!params.is_object()) return failure("audio_base64 or audio_path is required");
        {
            std::lock_guard<std::mutex> lock(p->mu);
            if (p->stopping) return failure("media service is stopping");
            ++p->active_cpu_ops;
        }
        struct cpu_op_guard {
            service::impl * impl;
            ~cpu_op_guard() {
                std::lock_guard<std::mutex> lock(impl->mu);
                if (impl->active_cpu_ops > 0) --impl->active_cpu_ops;
            }
        } op_guard{p.get()};

        auto cfg = config(workspace);
        const media_policy policy = read_media_policy(cfg);
        auto validated = build_validated_profiles(cfg);
        auto saved = load_saved_defaults(defaults_file_path(workspace, cfg));
        auto resolved = resolve_defaults_map(validated, saved);
        std::string profile_id = string_field(params, "profile_id");
        if (profile_id.empty()) profile_id = resolved.value("stt", std::string());
        if (profile_id.empty()) return failure("no STT profile configured (add a Whisper/CrisperWhisper CPU profile in Settings -> Media generation)");
        json profile;
        for (const auto & cand : cfg.at("profiles")) {
            if (cand.is_object() && string_field(cand, "id") == profile_id) { profile = cand; break; }
        }
        if (profile.is_null()) return failure("unknown STT profile: " + profile_id);
        validate_profile(profile);
        if (profile.value("kind", std::string()) != "stt") return failure("profile kind must be stt");
        if (profile.value("backend", std::string("hip")) != "cpu")
            return failure("STT transcription requires a CPU profile (backend must be 'cpu')");
        const std::string exe = resolved_audio_worker_exe(cfg);
        std::error_code exe_ec;
        if (exe.empty() || !fs::is_regular_file(fs::u8path(exe), exe_ec) || exe_ec) return failure("audio worker executable not found");

        const auto root = resolved_output_root_dir(workspace, cfg);
        const fs::path stt_dir = root / "stt-tmp";
        fs::create_directories(stt_dir);
        fs::path wav_file;
        bool cleanup = false;
        if (has_nonempty_string(params, "audio_base64")) {
            const std::string b64 = params.at("audio_base64").get<std::string>();
            if (policy.max_reference_upload_bytes > 0 &&
                    policy.max_reference_upload_bytes <= (UINT64_MAX - 16) / 4 &&
                    b64.size() > (policy.max_reference_upload_bytes * 4) / 3 + 16) {
                return failure("audio_base64 exceeds configured max_reference_upload_bytes limit");
            }
            const std::string decoded = base64::decode(b64);
            if (decoded.empty())
                return failure("invalid audio_base64 payload");
            if (policy.max_reference_upload_bytes > 0 && decoded.size() > policy.max_reference_upload_bytes)
                return failure("audio_base64 exceeds configured max_reference_upload_bytes limit");
            if (!looks_like_wav_bytes(decoded))
                return failure("invalid WAV audio payload (PCM16 or IEEE float32 RIFF WAVE required)");
            wav_file = stt_dir / (new_id() + ".wav");
            cleanup = true;
            std::ofstream out(wav_file, std::ios::binary | std::ios::trunc);
            if (!out) return failure("cannot stage temporary audio file");
            out.write(decoded.data(), std::streamsize(decoded.size()));
            out.flush();
            if (!out) {
                out.close();
                std::error_code rm_ec;
                fs::remove(wav_file, rm_ec);
                return failure("failed writing temporary audio file");
            }
            out.close();
        } else if (has_nonempty_string(params, "audio_path")) {
            const fs::path raw_path = fs::u8path(params.at("audio_path").get<std::string>());
            if (!raw_path.is_absolute())
                return failure("audio_path must be an existing absolute WAV file");
            std::error_code aec;
            const fs::path canonical_audio = fs::weakly_canonical(raw_path, aec);
            if (aec || !fs::is_regular_file(canonical_audio, aec) || aec)
                return failure("audio_path must be an existing absolute WAV file");
            std::vector<fs::path> allowed_roots;
            if (!workspace.empty()) allowed_roots.push_back(fs::u8path(workspace));
            allowed_roots.push_back(root);
            allowed_roots.push_back(root / "references");
            if (cfg.contains("reference_roots") && cfg.at("reference_roots").is_array()) {
                for (const auto & item : cfg.at("reference_roots")) {
                    if (item.is_string() && fs::u8path(item.get<std::string>()).is_absolute())
                        allowed_roots.push_back(fs::u8path(item.get<std::string>()));
                }
            }
            bool audio_allowed = false;
            for (const auto & allowed_root : allowed_roots) {
                if (beneath(canonical_audio, allowed_root)) { audio_allowed = true; break; }
            }
            if (!audio_allowed) return failure("audio_path must be inside an allowed root");
            if (to_lower(canonical_audio.extension().u8string()) != ".wav")
                return failure("audio_path must be a .wav file");
            if (!looks_like_wav_file(canonical_audio))
                return failure("audio_path is not a valid PCM16/float32 RIFF WAVE file");
            wav_file = canonical_audio;
        } else {
            return failure("audio_base64 or audio_path is required");
        }
        struct tmp_guard { fs::path p; bool on; ~tmp_guard() { if (on) { std::error_code ec; fs::remove(p, ec); } } } tg{wav_file, cleanup};
        json req = {{"command", "transcribe"}, {"audio_path", wav_file.u8string()}};
        if (has_nonempty_string(params, "language")) req["language"] = params.at("language");
        auto res = p->worker(exe, profile, req, [](const json &) {}, [this] { return p->stopping.load(); });
        if (!res.value("ok", false)) return failure(res.value("error", json::object()).dump());
        auto m = res.value("metrics", json::object());
        if (!m.is_object()) m = json::object();
        m["ok"] = true;
        m["profile_id"] = profile_id;
        m["parked"] = false;
        return m;
    } catch (const std::exception & e) { return failure(e.what()); }
}
json service::artifact(const json & params) {
    try {
        if (!params.is_object()) return failure("job_id is required");
        const auto id = string_field(params, "job_id");
        size_t index = 0;
        if (params.contains("index")) {
            const auto & iv = params.at("index");
            if (iv.is_number_unsigned()) {
                index = static_cast<size_t>(iv.get<uint64_t>());
            } else if (iv.is_number_integer()) {
                const int64_t sidx = iv.get<int64_t>();
                if (sidx < 0) return failure("artifact index must be a nonnegative integer");
                index = static_cast<size_t>(sidx);
            } else {
                return failure("artifact index must be a nonnegative integer");
            }
        }
        json a;
        {
            std::lock_guard<std::mutex> lock(p->mu);
            auto it = p->jobs.find(id);
            if (it == p->jobs.end() || it->second.value("state", std::string()) != "completed")
                return failure("completed media job required");
            if (!it->second.contains("artifacts") || !it->second.at("artifacts").is_array())
                return failure("completed media job has no artifacts");
            const auto & arts = it->second.at("artifacts");
            if (index >= arts.size()) return failure("artifact index out of range");
            a = arts.at(index);
        }
        if (!a.is_object() || !has_nonempty_string(a, "path") || !has_nonempty_string(a, "sha256") || !has_nonempty_string(a, "mime"))
            return failure("incomplete artifact metadata");
        auto path = fs::u8path(a.at("path").get<std::string>());
        // Bound each response while allowing arbitrarily large archived media.
        const uint64_t size = fs::file_size(path);
        const bool chunked = params.contains("offset") || params.contains("length");
        const uint64_t offset = params.value("offset",uint64_t(0));
        const uint64_t length = chunked ? params.value("length",uint64_t(8 << 20)) : size;
        if (offset > size || (chunked && length == 0)) return failure("invalid artifact range");
        // Verifying the whole artifact on every <=8 MiB chunk makes retrieval
        // quadratic in artifact size. Cache the verified digest keyed by the
        // recorded hash plus file size and modification time (the same
        // metadata-bound trust model as hash_file_held's digest cache above);
        // any size/mtime change falls back to a full re-hash below.
        {
            const std::string expected_sha = a.at("sha256").get<std::string>();
            std::error_code stat_ec;
            const auto mtime = fs::last_write_time(path, stat_ec);
            std::error_code canon_ec;
            const auto canon_path = fs::weakly_canonical(path, canon_ec);
            const auto key = canon_ec ? path.u8string() : canon_path.u8string();
            struct verified_artifact { uint64_t size = 0; int64_t mtime = 0; std::string sha256; };
            static std::mutex verified_mu;
            static std::map<std::string, verified_artifact> verified;
            const int64_t mtime_ticks = stat_ec ? int64_t(-1) : static_cast<int64_t>(mtime.time_since_epoch().count());
            bool cached = false;
            {
                std::lock_guard<std::mutex> lock(verified_mu);
                const auto it = verified.find(key);
                cached = !stat_ec && !canon_ec && it != verified.end() && it->second.size == size &&
                    it->second.mtime == mtime_ticks && it->second.sha256 == expected_sha;
            }
            if (!cached) {
                if (file_hash(path) != expected_sha) return failure("artifact hash mismatch");
                std::lock_guard<std::mutex> lock(verified_mu);
                if (verified.size() > 1024) verified.clear();
                verified[key] = {size, mtime_ticks, expected_sha};
            }
        }
        const size_t count = static_cast<size_t>(std::min(length,size-offset));
        std::string bytes(count, char(0));
        std::ifstream in(path,std::ios::binary);
        in.seekg(static_cast<std::streamoff>(offset));
        if (count && !in.read(&bytes[0],static_cast<std::streamsize>(count))) return failure("artifact read failed");
        return {{"ok",true},{"mime",a.at("mime")},{"data_base64",base64::encode(bytes.data(),bytes.size())},
            {"artifact",a},{"offset",offset},{"next_offset",offset+count},{"total_bytes",size}};
    } catch (const std::exception & e) { return failure(e.what()); }
}
} // namespace server_media_gen
