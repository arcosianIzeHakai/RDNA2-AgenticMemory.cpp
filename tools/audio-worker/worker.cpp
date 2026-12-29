// SPDX-License-Identifier: MIT
// Copyright (c) 2026 RDNA2-AgenticMemory.cpp contributors
// Combines MIT-licensed worker host code with audiocpp.dll (Apache-2.0 audio.cpp
// statically linked with GPL-3.0-or-later eSpeak-ng 1.52.0); see AUDIO-LICENSES.md.
#define NOMINMAX
#include "audiocpp.h"
#include "json.hpp"
#include <hip/hip_runtime_api.h>
#include <windows.h>
#include <wincrypt.h>
#include <psapi.h>
#include <fcntl.h>
#include <io.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

static std::mutex state_mu, out_mu, session_mu;
static audiocpp_registry * g_registry = nullptr;
static audiocpp_model    * g_model    = nullptr;
static audiocpp_session  * g_active_session = nullptr;
static json g_profile = nullptr;
static json g_model_identity = nullptr;
static std::string g_family;
static std::string g_task;
static std::string g_backend = "hip";
static int g_threads = 4;
static std::string g_job_id;
static std::string g_stage = "idle";
static std::atomic<bool> g_busy{false};
static std::atomic<bool> g_cancelled{false};
static std::thread g_task_thread;

static void emit(const json & j) {
    std::lock_guard<std::mutex> l(out_mu);
    std::cout << j.dump() << std::endl;
}

static void emit_result(const std::string & id, bool ok, json artifacts = json::array(),
                        json metrics = json::object(), json error = nullptr) {
    emit({{"protocol", 1}, {"id", id}, {"event", "result"}, {"ok", ok},
          {"artifacts", std::move(artifacts)}, {"metrics", std::move(metrics)},
          {"error", std::move(error)}});
}

static void emit_fail(const std::string & id, const std::string & code, const std::string & message) {
    emit_result(id, false, json::array(), json::object(), {{"code", code}, {"message", message}});
}

static void emit_progress_unlocked(const std::string & id, const std::string & s, int64_t cur = 0, int64_t total = 1) {
    g_stage = s;
    emit({{"protocol", 1}, {"id", id}, {"event", "progress"},
          {"stage", s}, {"current", cur}, {"total", total}});
}

static void emit_progress(const std::string & id, const std::string & s, int64_t cur = 0, int64_t total = 1) {
    std::lock_guard<std::mutex> l(state_mu);
    emit_progress_unlocked(id, s, cur, total);
}

static void audio_log_cb(audiocpp_log_level, const char * text, void *) {
    if (text) fputs(text, stderr);
}

static json hip_memory_sample() {
    size_t free_bytes = 0, total_bytes = 0;
    const auto rc = hipMemGetInfo(&free_bytes, &total_bytes);
    if (rc != hipSuccess) return {{"ok", false}, {"rc", int(rc)}};
    return {{"ok", true}, {"free_bytes", uint64_t(free_bytes)},
            {"total_bytes", uint64_t(total_bytes)},
            {"used_bytes", uint64_t(total_bytes - free_bytes)}};
}

static json process_io_and_mem_sample() {
    IO_COUNTERS io{};
    PROCESS_MEMORY_COUNTERS_EX proc{};
    proc.cb = sizeof(proc);
    MEMORYSTATUSEX mem{};
    mem.dwLength = sizeof(mem);
    const bool io_ok = GetProcessIoCounters(GetCurrentProcess(), &io) != 0;
    const bool mem_ok = GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *) &proc, sizeof(proc)) != 0;
    const bool sys_ok = GlobalMemoryStatusEx(&mem) != 0;
    return {
        {"read_bytes", io_ok ? uint64_t(io.ReadTransferCount) : uint64_t(0)},
        {"read_ops", io_ok ? uint64_t(io.ReadOperationCount) : uint64_t(0)},
        {"write_bytes", io_ok ? uint64_t(io.WriteTransferCount) : uint64_t(0)},
        {"write_ops", io_ok ? uint64_t(io.WriteOperationCount) : uint64_t(0)},
        {"working_set_bytes", mem_ok ? uint64_t(proc.WorkingSetSize) : uint64_t(0)},
        {"peak_working_set_bytes", mem_ok ? uint64_t(proc.PeakWorkingSetSize) : uint64_t(0)},
        {"private_bytes", mem_ok ? uint64_t(proc.PrivateUsage) : uint64_t(0)},
        {"avail_phys_bytes", sys_ok ? uint64_t(mem.ullAvailPhys) : uint64_t(0)},
        {"avail_pagefile_bytes", sys_ok ? uint64_t(mem.ullAvailPageFile) : uint64_t(0)},
        {"io_ok", io_ok},
        {"mem_ok", mem_ok}
    };
}

static std::string sha256_file(const fs::path & path) {
    HCRYPTPROV prov = 0;
    HCRYPTHASH hash = 0;
    if (!CryptAcquireContextW(&prov, nullptr, nullptr, PROV_RSA_AES, CRYPT_VERIFYCONTEXT))
        throw std::runtime_error("CryptAcquireContextW failed");
    if (!CryptCreateHash(prov, CALG_SHA_256, 0, 0, &hash)) {
        CryptReleaseContext(prov, 0);
        throw std::runtime_error("CryptCreateHash failed");
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        CryptDestroyHash(hash);
        CryptReleaseContext(prov, 0);
        throw std::runtime_error("cannot open file for sha256: " + path.u8string());
    }
    std::vector<char> buf(4 << 20);
    while (in) {
        in.read(buf.data(), std::streamsize(buf.size()));
        const auto got = in.gcount();
        if (got > 0 && !CryptHashData(hash, reinterpret_cast<const BYTE *>(buf.data()), DWORD(got), 0)) {
            CryptDestroyHash(hash);
            CryptReleaseContext(prov, 0);
            throw std::runtime_error("CryptHashData failed");
        }
    }
    if (in.bad()) {
        CryptDestroyHash(hash);
        CryptReleaseContext(prov, 0);
        throw std::runtime_error("failed reading file for sha256: " + path.u8string());
    }
    DWORD dlen = 32;
    BYTE digest[32]{};
    if (!CryptGetHashParam(hash, HP_HASHVAL, digest, &dlen, 0)) {
        CryptDestroyHash(hash);
        CryptReleaseContext(prov, 0);
        throw std::runtime_error("CryptGetHashParam failed");
    }
    CryptDestroyHash(hash);
    CryptReleaseContext(prov, 0);
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (DWORD i = 0; i < dlen; ++i) oss << std::setw(2) << int(digest[i]);
    return oss.str();
}

static bool beneath(const fs::path & path, const fs::path & root) {
    auto p = fs::weakly_canonical(path);
    auto r = fs::weakly_canonical(root);
    auto a = p.begin(), b = r.begin();
    for (; b != r.end(); ++a, ++b)
        if (a == p.end() || *a != *b) return false;
    return a != p.end();
}

static std::string current_exe_path() {
    wchar_t buf[MAX_PATH * 4]{};
    const DWORD cap = DWORD(sizeof(buf) / sizeof(buf[0]));
    const DWORD n = GetModuleFileNameW(nullptr, buf, cap);
    if (!n || n >= cap) return {};
    return fs::path(std::wstring(buf, n)).u8string();
}

static std::set<std::string> model_request_options(const audiocpp_model * model) {
    std::set<std::string> names;
    if (!model) return names;
    const size_t count = audiocpp_model_option_count(model, AUDIOCPP_OPTION_SCOPE_REQUEST);
    for (size_t i = 0; i < count; ++i) {
        const char * name = nullptr;
        if (audiocpp_model_option(model, AUDIOCPP_OPTION_SCOPE_REQUEST, i,
                                  &name, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr) == AUDIOCPP_OK &&
            name && *name) {
            names.insert(name);
        }
    }
    return names;
}

static std::set<std::string> model_load_options(const audiocpp_model * model) {
    std::set<std::string> names;
    if (!model) return names;
    const size_t count = audiocpp_model_option_count(model, AUDIOCPP_OPTION_SCOPE_LOAD);
    for (size_t i = 0; i < count; ++i) {
        const char * name = nullptr;
        if (audiocpp_model_option(model, AUDIOCPP_OPTION_SCOPE_LOAD, i,
                                  &name, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr) == AUDIOCPP_OK &&
            name && *name) {
            names.insert(name);
        }
    }
    return names;
}

static std::string kokoro_language_from_voice(const std::string & voice_expr) {
    if (voice_expr.empty()) return {};
    // Take first voice before any '+' blend or '(' weight.
    size_t cut = voice_expr.find_first_of("+(");
    std::string v = cut == std::string::npos ? voice_expr : voice_expr.substr(0, cut);
    // Trim whitespace.
    size_t a = v.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return {};
    size_t b = v.find_last_not_of(" \t\r\n");
    v = v.substr(a, b - a + 1);
    if (v.size() < 2) return {};
    const char c0 = char(std::tolower(static_cast<unsigned char>(v[0])));
    const char c1 = char(std::tolower(static_cast<unsigned char>(v[1])));
    if ((c0 == 'a') && (c1 == 'f' || c1 == 'm')) return "en-us";
    if ((c0 == 'b') && (c1 == 'f' || c1 == 'm')) return "en-gb";
    if ((c0 == 'e') && (c1 == 'f' || c1 == 'm')) return "es";
    if ((c0 == 'f') && (c1 == 'f' || c1 == 'm')) return "fr";
    if ((c0 == 'h') && (c1 == 'f' || c1 == 'm')) return "hi";
    if ((c0 == 'i') && (c1 == 'f' || c1 == 'm')) return "it";
    if ((c0 == 'j') && (c1 == 'f' || c1 == 'm')) return "ja";
    if ((c0 == 'p') && (c1 == 'f' || c1 == 'm')) return "pt-br";
    if ((c0 == 'z') && (c1 == 'f' || c1 == 'm')) return "zh";
    return {};
}

static std::vector<std::string> read_kokoro_voices_from_gguf(const fs::path & path) {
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
    auto skip_val = [&](auto && self, uint32_t t, int depth) -> bool {
        if (depth > 8) return false;
        switch (t) {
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
        std::string key; uint32_t t = 0;
        if (!rstr(key) || !f.read(reinterpret_cast<char *>(&t), 4)) break;
        if (key == "audiocpp.embedded_files.names" && t == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!f.read(reinterpret_cast<char *>(&et), 4) || !f.read(reinterpret_cast<char *>(&cnt), 8) || et != 8) break;
            for (uint64_t j = 0; j < cnt; ++j) {
                std::string name;
                if (!rstr(name)) return voices;
                if (name.rfind("voices/", 0) == 0 && name.size() > 11 && name.compare(name.size() - 4, 4, ".bin") == 0) {
                    voices.push_back(name.substr(7, name.size() - 11));
                }
            }
            std::sort(voices.begin(), voices.end());
            return voices;
        }
        if (!skip_val(skip_val, t, 0)) break;
    }
    return voices;
}

static json known_voices_for_model(const std::string & family, const std::string & model_path) {
    if (family == "kokoro_tts") {
        auto vs = read_kokoro_voices_from_gguf(fs::u8path(model_path));
        return json(vs);
    }
    if (family == "qwen3_tts") {
        std::string lower = model_path;
        std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        if (lower.find("customvoice") != std::string::npos || lower.find("custom_voice") != std::string::npos) {
            return json::array({"aiden", "dylan", "eric", "ono_anna", "ryan", "serena", "sohee", "uncle_fu", "vivian"});
        }
    }
    return json::array();
}

static void read_wav_pcm_float(const fs::path & in_path, std::vector<float> & samples,
                               size_t & frames, int & sample_rate, int & channels) {
    std::ifstream f(in_path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open input wav: " + in_path.u8string());
    f.seekg(0, std::ios::end);
    const std::streamoff file_end = f.tellg();
    f.seekg(0, std::ios::beg);
    char riff[4]{}; uint32_t riff_sz = 0; char wave[4]{};
    if (!f.read(riff, 4) || std::memcmp(riff, "RIFF", 4) != 0 ||
        !f.read(reinterpret_cast<char *>(&riff_sz), 4) ||
        !f.read(wave, 4) || std::memcmp(wave, "WAVE", 4) != 0) {
        throw std::runtime_error("input file is not a valid RIFF/WAVE file");
    }
    uint16_t audio_fmt = 0, ch = 0, bps = 0;
    uint32_t sr = 0;
    std::vector<uint8_t> data;
    while (f) {
        char cid[4]{}; uint32_t csz = 0;
        if (!f.read(cid, 4) || !f.read(reinterpret_cast<char *>(&csz), 4)) break;
        if (std::memcmp(cid, "fmt ", 4) == 0 && csz >= 16) {
            uint32_t byte_rate = 0; uint16_t align = 0;
            if (!f.read(reinterpret_cast<char *>(&audio_fmt), 2) ||
                !f.read(reinterpret_cast<char *>(&ch), 2) ||
                !f.read(reinterpret_cast<char *>(&sr), 4) ||
                !f.read(reinterpret_cast<char *>(&byte_rate), 4) ||
                !f.read(reinterpret_cast<char *>(&align), 2) ||
                !f.read(reinterpret_cast<char *>(&bps), 2)) {
                throw std::runtime_error("truncated input wav fmt chunk");
            }
            if (csz > 16) f.seekg(std::streamoff(csz - 16), std::ios::cur);
        } else if (std::memcmp(cid, "data", 4) == 0) {
            const std::streamoff cur = f.tellg();
            if (cur < 0 || file_end < cur || uint64_t(csz) > uint64_t(file_end - cur))
                throw std::runtime_error("truncated input wav data chunk");
            data.resize(csz);
            if (csz > 0 && !f.read(reinterpret_cast<char *>(data.data()), csz))
                throw std::runtime_error("truncated input wav data chunk");
        } else {
            f.seekg(std::streamoff(csz), std::ios::cur);
        }
        if (csz & 1) f.seekg(1, std::ios::cur);
    }
    if (ch == 0 || ch > 32767 || sr == 0 || sr > uint32_t(std::numeric_limits<int>::max()) || data.empty())
        throw std::runtime_error("input wav missing or invalid fmt/data chunks");
    channels = int(ch);
    sample_rate = int(sr);
    if (audio_fmt == 1 && bps == 16) {
        const size_t n = data.size() / 2;
        frames = n / size_t(ch);
        samples.resize(frames * size_t(ch));
        const int16_t * p = reinterpret_cast<const int16_t *>(data.data());
        for (size_t i = 0; i < samples.size(); ++i) samples[i] = float(p[i]) / 32768.0f;
    } else if (audio_fmt == 3 && bps == 32) {
        const size_t n = data.size() / 4;
        frames = n / size_t(ch);
        samples.resize(frames * size_t(ch));
        std::memcpy(samples.data(), data.data(), samples.size() * 4);
    } else {
        throw std::runtime_error("unsupported input wav format (expected PCM16 or IEEE float32)");
    }
}

static void write_wav_pcm16(const fs::path & out_path, const float * samples,
                            size_t frames, int sample_rate, int channels,
                            double & out_rms, float & out_peak, uint64_t & out_clipped) {
    if (!samples || frames == 0 || sample_rate <= 0 || channels <= 0 || channels > 32767)
        throw std::runtime_error("invalid generated audio buffer");
    if (frames > std::numeric_limits<size_t>::max() / size_t(channels))
        throw std::runtime_error("audio buffer size overflow");
    const size_t total_samples = frames * size_t(channels);
    if (uint64_t(total_samples) > (uint64_t(UINT32_MAX) - 44ull) / 2ull)
        throw std::runtime_error("audio output exceeds RIFF WAV 4 GiB limit");
    const uint64_t data_bytes = uint64_t(total_samples) * 2ull;
    const uint64_t byte_rate64 = uint64_t(sample_rate) * uint64_t(channels) * 2ull;
    if (byte_rate64 > uint64_t(UINT32_MAX))
        throw std::runtime_error("audio byte_rate exceeds RIFF WAV limit");
    std::vector<int16_t> pcm(total_samples);
    double sum_sq = 0.0;
    float peak = 0.0f;
    uint64_t clipped = 0;
    for (size_t i = 0; i < total_samples; ++i) {
        float v = samples[i];
        if (!std::isfinite(v)) v = 0.0f;
        const float av = std::fabs(v);
        if (av > peak) peak = av;
        if (v > 1.0f) { v = 1.0f; ++clipped; }
        else if (v < -1.0f) { v = -1.0f; ++clipped; }
        const int32_t q = int32_t(std::lround(double(v) * 32767.0));
        pcm[i] = int16_t(std::clamp<int32_t>(q, -32768, 32767));
        const double norm = double(pcm[i]) / 32768.0;
        sum_sq += norm * norm;
    }
    out_rms = std::sqrt(sum_sq / double(total_samples));
    out_peak = peak;
    out_clipped = clipped;

    const fs::path tmp = fs::u8path(out_path.u8string() + ".tmp");
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) throw std::runtime_error("cannot create wav temp file: " + tmp.u8string());
        auto w16 = [&](uint16_t v) { f.write(reinterpret_cast<const char *>(&v), 2); };
        auto w32 = [&](uint32_t v) { f.write(reinterpret_cast<const char *>(&v), 4); };
        const uint32_t riff_size = uint32_t(36ull + data_bytes);
        const uint32_t byte_rate = uint32_t(byte_rate64);
        const uint16_t block_align = uint16_t(channels * 2);
        f.write("RIFF", 4);
        w32(riff_size);
        f.write("WAVE", 4);
        f.write("fmt ", 4);
        w32(16);
        w16(1); // PCM
        w16(uint16_t(channels));
        w32(uint32_t(sample_rate));
        w32(byte_rate);
        w16(block_align);
        w16(16);
        f.write("data", 4);
        w32(uint32_t(data_bytes));
        f.write(reinterpret_cast<const char *>(pcm.data()), std::streamsize(data_bytes));
        f.flush();
        if (!f) {
            f.close();
            std::error_code ec;
            fs::remove(tmp, ec);
            throw std::runtime_error("failed writing wav data");
        }
    }
    // Flush and atomically publish
    HANDLE h = CreateFileW(tmp.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        const BOOL flushed = FlushFileBuffers(h);
        CloseHandle(h);
        if (!flushed) {
            DeleteFileW(tmp.c_str());
            throw std::runtime_error("failed flushing wav output");
        }
    }
    bool moved = false;
    DWORD last_err = 0;
    for (int attempt = 0; attempt < 20; ++attempt) {
        if (MoveFileExW(tmp.c_str(), out_path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            moved = true;
            break;
        }
        last_err = GetLastError();
        if (last_err != ERROR_SHARING_VIOLATION && last_err != ERROR_ACCESS_DENIED && last_err != ERROR_LOCK_VIOLATION) {
            break;
        }
        Sleep(50);
    }
    if (!moved) {
        DeleteFileW(tmp.c_str());
        throw std::runtime_error("cannot publish wav output (win32=" + std::to_string(last_err) + ")");
    }
}

static json build_fingerprint(const json & trusted) {
    try {
        hipDeviceProp_t prop{};
        const auto rc = hipGetDeviceProperties(&prop, 0);
        if (rc != hipSuccess) return {{"available", false}, {"reason", "hipGetDeviceProperties failed"}};
        const std::string arch = prop.gcnArchName;
        if (arch.rfind("gfx1030", 0) != 0)
            return {{"available", false}, {"reason", "architecture mismatch: " + arch}};
        const uint32_t abi = audiocpp_abi_version();
        const char * ver = audiocpp_build_version();
        const auto exe = current_exe_path();
        std::string exe_sha;
        if (!exe.empty()) {
            std::error_code ec;
            const fs::path exe_path = fs::u8path(exe);
            if (fs::is_regular_file(exe_path, ec) && !ec) exe_sha = sha256_file(exe_path);
        }
        json fp = {
            {"available", true},
            {"backend", "hip"},
            {"architecture", "gfx1030"},
            {"device", 0},
            {"device_name", std::string(prop.name)},
            {"audiocpp_abi", uint32_t(abi)},
            {"audiocpp_version", ver ? std::string(ver) : std::string()},
            {"worker_sha256", exe_sha}
        };
        if (trusted.is_object() && trusted.contains("worker_sha256") && trusted.at("worker_sha256").is_string()) {
            fp["trusted_match"] = (trusted.at("worker_sha256").get<std::string>() == exe_sha);
        }
        return fp;
    } catch (const std::exception & e) {
        return {{"available", false}, {"reason", std::string("fingerprint error: ") + e.what()}};
    }
}

static void unload_locked() {
    {
        std::lock_guard<std::mutex> sl(session_mu);
        if (g_active_session) {
            audiocpp_session_free(g_active_session);
            g_active_session = nullptr;
        }
    }
    if (g_model) {
        audiocpp_model_free(g_model);
        g_model = nullptr;
    }
    g_profile = nullptr;
    g_model_identity = nullptr;
    g_family.clear();
    g_task.clear();
}

static void handle_load_model(const std::string & id, const json & params) {
    try {
    if (g_busy.load()) { emit_fail(id, "busy", "worker is busy"); return; }
    if (g_task_thread.joinable()) g_task_thread.join();
    if (!params.is_object() || !params.contains("profile") || !params.at("profile").is_object()) {
        emit_fail(id, "invalid_argument", "load_model requires profile object");
        return;
    }
    const json p = params.at("profile");
    const std::string kind = p.value("kind", std::string());
    if (kind != "audio" && kind != "speech" && kind != "stt") {
        emit_fail(id, "invalid_argument", "audio worker requires kind audio, speech, or stt");
        return;
    }
    const std::string req_backend = p.value("backend", std::string("hip"));
    if (req_backend != "cpu" && req_backend != "hip") {
        emit_fail(id, "backend_mismatch", "backend must be cpu or hip");
        return;
    }
    if (req_backend == "hip" &&
        (p.value("architecture", std::string()) != "gfx1030" || p.value("device", -1) != 0)) {
        emit_fail(id, "backend_mismatch", "HIP profile must specify gfx1030 device 0");
        return;
    }
    const int req_threads = std::max(1, p.value("threads", 4));
    const std::string model_path = p.value("model_path", std::string());
    if (model_path.empty() || !fs::u8path(model_path).is_absolute() || !fs::is_regular_file(fs::u8path(model_path))) {
        emit_fail(id, "invalid_path", "model_path must be an existing absolute file");
        return;
    }
    const std::string family = p.value("family", std::string());
    const std::string default_task = (kind == "stt") ? std::string("asr") : (kind == "speech" ? std::string("tts") : std::string("gen"));
    const std::string task = p.value("task", default_task);

    std::lock_guard<std::mutex> lk(state_mu);
    if (!g_registry) {
        audiocpp_status st = audiocpp_registry_create(nullptr, &g_registry);
        if (st != AUDIOCPP_OK || !g_registry) {
            emit_fail(id, "registry_failed", std::string("audiocpp_registry_create failed: ") + audiocpp_last_error());
            return;
        }
    }
    const json io_before = process_io_and_mem_sample();
    const json mem_before = (req_backend == "hip") ? hip_memory_sample() : json{{"ok", false}, {"backend", "cpu"}};
    emit_progress_unlocked(id, "loading", 0, 1);

    audiocpp_model_config cfg{};
    cfg.family_hint = family.empty() ? nullptr : family.c_str();
    audiocpp_model * model = nullptr;
    const audiocpp_status st = audiocpp_model_load(g_registry, model_path.c_str(), &cfg, nullptr, &model);
    if (st != AUDIOCPP_OK || !model) {
        emit_fail(id, "load_failed", std::string("audiocpp_model_load failed: ") + audiocpp_last_error());
        return;
    }
    struct model_guard {
        audiocpp_model * m = nullptr;
        ~model_guard() { if (m) audiocpp_model_free(m); }
    } new_model_guard{model};

    const char * resolved_family = audiocpp_model_family(model);
    const std::string new_family = resolved_family ? std::string(resolved_family) : family;
    const json voices = known_voices_for_model(new_family, model_path);
    const std::string model_sha = sha256_file(fs::u8path(model_path));
    json new_identity = {
        {"model_path", model_path},
        {"model_sha256", model_sha},
        {"family", new_family},
        {"task", task},
        {"backend", req_backend},
        {"threads", req_threads},
        {"supports_offline", audiocpp_model_supports(model, task.c_str(), "offline") != 0},
        {"voices", voices},
        {"supports_blending", new_family == "kokoro_tts"}
    };

    // Only unload the previous model and swap state after loading and hashing succeed.
    unload_locked();
    g_model = new_model_guard.m;
    new_model_guard.m = nullptr;
    g_profile = p;
    g_family = new_family;
    g_task = task;
    g_backend = req_backend;
    g_threads = req_threads;
    g_model_identity = std::move(new_identity);
    g_stage = "idle";
    const json io_after = process_io_and_mem_sample();
    const json mem_after = (req_backend == "hip") ? hip_memory_sample() : json{{"ok", false}, {"backend", "cpu"}};
    emit_result(id, true, json::array(), {
        {"profile_id", p.value("id", std::string())},
        {"family", g_family},
        {"task", g_task},
        {"backend", g_backend},
        {"threads", g_threads},
        {"voices", voices},
        {"supports_blending", g_family == "kokoro_tts"},
        {"hip_memory_before_load", mem_before},
        {"hip_memory_after_load", mem_after},
        {"process_io_before_load", io_before},
        {"process_io_after_load", io_after},
        {"model_identity", g_model_identity}
    });
    } catch (const std::exception & e) {
        {
            std::lock_guard<std::mutex> lk(state_mu);
            g_stage = "idle";
        }
        emit_fail(id, "load_exception", e.what());
    }
}

static void run_generate(const std::string & id, const std::string & cmd, const json & params) {
    struct busy_guard {
        ~busy_guard() {
            g_busy = false;
            std::lock_guard<std::mutex> l(state_mu);
            g_stage = "idle";
            g_job_id.clear();
        }
    } guard;

    try {
        audiocpp_model * model = nullptr;
        std::string task, family, backend_use;
        int threads_use = 4;
        json profile;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            if (!g_model) throw std::runtime_error("no audio model loaded");
            model = g_model;
            task = g_task;
            family = g_family;
            backend_use = g_backend;
            threads_use = g_threads;
            profile = g_profile;
        }
        if (cmd == "generate_speech") task = "tts";
        const std::string text = params.contains("text") && params.at("text").is_string()
                ? params.at("text").get<std::string>()
                : params.value("prompt", std::string());
        if (text.empty() || text.find_first_not_of(" \t\r\n") == std::string::npos)
            throw std::runtime_error("prompt/text is required");

        const std::string output_root = params.value("output_root", std::string());
        if (output_root.empty() || !fs::u8path(output_root).is_absolute())
            throw std::runtime_error("absolute output_root is required");
        const fs::path out_dir = fs::u8path(output_root);
        fs::create_directories(out_dir);

        const std::string format = params.value("format", std::string("wav"));
        if (format != "wav") throw std::runtime_error("only wav output format is supported");

        double duration_s = 0.0;
        if (params.contains("duration") || params.contains("duration_seconds")) {
            const auto & dv = params.contains("duration") ? params.at("duration") : params.at("duration_seconds");
            if (!dv.is_number()) throw std::runtime_error("duration must be a number");
            duration_s = dv.get<double>();
            if (!std::isfinite(duration_s) || duration_s <= 0.0)
                throw std::runtime_error("duration must be finite and > 0 seconds");
        }
        int64_t steps = 0;
        if (params.contains("steps")) {
            if (!params.at("steps").is_number_integer()) throw std::runtime_error("steps must be an integer");
            steps = params.at("steps").get<int64_t>();
            if (steps < 1 || steps > std::numeric_limits<int32_t>::max()) throw std::runtime_error("steps must be a positive 32-bit integer");
        }
        bool has_guidance = false;
        double guidance = 0.0;
        if (params.contains("guidance")) {
            if (!params.at("guidance").is_number()) throw std::runtime_error("guidance must be a number");
            guidance = params.at("guidance").get<double>();
            if (!std::isfinite(guidance) || guidance < 0.0)
                throw std::runtime_error("guidance must be finite and >= 0");
            has_guidance = true;
        }
        int64_t seed = 0;
        bool has_seed = false;
        if (params.contains("seed")) {
            if (params.at("seed").is_number_unsigned()) {
                const uint64_t u = params.at("seed").get<uint64_t>();
                if (u > uint64_t(std::numeric_limits<int64_t>::max()))
                    throw std::runtime_error("seed exceeds signed 64-bit max");
                seed = int64_t(u);
                has_seed = true;
            } else if (params.at("seed").is_number_integer()) {
                seed = params.at("seed").get<int64_t>();
                if (seed < 0) throw std::runtime_error("seed must be nonnegative");
                has_seed = true;
            } else {
                throw std::runtime_error("seed must be a nonnegative integer");
            }
        }
        if (!has_seed) {
            std::random_device rd;
            seed = int64_t((uint64_t(rd()) << 31) ^ uint64_t(rd())) & std::numeric_limits<int64_t>::max();
        }
        const std::string negative_prompt = params.value("negative_prompt", std::string());
        std::string speaker = params.contains("voice_id") && params.at("voice_id").is_string()
                ? params.at("voice_id").get<std::string>()
                : (params.contains("speaker") && params.at("speaker").is_string()
                    ? params.at("speaker").get<std::string>()
                    : params.value("voice", std::string()));
        std::string language = params.value("language", std::string());
        if (family == "kokoro_tts" && !speaker.empty()) {
            const std::string derived = kokoro_language_from_voice(speaker);
            if (!derived.empty()) language = derived;
        }
        const std::string instruct = params.value("instruct", std::string());

        const json mem_before = (backend_use == "hip") ? hip_memory_sample() : json{{"ok", false}, {"backend", "cpu"}};
        const json io_before = process_io_and_mem_sample();
        const auto t0 = std::chrono::steady_clock::now();

        emit_progress(id, "loading", 0, 1);
        if (g_cancelled.load()) throw std::runtime_error("cancelled");

        audiocpp_backend_config bcfg{};
        bcfg.backend = backend_use.c_str();
        bcfg.device = 0;
        bcfg.threads = threads_use;

        audiocpp_session * session = nullptr;
        audiocpp_status st = audiocpp_session_create(model, task.c_str(), "offline", &bcfg, nullptr, &session);
        if (st != AUDIOCPP_OK || !session)
            throw std::runtime_error(std::string("audiocpp_session_create failed: ") + audiocpp_last_error());
        {
            std::lock_guard<std::mutex> sl(session_mu);
            g_active_session = session;
        }
        struct session_guard {
            ~session_guard() {
                std::lock_guard<std::mutex> sl(session_mu);
                if (g_active_session) {
                    audiocpp_session_free(g_active_session);
                    g_active_session = nullptr;
                }
            }
        } sg;

        const char * resolved_backend = nullptr;
        int resolved_device = -1;
        const char * resolved_dev_name = nullptr;
        audiocpp_session_backend(session, &resolved_backend, &resolved_device, &resolved_dev_name, nullptr);

        audiocpp_request * req = audiocpp_request_create();
        if (!req) throw std::runtime_error("audiocpp_request_create failed");
        struct req_guard {
            audiocpp_request * r;
            ~req_guard() { audiocpp_request_free(r); }
        } rg{req};

        const auto declared = model_request_options(model);
        st = audiocpp_request_set_text(req, text.c_str(), language.empty() ? nullptr : language.c_str());
        if (st != AUDIOCPP_OK) throw std::runtime_error(std::string("set_text failed: ") + audiocpp_last_error());
        if (declared.count("prompt")) audiocpp_request_set_option(req, "prompt", text.c_str());
        if (!negative_prompt.empty() && declared.count("negative_prompt"))
            audiocpp_request_set_option(req, "negative_prompt", negative_prompt.c_str());
        if (duration_s > 0.0) {
            std::ostringstream ds; ds << std::fixed << std::setprecision(3) << duration_s;
            if (declared.count("duration_sec")) audiocpp_request_set_option(req, "duration_sec", ds.str().c_str());
            else if (declared.count("duration_seconds")) audiocpp_request_set_option(req, "duration_seconds", ds.str().c_str());
            else if (declared.count("target_duration_seconds")) audiocpp_request_set_option(req, "target_duration_seconds", ds.str().c_str());
        }
        if (steps > 0 && declared.count("num_inference_steps"))
            audiocpp_request_set_option(req, "num_inference_steps", std::to_string(steps).c_str());
        if (has_guidance && declared.count("guidance_scale")) {
            std::ostringstream gs; gs << std::fixed << std::setprecision(3) << guidance;
            audiocpp_request_set_option(req, "guidance_scale", gs.str().c_str());
        }
        if (declared.count("seed"))
            audiocpp_request_set_option(req, "seed", std::to_string(seed).c_str());
        if (!speaker.empty()) {
            audiocpp_request_set_voice_id(req, speaker.c_str());
            if (declared.count("voice_id"))
                audiocpp_request_set_option(req, "voice_id", speaker.c_str());
            if (declared.count("speaker"))
                audiocpp_request_set_option(req, "speaker", speaker.c_str());
        }
        if (!instruct.empty())
            audiocpp_request_set_option(req, "instruct", instruct.c_str());

        if (g_cancelled.load()) throw std::runtime_error("cancelled");
        emit_progress(id, "sampling", 0, 1);

        audiocpp_result * res = nullptr;
        st = audiocpp_session_run(session, req, &res);
        if (st == AUDIOCPP_ERR_CANCELLED || g_cancelled.load()) {
            if (res) audiocpp_result_free(res);
            emit_fail(id, "cancelled", "cancelled");
            return;
        }
        if (st != AUDIOCPP_OK || !res)
            throw std::runtime_error(std::string("audiocpp_session_run failed: ") + audiocpp_last_error());
        struct res_guard {
            audiocpp_result * r;
            ~res_guard() { audiocpp_result_free(r); }
        } resg{res};

        const float * samples = nullptr;
        size_t frames = 0;
        int sample_rate = 0, channels = 0;
        st = audiocpp_result_audio(res, &samples, &frames, &sample_rate, &channels);
        if (st != AUDIOCPP_OK || !samples || frames == 0)
            throw std::runtime_error(std::string("audiocpp_result_audio failed: ") + audiocpp_last_error());

        emit_progress(id, "writing", 1, 1);
        const std::string fname = id + "-" + std::to_string(seed) + ".wav";
        const fs::path out_path = out_dir / fname;
        if (!beneath(out_path, out_dir)) throw std::runtime_error("output path escaped output_root");

        double rms = 0.0;
        float peak = 0.0f;
        uint64_t clipped = 0;
        write_wav_pcm16(out_path, samples, frames, sample_rate, channels, rms, peak, clipped);

        const double gen_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double audio_dur_s = double(frames) / double(sample_rate);
        const std::string out_sha = sha256_file(out_path);
        const json mem_after = (backend_use == "hip") ? hip_memory_sample() : json{{"ok", false}, {"backend", "cpu"}};
        const json io_after = process_io_and_mem_sample();

        json artifact = {
            {"path", out_path.u8string()},
            {"mime", "audio/wav"},
            {"sha256", out_sha},
            {"sample_rate", sample_rate},
            {"channels", channels},
            {"frames", uint64_t(frames)},
            {"duration_seconds", audio_dur_s},
            {"rms_norm", rms},
            {"peak", double(peak)},
            {"clipped_samples", clipped},
            {"non_silent", rms > 1e-4},
            {"seed", seed},
            {"settings", {
                {"family", family},
                {"task", task},
                {"backend", resolved_backend ? std::string(resolved_backend) : std::string("hip")},
                {"device", resolved_device},
                {"device_name", resolved_dev_name ? std::string(resolved_dev_name) : std::string()},
                {"steps", steps},
                {"duration_seconds", duration_s > 0.0 ? duration_s : audio_dur_s},
                {"guidance", has_guidance ? guidance : -1.0},
                {"speaker", speaker},
                {"voice_id", speaker},
                {"language", language},
                {"seed", seed},
                {"threads", threads_use}
            }}
        };
        json metrics = {
            {"generate_seconds", gen_s},
            {"audio_duration_seconds", audio_dur_s},
            {"hip_memory_before_generate", mem_before},
            {"hip_memory_after_generate", mem_after},
            {"process_io_before_generate", io_before},
            {"process_io_after_generate", io_after},
            {"backend_resolved", resolved_backend ? std::string(resolved_backend) : backend_use},
            {"device_resolved", resolved_device},
            {"threads", threads_use},
            {"voice_id", speaker},
            {"language", language},
            {"family", family},
            {"task", task}
        };
        {
            std::lock_guard<std::mutex> l(state_mu);
            g_stage = "idle";
            g_job_id.clear();
        }
        g_busy = false;
        emit_result(id, true, json::array({artifact}), metrics);
    } catch (const std::exception & e) {
        const std::string msg = e.what();
        {
            std::lock_guard<std::mutex> l(state_mu);
            g_stage = "idle";
            g_job_id.clear();
        }
        g_busy = false;
        emit_fail(id, msg == "cancelled" ? "cancelled" : "runtime_error", msg);
    }
}

static void run_transcribe(const std::string & id, const json & params) {
    try {
        audiocpp_model * model = nullptr;
        std::string task, family, backend_use;
        int threads_use = 4;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            if (!g_model) throw std::runtime_error("no audio model loaded");
            model = g_model;
            task = "asr";
            family = g_family;
            backend_use = g_backend;
            threads_use = g_threads;
        }
        const std::string wav_path = params.value("audio_path", std::string());
        if (wav_path.empty() || !fs::u8path(wav_path).is_absolute() || !fs::is_regular_file(fs::u8path(wav_path)))
            throw std::runtime_error("audio_path must be an existing absolute WAV file");
        std::string language = params.value("language", std::string());
        if (language.empty() && family == "crisperwhisper") language = "en";

        const json io_before = process_io_and_mem_sample();
        const auto t0 = std::chrono::steady_clock::now();
        if (g_cancelled.load()) throw std::runtime_error("cancelled");
        std::vector<float> samples;
        size_t frames = 0; int sr = 0, ch = 0;
        read_wav_pcm_float(fs::u8path(wav_path), samples, frames, sr, ch);
        if (frames == 0 || sr <= 0) throw std::runtime_error("empty input wav");
        const double audio_dur_s = double(frames) / double(sr);

        if (g_cancelled.load()) throw std::runtime_error("cancelled");
        emit_progress(id, "loading", 0, 1);
        audiocpp_backend_config bcfg{};
        bcfg.backend = backend_use.c_str();
        bcfg.device = 0;
        bcfg.threads = threads_use;
        audiocpp_session * session = nullptr;
        audiocpp_status st = audiocpp_session_create(model, task.c_str(), "offline", &bcfg, nullptr, &session);
        if (st != AUDIOCPP_OK || !session)
            throw std::runtime_error(std::string("audiocpp_session_create (asr) failed: ") + audiocpp_last_error());
        {
            std::lock_guard<std::mutex> sl(session_mu);
            g_active_session = session;
        }
        std::string text;
        std::string lang_out = language;
        std::string resolved_backend_str = backend_use;
        int resolved_device = -1;
        bool cancelled = false;
        double gen_s = 0.0;
        {
            struct session_guard {
                ~session_guard() {
                    std::lock_guard<std::mutex> sl(session_mu);
                    if (g_active_session) { audiocpp_session_free(g_active_session); g_active_session = nullptr; }
                }
            } sg;
            const char * resolved_backend = nullptr;
            audiocpp_session_backend(session, &resolved_backend, &resolved_device, nullptr, nullptr);
            if (resolved_backend) resolved_backend_str = resolved_backend;

            audiocpp_request * req = audiocpp_request_create();
            if (!req) throw std::runtime_error("audiocpp_request_create failed");
            struct req_guard { audiocpp_request * r; ~req_guard() { audiocpp_request_free(r); } } rg{req};
            st = audiocpp_request_set_audio(req, samples.data(), frames, sr, ch);
            if (st != AUDIOCPP_OK) throw std::runtime_error(std::string("set_audio failed: ") + audiocpp_last_error());
            if (!language.empty()) audiocpp_request_set_option(req, "language", language.c_str());

            if (g_cancelled.load()) {
                cancelled = true;
            } else {
                emit_progress(id, "transcribing", 0, 1);
                audiocpp_result * res = nullptr;
                st = audiocpp_session_run(session, req, &res);
                if (st == AUDIOCPP_ERR_CANCELLED || g_cancelled.load()) {
                    if (res) audiocpp_result_free(res);
                    cancelled = true;
                } else {
                    if (st != AUDIOCPP_OK || !res)
                        throw std::runtime_error(std::string("audiocpp_session_run (asr) failed: ") + audiocpp_last_error());
                    struct res_guard { audiocpp_result * r; ~res_guard() { audiocpp_result_free(r); } } resg{res};
                    const char * out_text = nullptr; const char * out_lang = nullptr;
                    st = audiocpp_result_text(res, &out_text, &out_lang);
                    if (st == AUDIOCPP_OK && out_text) text = out_text;
                    if (st == AUDIOCPP_OK && out_lang) lang_out = out_lang;
                    gen_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                }
            }
        }
        const json io_after = process_io_and_mem_sample();
        {
            std::lock_guard<std::mutex> l(state_mu);
            g_stage = "idle";
            g_job_id.clear();
        }
        g_busy = false;
        if (cancelled) {
            emit_fail(id, "cancelled", "cancelled");
            return;
        }
        emit_result(id, true, json::array(), {
            {"text", text},
            {"language", lang_out},
            {"audio_duration_seconds", audio_dur_s},
            {"generate_seconds", gen_s},
            {"backend_resolved", resolved_backend_str},
            {"device_resolved", resolved_device},
            {"threads", threads_use},
            {"family", family},
            {"task", task},
            {"process_io_before_generate", io_before},
            {"process_io_after_generate", io_after}
        });
    } catch (const std::exception & e) {
        const std::string msg = e.what();
        {
            std::lock_guard<std::mutex> l(state_mu);
            g_stage = "idle";
            g_job_id.clear();
        }
        g_busy = false;
        emit_fail(id, msg == "cancelled" ? "cancelled" : "runtime_error", msg);
    }
}

int main() {
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
    audiocpp_log_set(audio_log_cb, nullptr);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        json msg;
        try {
            msg = json::parse(line);
        } catch (const std::exception & e) {
            emit_fail("", "bad_json", e.what());
            continue;
        }
        if (!msg.is_object() ||
            !msg.contains("protocol") || !msg.at("protocol").is_number_integer() || msg.at("protocol").get<int64_t>() != 1 ||
            !msg.contains("id") || !msg.at("id").is_string() ||
            !msg.contains("command") || !msg.at("command").is_string()) {
            const std::string fallback_id = (msg.is_object() && msg.contains("id") && msg.at("id").is_string())
                ? msg.at("id").get<std::string>() : std::string();
            emit_fail(fallback_id, "bad_frame", "protocol 1, string id, and string command required");
            continue;
        }
        const std::string id = msg.at("id").get<std::string>();
        const std::string cmd = msg.at("command").get<std::string>();
        if (msg.contains("params") && !msg.at("params").is_object()) {
            emit_fail(id, "bad_frame", "params must be an object");
            continue;
        }
        const json params = msg.contains("params") ? msg.at("params") : json::object();

        try {
        if (cmd == "health") {
            const json trusted = (params.contains("trusted") && params.at("trusted").is_object())
                ? params.at("trusted") : json::object();
            const json fp = build_fingerprint(trusted);
            emit_result(id, true, json::array(), {
                {"backend", "hip"},
                {"architecture", "gfx1030"},
                {"device", 0},
                {"worker", "rdna2-audio-worker"},
                {"audiocpp_abi", uint32_t(audiocpp_abi_version())},
                {"audiocpp_version", audiocpp_build_version() ? std::string(audiocpp_build_version()) : std::string()},
                {"fingerprint", fp},
                {"hip_memory", hip_memory_sample()}
            });
        } else if (cmd == "status") {
            std::lock_guard<std::mutex> lk(state_mu);
            emit_result(id, true, json::array(), {
                {"resident", g_model != nullptr},
                {"stage", g_stage},
                {"current_job", g_job_id.empty() ? json(nullptr) : json(g_job_id)},
                {"profile", g_profile},
                {"model_identity", g_model_identity},
                {"hip_memory", hip_memory_sample()},
                {"process_io_mem", process_io_and_mem_sample()}
            });
        } else if (cmd == "load_model") {
            handle_load_model(id, params);
        } else if (cmd == "unload_model") {
            if (g_busy.load()) { emit_fail(id, "busy", "cannot unload while generating"); continue; }
            if (g_task_thread.joinable()) g_task_thread.join();
            std::lock_guard<std::mutex> lk(state_mu);
            unload_locked();
            emit_result(id, true, json::array(), {{"hip_memory", hip_memory_sample()}, {"resident", false}});
        } else if (cmd == "generate_audio" || cmd == "generate_speech") {
            if (g_busy.exchange(true)) { emit_fail(id, "busy", "another audio job is active"); continue; }
            if (g_task_thread.joinable()) g_task_thread.join();
            g_cancelled = false;
            {
                std::lock_guard<std::mutex> lk(state_mu);
                g_job_id = id;
                g_stage = "loading";
            }
            g_task_thread = std::thread([id, cmd, params] { run_generate(id, cmd, params); });
        } else if (cmd == "transcribe") {
            if (g_busy.exchange(true)) { emit_fail(id, "busy", "another audio job is active"); continue; }
            if (g_task_thread.joinable()) g_task_thread.join();
            g_cancelled = false;
            {
                std::lock_guard<std::mutex> lk(state_mu);
                g_job_id = id;
                g_stage = "loading";
            }
            g_task_thread = std::thread([id, params] { run_transcribe(id, params); });
        } else if (cmd == "cancel") {
            g_cancelled = true;
            {
                std::lock_guard<std::mutex> sl(session_mu);
                if (g_active_session) audiocpp_cancel_session(g_active_session);
            }
            emit_result(id, true, json::array(), {{"cancelled", true}});
        } else if (cmd == "shutdown") {
            g_cancelled = true;
            {
                std::lock_guard<std::mutex> sl(session_mu);
                if (g_active_session) audiocpp_cancel_session(g_active_session);
            }
            if (g_task_thread.joinable()) g_task_thread.join();
            {
                std::lock_guard<std::mutex> lk(state_mu);
                unload_locked();
                if (g_registry) {
                    audiocpp_registry_free(g_registry);
                    g_registry = nullptr;
                }
            }
            emit_result(id, true, json::array(), {{"shutdown", true}});
            return 0;
        } else {
            emit_fail(id, "unknown_command", "unsupported command: " + cmd);
        }
        } catch (const std::exception & e) {
            emit_fail(id, "runtime_error", e.what());
        } catch (...) {
            emit_fail(id, "runtime_error", "unknown command error");
        }
    }
    if (g_task_thread.joinable()) g_task_thread.join();
    std::lock_guard<std::mutex> lk(state_mu);
    unload_locked();
    if (g_registry) {
        audiocpp_registry_free(g_registry);
        g_registry = nullptr;
    }
    return 0;
}
