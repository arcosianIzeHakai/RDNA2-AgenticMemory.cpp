#include "rdna2_media_writer.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <vector>

static bool check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        return false;
    }
    return true;
}

static uint32_t u32(const std::vector<char>& b, size_t off) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= uint32_t(uint8_t(b[off + i])) << (8 * i);
    return v;
}
static uint16_t u16(const std::vector<char>& b, size_t off) {
    return uint16_t(uint8_t(b[off])) | (uint16_t(uint8_t(b[off + 1])) << 8);
}

static bool load_file(const std::string& path, std::vector<char>& bytes) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const size_t size = size_t(in.tellg());
    in.seekg(0);
    bytes.resize(size);
    in.read(bytes.data(), std::streamsize(size));
    return bool(in);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: rdna2-media-writer-test <output-dir>\n";
        return 2;
    }
    const std::string base = argv[1];
    const int w = 16, h = 16, fps = 8;
    auto frame_rgb = [&](size_t i, uint8_t* out) {
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 3;
                out[o] = uint8_t((x * 15 + size_t(i) * 40) & 0xff);
                out[o + 1] = uint8_t((y * 15) & 0xff);
                out[o + 2] = uint8_t((x * 7 + y * 3 + size_t(i) * 11) & 0xff);
            }
    };

    // Video only.
    std::vector<char> b1;
    const std::string video_only = base + "/writer-video-only.avi";
    rdna2_writer::write_avi(video_only, w, h, fps, 3, frame_rgb, nullptr);
    if (!check(load_file(video_only, b1), "video-only file created")) return 1;
    if (!check(b1.size() > 100 && std::memcmp(b1.data(), "RIFF", 4) == 0 && std::memcmp(b1.data() + 8, "AVI ", 4) == 0,
              "video-only RIFF/AVI header")) return 1;
    bool streams1 = false, has_auds = false, has_avih = false;
    size_t video_chunks1 = 0;
    uint32_t total_frames1 = 0;
    std::function<bool(size_t, size_t)> walk1 = [&](size_t off, size_t end) {
        while (off + 8 <= end) {
            const uint32_t sz = u32(b1, off + 4);
            const size_t body = off + 8;
            if (body + sz > end) return false;
            const char* tag = b1.data() + off;
            if (std::memcmp(tag, "LIST", 4) == 0) {
                if (sz < 4 || !walk1(body + 4, body + sz)) return false;
            } else if (std::memcmp(tag, "avih", 4) == 0 && sz == 56) {
                has_avih = true;
                streams1 = u32(b1, body + 24) == 1;
                total_frames1 = u32(b1, body + 16);
            } else if (std::memcmp(tag, "auds", 4) == 0) {
                has_auds = true;
            } else if (std::memcmp(tag, "00db", 4) == 0) {
                ++video_chunks1;
            } else if (std::memcmp(tag, "01wb", 4) == 0) {
                has_auds = true;
            }
            off = body + sz + (sz & 1u);
        }
        return true;
    };
    if (!check(b1.size() >= 12 && walk1(12, b1.size()), "video-only RIFF walk")) return 1;
    if (!check(has_avih && streams1, "video-only single stream")) return 1;
    if (!check(!has_auds, "video-only has no audio stream")) return 1;
    if (!check(video_chunks1 == 3 && total_frames1 == 3, "video-only frame chunks")) return 1;

    // Video with interleaved PCM16 stereo audio.
    const int rate = 48000;
    const int channels = 2;
    const size_t audio_frames = 2000;
    std::vector<float> f32(audio_frames * size_t(channels));
    for (size_t i = 0; i < audio_frames; ++i) {
        f32[i * 2] = std::sin(2.0f * 3.14159265f * 440.0f * float(i) / float(rate)) * 0.5f;
        f32[i * 2 + 1] = std::sin(2.0f * 3.14159265f * 660.0f * float(i) / float(rate)) * 0.25f;
    }
    auto pcm = rdna2_writer::pcm16_from_f32(f32.data(), audio_frames, channels, rate);
    // Explicit clamping and non-finite handling for PCM16 conversion.
    const float edge[] = {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f,
                          std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity(),
                          -std::numeric_limits<float>::infinity()};
    const int16_t edge_expected[] = {-32767, -32767, 0, 32767, 32767, 0, 0, 0};
    auto edge_pcm = rdna2_writer::pcm16_from_f32(edge, sizeof(edge) / sizeof(edge[0]), 1, 48000);
    if (!check(edge_pcm.samples.size() == sizeof(edge_expected) / sizeof(edge_expected[0]), "PCM16 clamp sample count")) return 1;
    for (size_t i = 0; i < edge_pcm.samples.size(); ++i) {
        if (!check(edge_pcm.samples[i] == edge_expected[i], "PCM16 clamp/non-finite sample value")) return 1;
    }
    const std::string with_audio = base + "/writer-with-audio.avi";
    rdna2_writer::write_avi(with_audio, w, h, fps, 4, frame_rgb, &pcm);
    std::vector<char> b2;
    if (!check(load_file(with_audio, b2), "audio AVI created")) return 1;
    bool saw_auds = false, avih_ok = false, audio_strh_ok = false, audio_strf_ok = false;
    size_t video_chunks = 0, audio_chunks = 0, audio_bytes = 0;
    std::vector<int16_t> decoded;
    std::function<bool(size_t, size_t)> walk2 = [&](size_t off, size_t end) {
        while (off + 8 <= end) {
            const uint32_t sz = u32(b2, off + 4);
            const size_t body = off + 8;
            if (body + sz > end) return false;
            const char* tag = b2.data() + off;
            if (std::memcmp(tag, "LIST", 4) == 0) {
                if (sz < 4 || !walk2(body + 4, body + sz)) return false;
            } else if (std::memcmp(tag, "avih", 4) == 0 && sz == 56) {
                avih_ok = u32(b2, body + 16) == 4 && u32(b2, body + 24) == 2;
            } else if (std::memcmp(tag, "strh", 4) == 0 && sz == 56 && std::memcmp(b2.data() + body, "auds", 4) == 0) {
                saw_auds = true;
                const uint32_t scale = u32(b2, body + 20);
                const uint32_t rate_v = u32(b2, body + 24);
                const uint32_t length = u32(b2, body + 32);
                const uint32_t sample_size = u32(b2, body + 44);
                audio_strh_ok = scale == 4 && rate_v == 48000u * 4u && length == uint32_t(audio_frames) && sample_size == 4;
            } else if (std::memcmp(tag, "auds", 4) == 0) {
                saw_auds = true;
            } else if (std::memcmp(tag, "strf", 4) == 0 && sz == 18) {
                const uint16_t fmt = u16(b2, body);
                const uint16_t ch = u16(b2, body + 2);
                const uint32_t sr = u32(b2, body + 4);
                const uint32_t avg = u32(b2, body + 8);
                const uint16_t align = u16(b2, body + 12);
                const uint16_t bits = u16(b2, body + 14);
                audio_strf_ok = fmt == 1 && ch == 2 && sr == 48000 && avg == 48000 * 4 && align == 4 && bits == 16;
            } else if (std::memcmp(tag, "00db", 4) == 0) {
                ++video_chunks;
            } else if (std::memcmp(tag, "01wb", 4) == 0) {
                ++audio_chunks;
                audio_bytes += sz;
                const size_t samples = sz / sizeof(int16_t);
                const size_t old = decoded.size();
                decoded.resize(old + samples);
                std::memcpy(decoded.data() + old, b2.data() + body, samples * sizeof(int16_t));
            }
            off = body + sz + (sz & 1u);
        }
        return true;
    };
    if (!check(b2.size() >= 12 && walk2(12, b2.size()), "audio RIFF walk")) return 1;
    if (!check(avih_ok, "audio AVI avih frame/stream counts")) return 1;
    if (!check(saw_auds, "audio AVI has auds stream")) return 1;
    if (!check(audio_strh_ok, "audio AVI strh scale/rate/length/sample-size")) return 1;
    if (!check(audio_strf_ok, "audio AVI PCM16 WAVEFORMATEX")) return 1;
    if (!check(video_chunks == 4, "audio AVI has four video chunks")) return 1;
    if (!check(audio_chunks >= 1, "audio AVI has interleaved audio chunks")) return 1;
    if (!check(audio_bytes == audio_frames * channels * 2, "audio AVI total PCM bytes")) return 1;
    if (!check(decoded.size() == pcm.samples.size(), "audio AVI decoded sample count")) return 1;
    for (size_t i = 0; i < pcm.samples.size(); i += 257) {
        if (!check(decoded[i] == pcm.samples[i], "audio AVI PCM round-trip sample")) return 1;
    }
    std::cout << "PASS video-only=" << video_only << " with-audio=" << with_audio
              << " video_chunks=" << video_chunks << " audio_chunks=" << audio_chunks
              << " audio_bytes=" << audio_bytes << "\n";
    return 0;
}
