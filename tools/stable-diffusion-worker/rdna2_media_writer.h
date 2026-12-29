#pragma once
// Uncompressed RGB24 AVI writer with optional interleaved PCM16 audio.
// Frames are supplied as contiguous RGB24 [w,h]; audio samples are
// interleaved signed 16-bit little-endian PCM.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace rdna2_writer {

struct Pcm16Audio {
    int sample_rate = 0;
    int channels = 0;
    // Interleaved [sample][channel] signed 16-bit samples.
    std::vector<int16_t> samples;
};

inline void write_u32(std::ostream& o, uint32_t n) {
    for (int i = 0; i < 4; ++i) o.put(char(n >> (8 * i)));
}
inline void write_u16(std::ostream& o, uint16_t n) {
    o.put(char(n));
    o.put(char(n >> 8));
}
inline void tag(std::ostream& o, const char* s) { o.write(s, 4); }

inline Pcm16Audio pcm16_from_f32(const float* interleaved, size_t frames, int channels, int sample_rate) {
    Pcm16Audio result;
    result.sample_rate = sample_rate;
    result.channels = channels;
    result.samples.reserve(frames * static_cast<size_t>(channels));
    for (size_t i = 0; i < frames * static_cast<size_t>(channels); ++i) {
        float v = interleaved[i];
        if (!std::isfinite(v)) v = 0.f;
        v = std::max(-1.f, std::min(1.f, v));
        result.samples.push_back(static_cast<int16_t>(std::lrint(v * 32767.0f)));
    }
    return result;
}

inline void write_avi(const std::string& path,
                      int w, int h, int fps, size_t frame_count,
                      const std::function<void(size_t, uint8_t*)>& frame_rgb,
                      const Pcm16Audio* audio = nullptr) {
    if (w <= 0 || h <= 0 || fps <= 0 || frame_count == 0) throw std::runtime_error("Invalid AVI geometry");
    const bool has_audio = audio && audio->sample_rate > 0 && audio->channels > 0 && !audio->samples.empty();
    if (has_audio) {
        if (audio->channels > 32767) throw std::runtime_error("Too many audio channels for AVI");
        if (audio->samples.size() % static_cast<size_t>(audio->channels) != 0) throw std::runtime_error("Invalid audio sample count");
    }
    const uint32_t stride = (uint32_t(w) * 3 + 3) & ~3u;
    const uint32_t frame_bytes = stride * uint32_t(h);
    const uint32_t block_align = has_audio ? uint32_t(audio->channels) * 2 : 0;
    const uint64_t audio_frames = has_audio ? audio->samples.size() / size_t(audio->channels) : 0;
    std::ofstream o(path, std::ios::binary);
    if (!o) throw std::runtime_error("Cannot write video");
    auto pos = [&]() { return (uint32_t)o.tellp(); };
    auto patch = [&](uint32_t at, uint32_t n) {
        auto save = o.tellp();
        o.seekp(at);
        write_u32(o, n);
        o.seekp(save);
    };
    tag(o, "RIFF"); write_u32(o, 0); tag(o, "AVI ");
    tag(o, "LIST"); const uint32_t hdrl = pos(); write_u32(o, 0); tag(o, "hdrl");
    tag(o, "avih"); write_u32(o, 56);
    write_u32(o, 1000000u / uint32_t(fps));
    write_u32(o, frame_bytes * uint32_t(fps));
    write_u32(o, 0);
    write_u32(o, 0x10u | (has_audio ? 0x100u : 0u));
    write_u32(o, uint32_t(frame_count));
    write_u32(o, 0);
    write_u32(o, has_audio ? 2u : 1u);
    write_u32(o, frame_bytes);
    write_u32(o, uint32_t(w));
    write_u32(o, uint32_t(h));
    for (int i = 0; i < 4; ++i) write_u32(o, 0);

    tag(o, "LIST"); const uint32_t vstrl = pos(); write_u32(o, 0); tag(o, "strl");
    tag(o, "strh"); write_u32(o, 56);
    tag(o, "vids"); tag(o, "DIB "); write_u32(o, 0); write_u16(o, 0); write_u16(o, 0);
    write_u32(o, 0); write_u32(o, 1); write_u32(o, uint32_t(fps)); write_u32(o, 0);
    write_u32(o, uint32_t(frame_count)); write_u32(o, frame_bytes); write_u32(o, 0xffffffffu);
    write_u32(o, 0); write_u16(o, 0); write_u16(o, 0); write_u16(o, uint16_t(w)); write_u16(o, uint16_t(h));
    tag(o, "strf"); write_u32(o, 40); write_u32(o, 40);
    write_u32(o, uint32_t(w)); write_u32(o, uint32_t(h)); write_u16(o, 1); write_u16(o, 24);
    write_u32(o, 0); write_u32(o, frame_bytes); for (int i = 0; i < 4; ++i) write_u32(o, 0);
    patch(vstrl, pos() - vstrl - 4);

    if (has_audio) {
        const uint32_t block = uint32_t(audio->sample_rate) * block_align;
        const uint32_t max_chunk = uint32_t((audio_frames + frame_count - 1) / frame_count) * block_align;
        tag(o, "LIST"); const uint32_t astrl = pos(); write_u32(o, 0); tag(o, "strl");
        tag(o, "strh"); write_u32(o, 56);
        tag(o, "auds"); write_u32(o, 0); write_u32(o, 0); write_u16(o, 0); write_u16(o, 0);
        write_u32(o, 0); write_u32(o, block_align); write_u32(o, block); write_u32(o, 0);
        write_u32(o, uint32_t(audio_frames)); write_u32(o, max_chunk); write_u32(o, 0xffffffffu);
        write_u32(o, block_align); for (int i = 0; i < 4; ++i) write_u16(o, 0);
        tag(o, "strf"); write_u32(o, 18);
        write_u16(o, 1); write_u16(o, uint16_t(audio->channels)); write_u32(o, uint32_t(audio->sample_rate));
        write_u32(o, block); write_u16(o, uint16_t(block_align)); write_u16(o, 16); write_u16(o, 0);
        patch(astrl, pos() - astrl - 4);
    }
    patch(hdrl, pos() - hdrl - 4);

    tag(o, "LIST"); const uint32_t mv = pos(); write_u32(o, 0); tag(o, "movi");
    struct IndexEntry { const char* id; uint32_t flags; uint32_t offset; uint32_t size; };
    std::vector<IndexEntry> index;
    std::vector<char> row(stride, 0);
    const uint64_t audio_base = has_audio ? audio_frames / frame_count : 0;
    const uint64_t audio_extra = has_audio ? audio_frames % frame_count : 0;
    uint64_t audio_pos = 0;
    for (size_t i = 0; i < frame_count; ++i) {
        std::vector<uint8_t> rgb(size_t(w) * size_t(h) * 3);
        frame_rgb(i, rgb.data());
        index.push_back({"00db", 0x10u, pos() - (mv + 4), frame_bytes});
        tag(o, "00db"); write_u32(o, frame_bytes);
        for (int y = h - 1; y >= 0; --y) {
            for (int x = 0; x < w; ++x) {
                const uint8_t* q = rgb.data() + (size_t(y) * size_t(w) + size_t(x)) * 3;
                row[size_t(x) * 3] = char(q[2]);
                row[size_t(x) * 3 + 1] = char(q[1]);
                row[size_t(x) * 3 + 2] = char(q[0]);
            }
            o.write(row.data(), stride);
        }
        if (has_audio) {
            const uint64_t count = audio_base + (i + 1 == frame_count ? audio_extra : 0);
            if (count > 0) {
                const uint32_t bytes = uint32_t(count * block_align);
                index.push_back({"01wb", 0x10u, pos() - (mv + 4), bytes});
                tag(o, "01wb"); write_u32(o, bytes);
                o.write(reinterpret_cast<const char*>(audio->samples.data() + audio_pos * size_t(audio->channels)),
                        size_t(bytes));
                audio_pos += count;
                if (bytes & 1u) o.put(0);
            }
        }
    }
    patch(mv, pos() - mv - 4);
    tag(o, "idx1"); write_u32(o, uint32_t(index.size() * 16));
    for (const auto& e : index) {
        o.write(e.id, 4);
        write_u32(o, e.flags);
        write_u32(o, e.offset);
        write_u32(o, e.size);
    }
    patch(4, pos() - 8);
    o.close();
    if (!o) throw std::runtime_error("Video write failed");
}

}  // namespace rdna2_writer
