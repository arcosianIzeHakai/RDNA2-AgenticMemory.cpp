#pragma once
// Built-in WAV PCM16/F32 reader, writer, mono downmixer, 16 kHz resampler,
// S2V duration aligner, and audiobook chapter assembler + bed mixer.
// Zero external ffmpeg dependency.

#include "rdna2_media_writer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace rdna2_audio {

struct FloatAudio {
    int sample_rate = 0;
    int channels = 0;
    // Interleaved [frame][channel] float samples in [-1, 1].
    std::vector<float> samples;

    size_t frames() const {
        return channels > 0 ? samples.size() / static_cast<size_t>(channels) : 0;
    }
    double duration_seconds() const {
        return sample_rate > 0 ? double(frames()) / double(sample_rate) : 0.0;
    }
};

inline uint16_t rd_u16(const uint8_t* p) {
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}
inline uint32_t rd_u32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

inline FloatAudio read_wav_f32(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("Cannot open WAV file: " + path);
    const auto sz = in.tellg();
    if (sz < 44 || uint64_t(sz) > UINT32_MAX) throw std::runtime_error("Invalid WAV file size");
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(buf.data()), sz)) throw std::runtime_error("Cannot read WAV file");
    if (std::memcmp(buf.data(), "RIFF", 4) != 0 || std::memcmp(buf.data() + 8, "WAVE", 4) != 0)
        throw std::runtime_error("File is not a RIFF WAVE container");

    uint16_t fmt = 0, ch = 0, bits = 0;
    uint32_t sr = 0;
    bool have_fmt = false, have_data = false;
    const uint8_t* data_ptr = nullptr;
    uint32_t data_len = 0;
    size_t off = 12;
    while (off + 8 <= buf.size()) {
        const uint8_t* hdr = buf.data() + off;
        const uint32_t chunk_sz = rd_u32(hdr + 4);
        off += 8;
        if (off + chunk_sz > buf.size()) throw std::runtime_error("Truncated WAV chunk");
        if (std::memcmp(hdr, "fmt ", 4) == 0) {
            if (chunk_sz < 16) throw std::runtime_error("Invalid WAV fmt chunk");
            fmt = rd_u16(buf.data() + off);
            ch = rd_u16(buf.data() + off + 2);
            sr = rd_u32(buf.data() + off + 4);
            bits = rd_u16(buf.data() + off + 14);
            have_fmt = true;
        } else if (std::memcmp(hdr, "data", 4) == 0) {
            data_ptr = buf.data() + off;
            data_len = chunk_sz;
            have_data = true;
        }
        off += chunk_sz + (chunk_sz & 1u);
    }
    if (!have_fmt || !have_data || ch < 1 || ch > 32767 || sr < 1)
        throw std::runtime_error("Unsupported or incomplete WAV format");

    FloatAudio out;
    out.sample_rate = static_cast<int>(sr);
    out.channels = static_cast<int>(ch);
    if (fmt == 1 && bits == 16) {
        const size_t n = data_len / 2;
        if (n % ch != 0) throw std::runtime_error("Unaligned PCM16 WAV sample count");
        out.samples.resize(n);
        for (size_t i = 0; i < n; ++i) {
            int16_t s = 0;
            std::memcpy(&s, data_ptr + i * 2, 2);
            out.samples[i] = float(s) / 32768.0f;
        }
    } else if (fmt == 3 && bits == 32) {
        const size_t n = data_len / 4;
        if (n % ch != 0) throw std::runtime_error("Unaligned F32 WAV sample count");
        out.samples.resize(n);
        for (size_t i = 0; i < n; ++i) {
            float v = 0.0f;
            std::memcpy(&v, data_ptr + i * 4, 4);
            if (!std::isfinite(v)) v = 0.0f;
            out.samples[i] = std::max(-1.0f, std::min(1.0f, v));
        }
    } else {
        throw std::runtime_error("Only PCM16 and IEEE F32 WAV formats are supported");
    }
    return out;
}

inline void write_wav_pcm16(const std::string& path, const rdna2_writer::Pcm16Audio& pcm) {
    if (pcm.sample_rate <= 0 || pcm.channels < 1 || pcm.channels > 32767)
        throw std::runtime_error("Invalid PCM16 WAV parameters");
    if (pcm.samples.size() % static_cast<size_t>(pcm.channels) != 0)
        throw std::runtime_error("Unaligned PCM16 sample count");
    const uint64_t data_bytes_u64 = uint64_t(pcm.samples.size()) * 2ull;
    if (data_bytes_u64 > (UINT32_MAX - 64))
        throw std::runtime_error("WAV exceeds 4 GiB RIFF limit");
    const uint32_t data_bytes = static_cast<uint32_t>(data_bytes_u64);
    const uint16_t block_align = static_cast<uint16_t>(pcm.channels * 2);
    const uint64_t byte_rate_u64 = uint64_t(pcm.sample_rate) * uint64_t(block_align);
    if (byte_rate_u64 > UINT32_MAX)
        throw std::runtime_error("WAV byte_rate exceeds 4 GiB RIFF limit");
    const uint32_t byte_rate = static_cast<uint32_t>(byte_rate_u64);
    std::ofstream o(path, std::ios::binary | std::ios::trunc);
    if (!o) throw std::runtime_error("Cannot open WAV for write: " + path);
    rdna2_writer::tag(o, "RIFF");
    rdna2_writer::write_u32(o, 36u + data_bytes);
    rdna2_writer::tag(o, "WAVE");
    rdna2_writer::tag(o, "fmt ");
    rdna2_writer::write_u32(o, 16u);
    rdna2_writer::write_u16(o, 1u); // PCM
    rdna2_writer::write_u16(o, static_cast<uint16_t>(pcm.channels));
    rdna2_writer::write_u32(o, static_cast<uint32_t>(pcm.sample_rate));
    rdna2_writer::write_u32(o, byte_rate);
    rdna2_writer::write_u16(o, block_align);
    rdna2_writer::write_u16(o, 16u);
    rdna2_writer::tag(o, "data");
    rdna2_writer::write_u32(o, data_bytes);
    if (data_bytes > 0)
        o.write(reinterpret_cast<const char*>(pcm.samples.data()), static_cast<std::streamsize>(data_bytes));
    o.close();
    if (!o) throw std::runtime_error("WAV write failed: " + path);
}

inline FloatAudio to_mono(const FloatAudio& in) {
    if (in.channels == 1) return in;
    FloatAudio out;
    out.sample_rate = in.sample_rate;
    out.channels = 1;
    const size_t n = in.frames();
    out.samples.resize(n, 0.0f);
    const float inv = 1.0f / float(in.channels);
    for (size_t i = 0; i < n; ++i) {
        float acc = 0.0f;
        for (int c = 0; c < in.channels; ++c) acc += in.samples[i * size_t(in.channels) + size_t(c)];
        out.samples[i] = std::max(-1.0f, std::min(1.0f, acc * inv));
    }
    return out;
}

inline FloatAudio resample_linear(const FloatAudio& in, int target_rate) {
    if (target_rate <= 0) throw std::runtime_error("Invalid target sample rate");
    if (in.sample_rate == target_rate || in.frames() == 0) return in;
    const size_t in_frames = in.frames();
    const size_t out_frames = std::max<size_t>(1, static_cast<size_t>(std::llround(double(in_frames) * double(target_rate) / double(in.sample_rate))));
    FloatAudio out;
    out.sample_rate = target_rate;
    out.channels = in.channels;
    out.samples.resize(out_frames * size_t(in.channels), 0.0f);
    const double ratio = double(in.sample_rate) / double(target_rate);
    for (size_t i = 0; i < out_frames; ++i) {
        const double src = double(i) * ratio;
        const size_t idx = std::min(in_frames - 1, static_cast<size_t>(src));
        const size_t nxt = std::min(in_frames - 1, idx + 1);
        const float frac = static_cast<float>(src - double(idx));
        for (int c = 0; c < in.channels; ++c) {
            const float a = in.samples[idx * size_t(in.channels) + size_t(c)];
            const float b = in.samples[nxt * size_t(in.channels) + size_t(c)];
            out.samples[i * size_t(in.channels) + size_t(c)] = a + (b - a) * frac;
        }
    }
    return out;
}

// Wan 2.2 S2V normalization: mono 16 kHz, truncated if longer than video or
// padded with silence if shorter.
inline FloatAudio normalize_for_s2v(const FloatAudio& in, int video_frames, int fps = 16) {
    if (video_frames <= 0 || fps <= 0) throw std::runtime_error("Invalid S2V video length");
    FloatAudio out = resample_linear(to_mono(in), 16000);
    const size_t want_frames = std::max<size_t>(1, static_cast<size_t>(std::llround(double(video_frames) * 16000.0 / double(fps))));
    out.samples.resize(want_frames, 0.0f); // truncates if longer, zero-pads if shorter
    return out;
}

struct ChapterSegment {
    std::string title;
    FloatAudio audio;
    double gap_after_seconds = 0.0;
};

struct ChapterMarker {
    std::string title;
    double start_seconds = 0.0;
    double duration_seconds = 0.0;
};

struct AssembledChapter {
    FloatAudio audio;
    std::vector<ChapterMarker> markers;
    size_t clipped_samples = 0;
};

// Concatenates narration segments at target_rate with silence gaps and optional
// music/SFX bed mixed at bed_gain with clipping protection.
inline AssembledChapter assemble_audiobook_chapter(
        const std::vector<ChapterSegment>& segments,
        int target_rate,
        int target_channels = 1,
        const FloatAudio* bed = nullptr,
        float bed_gain = 0.15f) {
    if (segments.empty()) throw std::runtime_error("Audiobook chapter requires at least one segment");
    if (target_rate < 1000 || target_channels < 1 || target_channels > 2)
        throw std::runtime_error("Invalid audiobook output format");
    AssembledChapter result;
    result.audio.sample_rate = target_rate;
    result.audio.channels = target_channels;

    auto conform = [&](const FloatAudio& src) -> FloatAudio {
        FloatAudio r = resample_linear(src, target_rate);
        if (r.channels == target_channels) return r;
        if (target_channels == 1) return to_mono(r);
        // Mono -> stereo duplicate
        FloatAudio st;
        st.sample_rate = target_rate;
        st.channels = 2;
        const size_t n = r.frames();
        st.samples.resize(n * 2, 0.0f);
        for (size_t i = 0; i < n; ++i) {
            const float v = r.samples[i * size_t(r.channels)];
            st.samples[i * 2] = v;
            st.samples[i * 2 + 1] = v;
        }
        return st;
    };

    for (const auto& seg : segments) {
        FloatAudio conformed = conform(seg.audio);
        const double start_s = result.audio.duration_seconds();
        result.audio.samples.insert(result.audio.samples.end(), conformed.samples.begin(), conformed.samples.end());
        result.markers.push_back({seg.title, start_s, conformed.duration_seconds()});
        if (seg.gap_after_seconds > 0.0) {
            const size_t gap_frames = static_cast<size_t>(std::llround(seg.gap_after_seconds * double(target_rate)));
            result.audio.samples.resize(result.audio.samples.size() + gap_frames * size_t(target_channels), 0.0f);
        }
    }

    if (bed && bed->frames() > 0 && bed_gain > 0.0f) {
        FloatAudio b = conform(*bed);
        const size_t total_frames = result.audio.frames();
        const size_t bed_frames = b.frames();
        for (size_t i = 0; i < total_frames; ++i) {
            const size_t bi = i % bed_frames;
            for (int c = 0; c < target_channels; ++c) {
                const size_t idx = i * size_t(target_channels) + size_t(c);
                float mixed = result.audio.samples[idx] + b.samples[bi * size_t(target_channels) + size_t(c)] * bed_gain;
                if (!std::isfinite(mixed)) mixed = 0.0f;
                if (mixed > 1.0f) { mixed = 1.0f; ++result.clipped_samples; }
                else if (mixed < -1.0f) { mixed = -1.0f; ++result.clipped_samples; }
                result.audio.samples[idx] = mixed;
            }
        }
    }
    return result;
}

}  // namespace rdna2_audio
