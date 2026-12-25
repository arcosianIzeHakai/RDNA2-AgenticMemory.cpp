#include "rdna2_audiobook.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;

static rdna2_audio::FloatAudio sine_wave(int rate, int ch, double sec, double hz, float amp) {
    rdna2_audio::FloatAudio a;
    a.sample_rate = rate;
    a.channels = ch;
    const size_t n = static_cast<size_t>(std::llround(double(rate) * sec));
    a.samples.resize(n * size_t(ch));
    const double pi = 3.14159265358979323846;
    for (size_t i = 0; i < n; ++i) {
        const float v = amp * float(std::sin(2.0 * pi * hz * double(i) / double(rate)));
        for (int c = 0; c < ch; ++c) a.samples[i * size_t(ch) + size_t(c)] = v;
    }
    return a;
}

static void expect(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

int main(int argc, char** argv) {
    const fs::path scratch = argc > 1 ? fs::u8path(argv[1]) : fs::temp_directory_path();
    fs::create_directories(scratch);
    const fs::path wav_path = scratch / "rdna2-audiobook-test.wav";

    // 1. S2V normalization: stereo 48 kHz -> mono 16 kHz, truncated/padded to 81 frames @ 16 fps
    auto stereo48 = sine_wave(48000, 2, 1.0, 440.0, 0.5f);
    auto s2v_pad = rdna2_audio::normalize_for_s2v(stereo48, 81, 16);
    expect(s2v_pad.sample_rate == 16000 && s2v_pad.channels == 1, "S2V must be 16 kHz mono");
    expect(s2v_pad.frames() == 81000, "S2V padded length must match 81/16 s @ 16 kHz");
    expect(std::fabs(s2v_pad.samples.back()) == 0.0f, "S2V tail must be silence-padded");

    auto stereo_long = sine_wave(48000, 2, 6.0, 440.0, 0.5f);
    auto s2v_trunc = rdna2_audio::normalize_for_s2v(stereo_long, 33, 16);
    expect(s2v_trunc.frames() == 33000, "S2V truncated length must match 33/16 s @ 16 kHz");

    // 2. Audiobook chapter assembly: 2 narration segments + gap + bed mix + clipping clamp
    rdna2_audio::ChapterSegment s1{"Intro", sine_wave(24000, 1, 0.5, 330.0, 0.4f), 0.25};
    rdna2_audio::ChapterSegment s2{"Body", sine_wave(44100, 2, 0.5, 660.0, 0.8f), 0.0};
    auto bed = sine_wave(48000, 2, 0.3, 110.0, 0.9f);
    auto chapter = rdna2_audio::assemble_audiobook_chapter({s1, s2}, 24000, 1, &bed, 0.4f);
    expect(chapter.audio.sample_rate == 24000 && chapter.audio.channels == 1, "chapter format mismatch");
    expect(chapter.markers.size() == 2, "chapter marker count mismatch");
    expect(std::fabs(chapter.markers[0].start_seconds - 0.0) < 1e-4, "marker 0 start mismatch");
    expect(std::fabs(chapter.markers[1].start_seconds - 0.75) < 1e-3, "marker 1 start mismatch");
    expect(std::fabs(chapter.audio.duration_seconds() - 1.25) < 1e-3, "chapter duration mismatch");
    expect(chapter.clipped_samples > 0, "expected clipping clamp to trigger on hot mix");

    // 3. WAV PCM16 round-trip
    auto pcm = rdna2_writer::pcm16_from_f32(chapter.audio.samples.data(), chapter.audio.frames(), chapter.audio.channels, chapter.audio.sample_rate);
    rdna2_audio::write_wav_pcm16(wav_path.u8string(), pcm);
    auto loaded = rdna2_audio::read_wav_f32(wav_path.u8string());
    expect(loaded.sample_rate == 24000 && loaded.channels == 1, "WAV round-trip header mismatch");
    expect(loaded.frames() == chapter.audio.frames(), "WAV round-trip frame count mismatch");
    double max_err = 0.0;
    for (size_t i = 0; i < loaded.samples.size(); ++i)
        max_err = std::max(max_err, std::fabs(double(loaded.samples[i]) - double(chapter.audio.samples[i])));
    expect(max_err < 1.5 / 32767.0, "WAV PCM16 round-trip error exceeded 1.5 LSB");

    // 4. AVI mux round-trip with S2V soundtrack
    const fs::path avi_path = scratch / "rdna2-s2v-mux-test.avi";
    auto s2v_pcm = rdna2_writer::pcm16_from_f32(s2v_pad.samples.data(), s2v_pad.frames(), 1, 16000);
    rdna2_writer::write_avi(avi_path.u8string(), 16, 16, 16, 81,
        [](size_t, uint8_t* rgb) { std::fill(rgb, rgb + 16 * 16 * 3, uint8_t(127)); }, &s2v_pcm);
    expect(fs::file_size(avi_path) > 81 * 16 * 16 * 3 + 81000 * 2, "AVI+S2V output too small");

    std::error_code ec;
    fs::remove(wav_path, ec);
    fs::remove(avi_path, ec);
    std::printf("PASS rdna2-audiobook-test (markers=%zu, duration=%.3fs, clipped=%zu, max_err=%.6f)\n",
        chapter.markers.size(), chapter.audio.duration_seconds(), chapter.clipped_samples, max_err);
    return 0;
}
