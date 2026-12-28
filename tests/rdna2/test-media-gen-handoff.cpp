#ifdef NDEBUG
#undef NDEBUG
#endif
#include "server-media-gen.h"
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <thread>
using namespace server_media_gen;
namespace fs = std::filesystem;
static void write_file(const fs::path & path, const std::string & text) {
    std::ofstream f(path,std::ios::binary); f << text; assert(f.good());
}
static std::string read_file(const fs::path & path) {
    std::ifstream f(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), {}};
}
static json wait_job(service & s, const std::string & id) {
    for (int i=0; i<1000; ++i) {
        auto job=s.status({{"job_id",id}}).at("job");
        auto state=job.at("state").get<std::string>();
        if (state=="completed" || state=="failed" || state=="cancelled") return job;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    throw std::runtime_error("media job timed out");
}
static std::string find_media_catalog() {
    std::vector<fs::path> starts = { fs::current_path() };
    const fs::path file_path(__FILE__);
    if (!file_path.empty()) starts.push_back(file_path.is_absolute() ? file_path.parent_path() : fs::current_path() / file_path.parent_path());
    for (auto base : starts) {
        for (int i = 0; i < 12 && !base.empty(); ++i) {
            const auto candidate = base / "packaging" / "windows" / "config" / "media-model-catalog.json";
            std::error_code ec;
            if (fs::is_regular_file(candidate, ec) && !ec) return fs::weakly_canonical(candidate).u8string();
            if (base == base.root_path()) break;
            base = base.parent_path();
        }
    }
    return {};
}
int main() {
    const auto catalog_path = find_media_catalog();
    assert(!catalog_path.empty());
#ifdef _WIN32
    _putenv_s("BEELLAMA_MEDIA_MODEL_CATALOG", catalog_path.c_str());
#else
    setenv("BEELLAMA_MEDIA_MODEL_CATALOG", catalog_path.c_str(), 1);
#endif
    const auto root=fs::absolute("media-handoff-test-"+std::to_string(
        std::chrono::high_resolution_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
#ifdef _WIN32
    _putenv_s("BEELLAMA_MEDIA_PROFILES_CONFIG","");
#else
    unsetenv("BEELLAMA_MEDIA_PROFILES_CONFIG");
#endif
    for (auto name : {"worker","diffusion","encoder","vae"}) write_file(root/name,name);
    json profile={{"id","image"},{"kind","image"},{"backend","hip"},{"architecture","gfx1030"},
        {"device",0},{"weight_format","q8"},{"diffusion_path",(root/"diffusion").u8string()},
        {"encoder_path",(root/"encoder").u8string()},{"vae_path",(root/"vae").u8string()},
        {"cache",{{"mode","disabled"},{"conditioning_cache_size",0}}}};
    write_file(root/"media-profiles.json",json{{"version",1},{"worker_path",(root/"worker").u8string()},
        {"output_root",(root/"out").u8string()},{"profiles",json::array({profile})}}.dump());
    std::atomic<int> parks{0}, restores{0}, runs{0};
    std::atomic<bool> fail{false}, started{false}, wait_cancel{false};
    // The fixture's SHA-256 is the digest of the three bytes "abc".
    service s([&](const std::string &, const json &, const json & args,
            const progress_fn & progress, const cancelled_fn & cancelled) -> json {
        assert(parks.load()==restores.load()+1); ++runs; started=true;
        progress({{"stage","sampling"}});
        while (wait_cancel && !cancelled()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        if (fail || cancelled()) return {{"ok",false},{"error","fixture failure"}};
        auto path=fs::u8path(args.at("output_root").get<std::string>())/"image.png";
        write_file(path,"abc");
        return {{"ok",true},{"artifacts",json::array({{{"path",path.u8string()},{"mime","image/png"},
            {"sha256","ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
            {"width",1},{"height",1},{"frames",1},{"seed",42},{"settings",json::object()}}})}};
    });
    s.set_lifecycle({[&](const json &,json & checkpoint,std::string &) {
        ++parks; checkpoint={{"durable",true}}; return true;
    },[&](const json & checkpoint,std::string &) {
        assert(checkpoint.at("durable")==true); ++restores; return true;
    }});
    const auto ws=root.u8string();
    assert(s.models(ws).at("profiles").at(0).at("valid")==true);
    assert(runs==0);
    json args={{"profile_id","image"},{"prompt","test"},{"seed",42},{"replay",true}};
    auto first=s.submit(ws,"image",args);
    assert(first.at("ok")==true);
    auto job=wait_job(s,first.at("job_id"));
    assert(job.at("state")=="completed" && parks==1 && restores==1 && runs==1);
    assert(s.artifact({{"job_id",first.at("job_id")}}).at("data_base64")=="YWJj");
    auto second=s.submit(ws,"image",args);
    assert(wait_job(s,second.at("job_id")).at("replayed")==true && runs==1);
    args.erase("seed"); args["replay"]=false; fail=true;
    auto third=s.submit(ws,"image",args);
    assert(wait_job(s,third.at("job_id")).at("state")=="failed" && restores==2);
    fail=false; wait_cancel=true; started=false;
    auto fourth=s.submit(ws,"image",args);
    for (int i=0; i<1000 && !started; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    assert(started);
    assert(s.cancel({{"job_id",fourth.at("job_id")}}).at("ok")==true);
    assert(wait_job(s,fourth.at("job_id")).at("state")=="cancelled" && restores==3);
    wait_cancel=false;
    s.set_lifecycle({[&](const json &,json &,std::string & error) {
        error="checkpoint refused"; return false;
    },[&](const json &,std::string &) { assert(false); return false; }});
    auto fifth=s.submit(ws,"image",args);
    assert(wait_job(s,fifth.at("job_id")).at("state")=="failed" && runs==3);
    s.set_lifecycle({[&](const json &,json & checkpoint,std::string &) {
        ++parks; checkpoint={{"durable",true}}; return true;
    },[&](const json &,std::string & error) { error="restore fixture failure"; return false; }});
    auto sixth=s.submit(ws,"image",args);
    assert(wait_job(s,sixth.at("job_id")).at("state")=="failed");
    assert(s.status(json::object()).at("recovery_required")==true);
    assert(s.submit(ws,"image",args).at("ok")==false);
    // Durable job records survive a process restart. A non-terminal record
    // whose owner is gone is reconciled as interrupted, never as a 404.
    auto fixture_root=root/"out"/"jobs"/"interrupted-fixture";
    fs::create_directories(fixture_root);
    write_file(fixture_root/"job.json",json{{"id","interrupted-fixture"},{"state","generating"},
        {"stage","sampling"},{"terminal",false},{"owner_pid",999999},{"owner_started",123},
        {"owner_executable","Z:/missing/runtime.exe"},{"artifacts",json::array()},
        {"error",nullptr}}.dump());
#ifdef _WIN32
    _putenv_s("BEELLAMA_MEDIA_PROFILES_CONFIG",(root/"media-profiles.json").u8string().c_str());
#endif
    service restarted;
    auto reconciled=restarted.status({{"job_id","interrupted-fixture"}});
    assert(reconciled.at("ok")==true);
    assert(reconciled.at("job").at("state")=="interrupted");
    assert(reconciled.at("job").at("stage")=="interrupted");
    assert(reconciled.at("job").at("terminal")==true);
    assert(reconciled.at("job").at("error").get<std::string>().find("restarted")!=std::string::npos);
    std::ifstream persisted_in(fixture_root/"job.json",std::ios::binary);
    auto persisted=json::parse(std::string(std::istreambuf_iterator<char>(persisted_in),{}));
    assert(persisted.at("state")=="interrupted" && persisted.at("terminal")==true);

    // Contract v0.2.6.5: capabilities, actions, persisted defaults, omitted profile_id, S2V/joint classification.
    {
        const auto croot = root / "contract";
        fs::create_directories(croot);
        for (auto name : {"worker","diff","enc","vae","aenc","avae","embconn","audio_m","tts_m","ref.png","drive.wav"})
            write_file(croot/name, name);
        json p_img = {{"id","img-1"},{"kind","image"},{"backend","hip"},{"architecture","gfx1030"},{"device",0},
            {"weight_format","q8"},{"diffusion_path",(croot/"diff").u8string()},{"encoder_path",(croot/"enc").u8string()},
            {"vae_path",(croot/"vae").u8string()}};
        json p_img2 = p_img; p_img2["id"] = "img-2";
        json p_vid = {{"id","vid-plain"},{"kind","video"},{"backend","hip"},{"architecture","gfx1030"},{"device",0},
            {"weight_format","q8"},{"diffusion_path",(croot/"diff").u8string()},{"encoder_path",(croot/"enc").u8string()},
            {"vae_path",(croot/"vae").u8string()}};
        json p_s2v = p_vid; p_s2v["id"] = "wan22-s2v-14b"; p_s2v["audio_encoder_path"] = (croot/"aenc").u8string();
        json p_ltx = p_vid; p_ltx["id"] = "ltx23-joint"; p_ltx["audio_vae_path"] = (croot/"avae").u8string();
        p_ltx["embeddings_connectors_path"] = (croot/"embconn").u8string();
        json p_aud = {{"id","sa3-med"},{"kind","audio"},{"backend","hip"},{"architecture","gfx1030"},{"device",0},
            {"model_path",(croot/"audio_m").u8string()}};
        json p_tts = {{"id","tts-ryan"},{"kind","speech"},{"backend","hip"},{"architecture","gfx1030"},{"device",0},
            {"model_path",(croot/"tts_m").u8string()}};
        json p_bad = p_img; p_bad["id"] = "img-bad"; p_bad["vae_path"] = (croot/"missing.safetensors").u8string();
        const auto ccfg = croot / "media-profiles.json";
        write_file(ccfg, json{{"version",1},{"worker_path",(croot/"worker").u8string()},
            {"output_root",(croot/"out").u8string()},
            {"profiles",json::array({p_img,p_img2,p_vid,p_s2v,p_ltx,p_aud,p_tts,p_bad})}}.dump());
#ifdef _WIN32
        _putenv_s("BEELLAMA_MEDIA_PROFILES_CONFIG", ccfg.u8string().c_str());
#endif
        service cs([&](const std::string &, const json &, const json & args,
                const progress_fn &, const cancelled_fn &) -> json {
            auto path = fs::u8path(args.at("output_root").get<std::string>()) / "image.png";
            write_file(path, "abc");
            return {{"ok",true},{"artifacts",json::array({{{"path",path.u8string()},{"mime","image/png"},
                {"sha256","ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
                {"width",1},{"height",1},{"frames",1},{"seed",7},{"settings",json::object()}}})}};
        });
        cs.set_lifecycle({[&](const json &,json & cp,std::string &) { cp={{"ok",true}}; return true; },
                          [&](const json &,std::string &) { return true; }});
        const auto cws = croot.u8string();
        auto cat = cs.models(cws);
        assert(cat.at("ok")==true && cat.contains("actions") && cat.contains("defaults"));
        assert(cat.at("actions").size()==6);
        auto find_p = [&](const std::string & id) -> json {
            for (const auto & item : cat.at("profiles")) if (item.at("id")==id) return item;
            assert(false); return {};
        };
        auto has_cap = [](const json & p, const std::string & c) {
            for (const auto & x : p.at("capabilities")) if (x==c) return true;
            return false;
        };
        assert(!has_cap(find_p("wan22-s2v-14b"), "video") && has_cap(find_p("wan22-s2v-14b"), "video_audio_conditioned"));
        assert(!has_cap(find_p("ltx23-joint"), "video") && has_cap(find_p("ltx23-joint"), "video_audio_joint"));
        assert(cat.at("defaults").at("image")=="img-1");
        assert(cat.at("defaults").at("video_audio_conditioned")=="wan22-s2v-14b");
        assert(cat.at("defaults").at("video_audio_joint")=="ltx23-joint");
        assert(cat.contains("schemas") && cat.at("schemas").is_array() && cat.at("schemas").size() >= 6);
        assert(cat.contains("worker_info") && cat.at("worker_info").is_object());
        // Invalid/incompatible set_default calls must be refused.
        assert(cs.set_default(cws, {{"capability","bogus"},{"profile_id","img-1"}}).at("ok")==false);
        assert(cs.set_default(cws, {{"capability","image"},{"profile_id","img-bad"}}).at("ok")==false);
        assert(cs.set_default(cws, {{"capability","image"},{"profile_id","sa3-med"}}).at("ok")==false);
        assert(cs.set_default(cws, {{"capability","image"},{"profile_id","missing"}}).at("ok")==false);
        // Valid set_default persists across a fresh service instance.
        assert(cs.set_default(cws, {{"capability","image"},{"profile_id","img-2"}}).at("ok")==true);
        service cs2;
        assert(cs2.defaults(cws).at("defaults").at("image")=="img-2");
        // Omitted profile_id resolves the persisted server default (img-2).
        auto sub = cs.submit(cws, "image", {{"prompt","omitted-profile"},{"action","create_image"}});
        assert(sub.at("ok")==true);
        auto j = wait_job(cs, sub.at("job_id"));
        assert(j.at("state")=="completed" && j.at("profile_id")=="img-2" && j.at("capability")=="image");
        assert(j.at("action")=="create_image");
        // Explicit override wins for that request without mutating default.
        auto sub2 = cs.submit(cws, "image", {{"prompt","override"},{"profile_id","img-1"}});
        assert(sub2.at("ok")==true);
        auto j2 = wait_job(cs, sub2.at("job_id"));
        assert(j2.at("profile_id")=="img-1" && cs.defaults(cws).at("defaults").at("image")=="img-2");
        // S2V profile rejected for plain create_video; S2V action without ref_audio is refused.
        assert(cs.submit(cws, "video", {{"prompt","plain"},{"profile_id","wan22-s2v-14b"},{"action","create_video"}}).at("ok")==false);
        assert(cs.submit(cws, "video", {{"prompt","talk"},{"action","create_video_from_audio"}}).at("ok")==false);
        // Invalid capability override is refused.
        assert(cs.submit(cws, "image", {{"prompt","bad"},{"profile_id","img-1"},{"capability","video_audio_joint"}}).at("ok")==false);
        // The rh-noweights negative below is only valid while NO packaged
        // fallback candidate exists at either server-resolved location
        // (exe-adjacent licenses/rife/, or one level up). Assert that here so
        // the fixture honestly lacks the candidate.
        assert(!fs::exists(croot/"licenses"/"rife"/"rife-4.25.packed"));
        assert(!fs::exists(root/"licenses"/"rife"/"rife-4.25.packed"));
        // Removed rife_vulkan mode, rife_hip without weights, and rife_hip with a
        // nonexistent weights file are all refused at submit (tampered negatives).
        assert(cs.submit(cws, "video", {{"prompt","rv"},{"profile_id","ltx23-joint"},{"latent_interp_2x",true},{"latent_interp_mode","rife_vulkan"}}).at("ok")==false);
        assert(cs.submit(cws, "video", {{"prompt","rh-noweights"},{"profile_id","ltx23-joint"},{"latent_interp_2x",true},{"latent_interp_mode","rife_hip"}}).at("ok")==false);
        assert(cs.submit(cws, "video", {{"prompt","rh-missing"},{"profile_id","ltx23-joint"},{"latent_interp_2x",true},{"latent_interp_mode","rife_hip"},{"interp_rife_weights",(croot/"missing.packed").u8string()}}).at("ok")==false);
        // Replay identity includes rife weights CONTENT: mutating the weights
        // file at the same path must miss the replay cache (no stale replay).
        write_file(croot/"weights.packed", "weights-v1-0123456789abcdef");
        json rargs={{"prompt","rife-replay"},{"profile_id","ltx23-joint"},{"seed",42},{"latent_interp_2x",true},{"latent_interp_mode","rife_hip"},{"interp_rife_weights",(croot/"weights.packed").u8string()},{"replay",true}};
        auto rsub=cs.submit(cws,"video",rargs);
        if(rsub.at("ok")!=true) std::fprintf(stderr,"rife replay submit refused: %s\n",rsub.dump().c_str());
        assert(rsub.at("ok")==true);
        assert(wait_job(cs,rsub.at("job_id")).at("state")=="completed");
        auto rsub2=cs.submit(cws,"video",rargs);
        assert(wait_job(cs,rsub2.at("job_id")).at("replayed")==true);
        write_file(croot/"weights.packed", "weights-v2-fedcba9876543210");
        auto rsub3=cs.submit(cws,"video",rargs);
        auto rjob3=wait_job(cs,rsub3.at("job_id"));
        assert(rjob3.at("state")=="completed" && !rjob3.value("replayed",false));
        // Packaged fallback: with the vendored file at the exe-adjacent
        // candidate location, rife_hip without a weights key is accepted and
        // replay identity tracks the packaged file CONTENT (mutating it
        // misses the cache); an explicit path still wins over the packaged
        // default (a later packaged mutation does not disturb explicit
        // replay identity).
        const auto packaged = croot/"licenses"/"rife"/"rife-4.25.packed";
        fs::create_directories(packaged.parent_path());
        write_file(packaged, "packaged-weights-v1-0123456789");
        json pargs={{"prompt","rife-packaged"},{"profile_id","ltx23-joint"},{"seed",43},{"latent_interp_2x",true},{"latent_interp_mode","rife_hip"},{"replay",true}};
        auto psub=cs.submit(cws,"video",pargs);
        if(psub.at("ok")!=true) std::fprintf(stderr,"packaged fallback submit refused: %s\n",psub.dump().c_str());
        assert(psub.at("ok")==true);
        assert(wait_job(cs,psub.at("job_id")).at("state")=="completed");
        auto psub2=cs.submit(cws,"video",pargs);
        assert(wait_job(cs,psub2.at("job_id")).at("replayed")==true);
        write_file(packaged, "packaged-weights-v2-fedcba98");
        auto psub3=cs.submit(cws,"video",pargs);
        auto pjob3=wait_job(cs,psub3.at("job_id"));
        assert(pjob3.at("state")=="completed" && !pjob3.value("replayed",false));
        json eargs={{"prompt","rife-explicit"},{"profile_id","ltx23-joint"},{"seed",44},{"latent_interp_2x",true},{"latent_interp_mode","rife_hip"},{"interp_rife_weights",(croot/"weights.packed").u8string()},{"replay",true}};
        auto esub=cs.submit(cws,"video",eargs);
        assert(esub.at("ok")==true);
        assert(wait_job(cs,esub.at("job_id")).at("state")=="completed");
        write_file(packaged, "packaged-weights-v3-3141592653");
        auto esub2=cs.submit(cws,"video",eargs);
        assert(wait_job(cs,esub2.at("job_id")).at("replayed")==true);
    }

    // Contract v0.2.6: explicit non-heuristic classification, profile CRUD security,
    // scan_models bundle discovery, upload_reference magic validation, conversation binding.
    {
        const auto mroot = root / "v026";
        const auto mmodels = mroot / "models";
        fs::create_directories(mmodels / "FLUX2");
        fs::create_directories(mmodels / "audio");
        fs::create_directories(mmodels / "wan22-s2v");
        fs::create_directories(mmodels / "wan22-ti2v");
        fs::create_directories(mmodels / "ltx23");
        write_file(mroot / "worker.exe", "w");
        write_file(mmodels / "FLUX2" / "flux-2-klein-9b-Q8_0.gguf", "diff");
        write_file(mmodels / "FLUX2" / "Qwen3-8B-Q8_0.gguf", "enc");
        write_file(mmodels / "FLUX2" / "flux2-vae.safetensors", "vae");
        write_file(mmodels / "audio" / "stable-audio-3-small-music-q8_0.gguf", "sa3music");
        write_file(mmodels / "audio" / "stable-audio-3-small-sfx-q8_0.gguf", "sa3sfx");
        write_file(mmodels / "audio" / "stable-audio-3-medium-q8_0.gguf", "sa3medium");
        write_file(mmodels / "audio" / "qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf", "tts");
        write_file(mmodels / "wan22-s2v" / "Wan2.2-S2V-14B-Q8_0.gguf", "s2v");
        write_file(mmodels / "wan22-s2v" / "umt5-xxl-encoder-Q8_0.gguf", "umt5");
        write_file(mmodels / "wan22-s2v" / "wan_2.1_vae.safetensors", "wvae21");
        write_file(mmodels / "wan22-s2v" / "wan2.2_vae.safetensors", "wvae22");
        write_file(mmodels / "wan22-s2v" / "wav2vec2_large_english_fp16.safetensors", "w2v");
        write_file(mmodels / "wan22-ti2v" / "Wan2.2-TI2V-5B-Q8_0.gguf", "ti2v");
        write_file(mmodels / "ltx23" / "ltx-2.3-22b-distilled-1.1-Q8_0.gguf", "ltx");
        write_file(mmodels / "ltx23" / "gemma-3-12b-it-Q8_0.gguf", "gem");
        write_file(mmodels / "ltx23" / "ltx-2.3-22b-distilled_video_vae.safetensors", "lv");
        write_file(mmodels / "ltx23" / "ltx-2.3-22b-distilled_audio_vae.safetensors", "la");
        write_file(mmodels / "ltx23" / "ltx-2.3-22b-distilled_embeddings_connectors.safetensors", "lc");
        const auto mcfg = mroot / "media-profiles.json";
        write_file(mcfg, json{{"version",1},{"worker_path",(mroot/"worker.exe").u8string()},
            {"output_root",(mroot/"out").u8string()},{"profiles",json::array()}}.dump());
#ifdef _WIN32
        _putenv_s("BEELLAMA_MEDIA_PROFILES_CONFIG", mcfg.u8string().c_str());
#endif
        std::atomic<bool> hold_job{false}, job_started{false};
        std::vector<json> terminal_events, attached_events;
        service ms([&](const std::string &, const json &, const json & args,
                const progress_fn &, const cancelled_fn &) -> json {
            job_started = true;
            while (hold_job.load()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
            auto path = fs::u8path(args.at("output_root").get<std::string>()) / "image.png";
            write_file(path, "abc");
            return {{"ok",true},{"artifacts",json::array({{{"path",path.u8string()},{"mime","image/png"},
                {"sha256","ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
                {"width",1},{"height",1},{"frames",1},{"seed",11},{"settings",json::object()}}})}};
        });
        ms.set_lifecycle({
            [&](const json &,json & cp,std::string &) { cp={{"ok",true}}; return true; },
            [&](const json &,std::string &) { return true; },
            [&](const json & job) { terminal_events.push_back(job); },
            [&](const json & job) { attached_events.push_back(job); }
        });
        const auto mws = mroot.u8string();
        // Server-owned fields MUST be rejected.
        assert(ms.add_profile(mws, {{"worker_path","C:/evil.exe"},{"id","bad"}}).at("ok")==false);
        assert(ms.add_profile(mws, {{"profile",{{"id","bad"},{"audio_worker_path","C:/evil.exe"}}}}).at("ok")==false);
        assert(ms.add_profile(mws, {{"output_root","C:/evil"}}).at("ok")==false);
        // Non-model extension rejected.
        write_file(mmodels / "not_a_model.exe", "mz");
        assert(ms.add_profile(mws, {{"id","exe-bad"},{"kind","audio"},{"family","stable_audio"},{"task","gen"},
            {"model_path",(mmodels/"not_a_model.exe").u8string()}}).at("ok")==false);
        // Scan discovers all 5 bundles including cross-folder S2V & LTX.
        auto scan = ms.scan_models(mws, {{"directory", mmodels.u8string()}});
        assert(scan.at("ok")==true && scan.at("discovered").size() == 8);
        {
            int audio_bundles = 0;
            for (const auto & d : scan.at("discovered")) {
                if (d.at("family") != "stable_audio") continue;
                ++audio_bundles;
                const std::string stem = d.at("id").get<std::string>();
                const std::string model_path = d.at("model_path").get<std::string>();
                assert(model_path.find(stem + ".gguf") != std::string::npos);
                const double duration = d.at("defaults").at("duration_seconds").get<double>();
                if (stem.find("sfx") != std::string::npos) assert(duration == 4.0);
                else assert(duration == 6.0);
            }
            assert(audio_bundles == 3);
        }
        {
            bool saw_s2v = false, saw_ti2v = false;
            for (const auto & d : scan.at("discovered")) {
                if (d.at("family") == "wan_s2v") {
                    saw_s2v = true;
                    assert(d.at("vae_path").get<std::string>().find("wan_2.1_vae.safetensors") != std::string::npos);
                }
                if (d.at("family") == "wan_ti2v") {
                    saw_ti2v = true;
                    assert(d.at("vae_path").get<std::string>().find("wan2.2_vae.safetensors") != std::string::npos);
                }
            }
            assert(saw_s2v && saw_ti2v);
        }
        // Name heuristic must NOT trigger: a plain video profile named "my-s2v-ltx-test" stays ["video"]!
        auto added_plain = ms.add_profile(mws, {{"profile",{
            {"id","my-s2v-ltx-test"},{"kind","video"},{"family","wan_ti2v"},
            {"diffusion_path",(mmodels/"FLUX2"/"flux-2-klein-9b-Q8_0.gguf").u8string()},
            {"encoder_path",(mmodels/"FLUX2"/"Qwen3-8B-Q8_0.gguf").u8string()},
            {"vae_path",(mmodels/"FLUX2"/"flux2-vae.safetensors").u8string()}
        }}});
        assert(added_plain.at("ok")==true);
        assert(added_plain.at("profile").at("capabilities").size()==1 &&
               added_plain.at("profile").at("capabilities").at(0)=="video");
        // Missing required component for family rejected.
        assert(ms.add_profile(mws, {{"profile",{
            {"id","bad-ltx"},{"kind","video"},{"family","ltx2"},
            {"diffusion_path",(mmodels/"ltx23"/"ltx-2.3-22b-distilled-1.1-Q8_0.gguf").u8string()},
            {"encoder_path",(mmodels/"ltx23"/"gemma-3-12b-it-Q8_0.gguf").u8string()},
            {"vae_path",(mmodels/"ltx23"/"ltx-2.3-22b-distilled_video_vae.safetensors").u8string()}
        }}}).at("ok")==false);
        // Add valid discovered FLUX.2 profile + set default + update + remove clears stale default.
        json flux_cand;
        for (const auto & d : scan.at("discovered")) if (d.at("family")=="flux2") flux_cand = d;
        assert(!flux_cand.is_null());
        auto added_flux = ms.add_profile(mws, {{"profile", flux_cand}});
        assert(added_flux.at("ok")==true);
        const std::string fid = flux_cand.at("id").get<std::string>();
        assert(ms.set_default(mws, {{"capability","image"},{"profile_id",fid}}).at("ok")==true);
        // Active-job guard blocks mutations.
        hold_job = true; job_started = false;
        auto active_sub = ms.submit(mws, "image", {{"prompt","conv test"},{"conversation_id","draft-1"}});
        assert(active_sub.at("ok")==true);
        for (int i=0; i<1000 && !job_started; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        assert(job_started);
        assert(ms.remove_profile(mws, {{"id", fid}}).at("ok")==false);
        assert(ms.update_profile(mws, {{"profile", flux_cand}}).at("ok")==false);
        hold_job = false;
        auto aj = wait_job(ms, active_sub.at("job_id"));
        assert(aj.at("state")=="completed" && aj.at("conversation_id")=="draft-1");
        for (int i=0; i<200 && terminal_events.empty(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        assert(terminal_events.size()==1);
        assert(terminal_events[0].at("id")==active_sub.at("job_id"));
        assert(terminal_events[0].at("state")=="completed");
        assert(terminal_events[0].at("native_tool")==false);
        assert(terminal_events[0].at("scope_profile_id").is_null());
        // Status filters by conversation_id and attach_conversation migrates draft -> real conv id.
        assert(ms.status({{"conversation_id","draft-1"}}, mws).at("jobs").size()==1);
        assert(ms.status({{"conversation_id","real-conv"}}, mws).at("jobs").size()==0);
        auto att = ms.attach_conversation(mws, {{"conversation_id","real-conv"},{"from_conversation_id","draft-1"}});
        assert(att.at("ok")==true && att.at("attached_job_ids").size()==1);
        for (int i=0; i<200 && attached_events.empty(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        assert(attached_events.size()==1);
        assert(attached_events[0].at("id")==active_sub.at("job_id"));
        assert(attached_events[0].at("conversation_id")=="real-conv");
        assert(ms.status({{"conversation_id","real-conv"}}, mws).at("jobs").size()==1);
        // Remove clears stale default cleanly.
        assert(ms.remove_profile(mws, {{"id", fid}}).at("ok")==true);
        assert(ms.defaults(mws).at("defaults").at("image")=="");
        // Reference upload magic-byte checks (bad bytes rejected; valid PNG accepted & listed).
        assert(ms.upload_reference(mws, {{"kind","image"},{"filename","bad.png"},{"data_base64","bm90LXBuZw=="}}).at("ok")==false);
        assert(ms.upload_reference(mws, {{"kind","audio"},{"filename","bad.wav"},{"data_base64","bm90LXdhcg=="}}).at("ok")==false);
        // Minimal 8-byte PNG signature + 4 bytes
        auto up = ms.upload_reference(mws, {{"kind","image"},{"filename","ok.png"},{"data_base64","iVBORw0KGgoAAAANSUhEUgAA"}});
        assert(up.at("ok")==true && up.at("mime")=="image/png");
        auto refs = ms.list_references(mws);
        assert(refs.at("ok")==true && refs.at("references").size()==1);
    }

    // Contract v0.2.6.7: catalog-driven discovery, generated tool schemas,
    // durable FIFO queue, queued cancellation, retention and output limits.
    {
        const auto qroot = root / "v0267queue";
        const auto qmodels = qroot / "models";
        fs::create_directories(qmodels);
        write_file(qroot / "worker.exe", "w");
        write_file(qmodels / "flux-2-klein-9b-Q8_0.gguf", "d");
        write_file(qmodels / "Qwen3-8B-Q8_0.gguf", "e");
        write_file(qmodels / "flux2-vae.safetensors", "v");
        write_file(qmodels / "stable-audio-3-small-sfx-q8_0.gguf", "s");
        json qcfg = {{"version", 1}, {"worker_path", (qroot / "worker.exe").u8string()},
                     {"audio_worker_path", (qroot / "worker.exe").u8string()},
                     {"output_root", (qroot / "out").u8string()},
                     {"queue", {{"max_jobs", 2}}},
                     {"retention", {{"max_jobs", 0}}},
                     {"limits", {{"min_free_disk_bytes", 0}, {"max_output_bytes_per_job", 1048576}}},
                     // Hand-authored managed config: marker present so models()
                     // friendly auto-create does not scan approved roots here.
                     {"friendly_defaults_seeded", true},
                     {"profiles", json::array()}};
        const auto qcfg_path = qroot / "media-profiles.json";
        write_file(qcfg_path, qcfg.dump());
#ifdef _WIN32
        _putenv_s("BEELLAMA_MEDIA_PROFILES_CONFIG", qcfg_path.u8string().c_str());
#endif
        const auto qws = qroot.u8string();
        std::atomic<bool> hold_first{true};
        std::atomic<int> working{0};
        std::mutex order_mu;
        std::vector<std::string> execution_order;
        service qs([&](const std::string &, const json &, const json & args,
                const progress_fn &, const cancelled_fn & cancelled) -> json {
            const std::string prompt = args.value("prompt", std::string());
            {
                std::lock_guard<std::mutex> lk(order_mu);
                execution_order.push_back(prompt);
            }
            ++working;
            while (hold_first.load() && !cancelled()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
            if (cancelled()) { --working; return {{"ok", false}, {"error", "fixture cancelled"}}; }
            const std::string cmd = args.value("command", std::string());
            if (cmd == "generate_audio" || cmd == "generate_speech") {
                auto path = fs::u8path(args.at("output_root").get<std::string>()) / "audio.wav";
                write_file(path, "abc");
                --working;
                return {{"ok", true}, {"artifacts", json::array({{{"path", path.u8string()}, {"mime", "audio/wav"},
                    {"sha256", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
                    {"sample_rate", 44100}, {"channels", 2}, {"frames", 44100},
                    {"duration_seconds", args.value("duration_seconds", 1.0)}, {"seed", 42}, {"settings", json::object()}}})}};
            }
            auto path = fs::u8path(args.at("output_root").get<std::string>()) / "image.png";
            write_file(path, "abc");
            --working;
            return {{"ok", true}, {"artifacts", json::array({{{"path", path.u8string()}, {"mime", "image/png"},
                {"sha256", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
                {"width", 1}, {"height", 1}, {"frames", 1}, {"seed", 42}, {"settings", json::object()}}})}};
        });
        std::mutex ev_mu;
        std::vector<json> qevents;
        std::atomic<int> parks_q{0}, restores_q{0};
        qs.set_lifecycle({
            [&](const json &, json & cp, std::string &) { ++parks_q; cp = {{"ok", true}}; return true; },
            [&](const json &, std::string &) { ++restores_q; return true; },
            [&](const json & job) { std::lock_guard<std::mutex> lk(ev_mu); qevents.push_back(job); },
            nullptr
        });
        auto tools = tool_schemas();
        assert(tools.size() == 4);
        bool saw_video_actions = false, saw_speech = false;
        for (const auto & tool : tools) {
            const auto & fn = tool.at("function");
            assert(fn.at("parameters").at("required").at(0) == "prompt");
            const std::string name = fn.at("name");
            if (name == "generate_video") {
                const auto & actions = fn.at("parameters").at("properties").at("action").at("enum");
                assert(actions.size() == 3);
                for (const auto & action : actions) {
                    if (action == "create_video_from_audio") saw_video_actions = true;
                    if (action == "create_video_with_audio") saw_video_actions = saw_video_actions && true;
                }
                assert(fn.at("parameters").at("properties").contains("ref_audio"));
                assert(fn.at("parameters").at("properties").at("video_frames").at("type") == "integer");
            }
            if (name == "generate_speech") {
                saw_speech = fn.at("parameters").at("properties").contains("speaker") &&
                             fn.at("parameters").at("properties").at("action").at("enum").at(0) == "generate_speech";
            }
        }
        assert(saw_video_actions && saw_speech);
        auto qcat = qs.models(qws);
        assert(qcat.at("ok") == true);
        assert(qcat.contains("model_catalog") && qcat.at("model_catalog").at("bundle_count") == 8);
        assert(qcat.at("model_catalog").at("catalog_version") == "2026-12-25.1");
        assert(qcat.at("policy").at("queue").at("max_jobs") == 2);
        assert(qcat.at("policy").at("retention").at("max_jobs") == 0);
        auto qscan = qs.scan_models(qws, {{"directory", qmodels.u8string()}});
        assert(qscan.at("ok") == true && qscan.at("discovered").size() == 2);
        assert(qscan.at("catalog_version") == "2026-12-25.1");
        json flux_disc, audio_disc;
        for (const auto & d : qscan.at("discovered")) {
            if (d.at("family") == "flux2") flux_disc = d;
            if (d.at("family") == "stable_audio") {
                audio_disc = d;
                assert(d.at("defaults").at("duration_seconds") == 4.0);
            }
        }
        assert(!flux_disc.is_null() && !audio_disc.is_null());
        assert(qs.add_profile(qws, {{"profile", flux_disc}}).at("ok") == true);
        assert(qs.add_profile(qws, {{"profile", audio_disc}}).at("ok") == true);
        const std::string image_profile = flux_disc.at("id");
        // Queue: A runs, B and C wait; D is refused when max_jobs=2.
        auto sub_a = qs.submit(qws, "image", {{"profile_id", image_profile}, {"prompt", "A"}});
        assert(sub_a.at("ok") == true);
        for (int i = 0; i < 1000 && working.load() != 1; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        assert(working.load() == 1);
        auto sub_b = qs.submit(qws, "image", {{"profile_id", image_profile}, {"prompt", "B"}});
        auto sub_c = qs.submit(qws, "image", {{"profile_id", image_profile}, {"prompt", "C"}});
        assert(sub_b.at("ok") == true && sub_c.at("ok") == true);
        auto sub_d = qs.submit(qws, "image", {{"profile_id", image_profile}, {"prompt", "D"}});
        assert(sub_d.at("ok") == false && sub_d.at("error").get<std::string>().find("full") != std::string::npos);
        auto qstatus = qs.status(json::object(), qws);
        assert(qstatus.at("ok") == true && qstatus.at("queue_length") == 2);
        assert(qstatus.at("active_job_id") == sub_a.at("job_id"));
        assert(qstatus.at("jobs").at(sub_b.at("job_id")).at("queue_position") == 1);
        assert(qstatus.at("jobs").at(sub_c.at("job_id")).at("queue_position") == 2);
        // Profile mutations are refused while jobs are active or queued.
        assert(qs.remove_profile(qws, {{"id", image_profile}}).at("ok") == false);
        // Cancel queued B: terminal immediately, callback emitted, C still proceeds.
        auto cancel_b = qs.cancel({{"job_id", sub_b.at("job_id")}});
        assert(cancel_b.at("ok") == true && cancel_b.at("state") == "cancelled");
        auto b_state = qs.status({{"job_id", sub_b.at("job_id")}}).at("job");
        assert(b_state.at("state") == "cancelled" && b_state.at("terminal") == true);
        hold_first = false;
        auto a_done = wait_job(qs, sub_a.at("job_id"));
        auto c_done = wait_job(qs, sub_c.at("job_id"));
        assert(a_done.at("state") == "completed" && c_done.at("state") == "completed");
        assert(parks_q.load() == 2 && restores_q.load() == 2);
        {
            std::lock_guard<std::mutex> lk(order_mu);
            assert(execution_order.size() == 2 && execution_order[0] == "A" && execution_order[1] == "C");
        }
        for (int i = 0; i < 500; ++i) {
            bool done = false;
            { std::lock_guard<std::mutex> lk(ev_mu); done = qevents.size() >= 3; }
            if (done) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        {
            std::lock_guard<std::mutex> lk(ev_mu);
            assert(qevents.size() == 3);
        }
        // With retention disabled all jobs remain.
        assert(qs.status({{"job_id", sub_a.at("job_id")}}).at("ok") == true);
        assert(qs.status({{"job_id", sub_c.at("job_id")}}).at("ok") == true);
        // Enable max_jobs=1 and run one more job: older terminal jobs/dirs are pruned.
        {
            json current_cfg = json::parse(read_file(qcfg_path));
            current_cfg["retention"]["max_jobs"] = 1;
            write_file(qcfg_path, current_cfg.dump());
        }
        auto sub_keep = qs.submit(qws, "image", {{"profile_id", image_profile}, {"prompt", "keep"}});
        assert(sub_keep.at("ok") == true);
        auto keep_done = wait_job(qs, sub_keep.at("job_id"));
        assert(keep_done.at("state") == "completed");
        assert(qs.status({{"job_id", sub_keep.at("job_id")}}).at("ok") == true);
        for (int i = 0; i < 1000; ++i) {
            const bool a_gone = !qs.status({{"job_id", sub_a.at("job_id")}}).value("ok", true);
            const bool c_gone = !qs.status({{"job_id", sub_c.at("job_id")}}).value("ok", true);
            const bool a_dir_gone = !fs::exists(qroot / "out" / "jobs" / sub_a.at("job_id").get<std::string>());
            const bool c_dir_gone = !fs::exists(qroot / "out" / "jobs" / sub_c.at("job_id").get<std::string>());
            if (a_gone && c_gone && a_dir_gone && c_dir_gone) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        assert(qs.status({{"job_id", sub_a.at("job_id")}}).value("ok", true) == false);
        assert(qs.status({{"job_id", sub_c.at("job_id")}}).value("ok", true) == false);
        assert(!fs::exists(qroot / "out" / "jobs" / sub_a.at("job_id").get<std::string>()));
        assert(!fs::exists(qroot / "out" / "jobs" / sub_c.at("job_id").get<std::string>()));
        assert(fs::exists(qroot / "out" / "jobs" / sub_keep.at("job_id").get<std::string>()));
        // Per-job output limit fails a job whose verified artifacts exceed it.
        {
            json current_cfg = json::parse(read_file(qcfg_path));
            current_cfg["limits"]["max_output_bytes_per_job"] = 2;
            write_file(qcfg_path, current_cfg.dump());
        }
        auto sub_limit = qs.submit(qws, "image", {{"profile_id", image_profile}, {"prompt", "oversize"}});
        assert(sub_limit.at("ok") == true);
        auto limited = wait_job(qs, sub_limit.at("job_id"));
        assert(limited.at("state") == "failed");
        assert(limited.at("error").get<std::string>().find("output limit") != std::string::npos);
        assert(limited.at("artifacts").empty());
        // Verify opt-in limits are not silently clamped (no hidden 256 queue or 100k retention cap)
        // and max_reference_upload_bytes defaults to 0 (unlimited) while still enforcing positive opt-in.
        {
            json current_cfg = json::parse(read_file(qcfg_path));
            current_cfg["queue"]["max_jobs"] = 500;
            current_cfg["retention"]["max_jobs"] = 200000;
            current_cfg["limits"]["max_output_bytes_per_job"] = 0;
            current_cfg["limits"]["max_reference_upload_bytes"] = 0;
            write_file(qcfg_path, current_cfg.dump());
            const auto pol = qs.models(qws).at("policy");
            assert(pol.at("queue").at("max_jobs") == 500);
            assert(pol.at("retention").at("max_jobs") == 200000);
            assert(pol.at("limits").at("max_reference_upload_bytes") == 0);
            // Tiny valid 1x1 PNG encoded as base64 (68 bytes).
            const std::string png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
            assert(qs.upload_reference(qws, {{"kind","image"},{"filename","ok.png"},{"data_base64",png_b64}}).at("ok") == true);
            current_cfg["limits"]["max_reference_upload_bytes"] = 16;
            write_file(qcfg_path, current_cfg.dump());
            assert(qs.upload_reference(qws, {{"kind","image"},{"filename","too-big.png"},{"data_base64",png_b64}}).at("ok") == false);
            current_cfg["queue"]["max_jobs"] = 0;
            current_cfg["retention"]["max_jobs"] = 0;
            current_cfg["limits"]["max_reference_upload_bytes"] = 0;
            write_file(qcfg_path, current_cfg.dump());
            const auto reset_pol = qs.models(qws).at("policy");
            assert(reset_pol.at("queue").at("max_jobs") == 0);
            assert(reset_pol.at("retention").at("max_jobs") == 0);
            assert(reset_pol.at("limits").at("max_output_bytes_per_job") == 0);
            assert(reset_pol.at("limits").at("min_free_disk_bytes") == 0);
            assert(reset_pol.at("limits").at("max_reference_upload_bytes") == 0);
        }
        // Verify server imposes no arbitrary 600 s soft audio duration ceiling.
        {
            const fs::path aud_model = qroot / "aud.gguf";
            write_file(aud_model, "aud");
            assert(qs.add_profile(qws, {{"id","aud-dur"},{"kind","audio"},{"family","stable_audio"},{"task","gen"},
                {"capabilities",json::array({"audio"})},{"backend","hip"},{"architecture","gfx1030"},
                {"device",0},{"weight_format","q8"},{"model_path",aud_model.u8string()}}).at("ok") == true);
            auto long_sub = qs.submit(qws, "audio", {{"profile_id","aud-dur"},{"prompt","ambient"},{"duration_seconds",900.0}});
            assert(long_sub.at("ok") == true);
            auto long_done = wait_job(qs, long_sub.at("job_id"));
            assert(long_done.at("state") == "completed");
        }
        // Verify reference image validation: valid 18-byte TGA accepted, WebP rejected (bundled stb_image lacks WebP).
        {
            const fs::path tga_path = qroot / "out" / "ref.tga";
            const fs::path webp_path = qroot / "out" / "ref.webp";
            std::string tga_bytes(18, '\0');
            tga_bytes[2] = 2; // uncompressed true-color TGA
            tga_bytes[12] = 1; tga_bytes[14] = 1; tga_bytes[16] = 24;
            write_file(tga_path, tga_bytes);
            std::string webp_bytes("RIFF\x10\x00\x00\x00WEBP", 12);
            webp_bytes.append(8, '\0');
            write_file(webp_path, webp_bytes);
            auto tga_sub = qs.submit(qws, "image", {{"profile_id", image_profile}, {"prompt", "tga"}, {"reference_image", tga_path.u8string()}});
            assert(tga_sub.at("ok") == true);
            assert(wait_job(qs, tga_sub.at("job_id")).at("state") == "completed");
            auto webp_sub = qs.submit(qws, "image", {{"profile_id", image_profile}, {"prompt", "webp"}, {"reference_image", webp_path.u8string()}});
            assert(webp_sub.at("ok") == false);
            assert(qs.upload_reference(qws, {{"kind","image"},{"filename","bad.webp"},{"data_base64","UklGRhAAAABXRUJQAAAAAAAA"}}).at("ok") == false);
        }
    }

    // H1 - smart media root ordering: roots actually containing model files
    // (.gguf/.safetensors, shallow probe) sort before empty roots, stable
    // within each group; cfg/env priority is kept within the group. The
    // defaults endpoint (service::models()["model_roots"]) reflects it, so
    // UI defaults scanning modelRoots[0] land on a populated root.
    {
        const fs::path rws = root / "roots-ws";
        const fs::path rempty = root / "roots-empty";
        const fs::path rpopulated = root / "roots-populated";
        fs::create_directories(rws);
        fs::create_directories(rempty);
        fs::create_directories(rpopulated / "nested");
        write_file(rpopulated / "nested" / "model.gguf", "fake-gguf");
#ifdef _WIN32
        _putenv_s("BEELLAMA_MEDIA_MODEL_ROOTS", (rempty.u8string() + ";" + rpopulated.u8string()).c_str());
#else
        setenv("BEELLAMA_MEDIA_MODEL_ROOTS", (rempty.u8string() + ":" + rpopulated.u8string()).c_str(), 1);
#endif
        service rs;
        const auto roots = rs.models(rws.u8string()).at("model_roots");
        assert(roots.is_array());
        const auto canon = [](const fs::path & p) { return fs::weakly_canonical(p).u8string(); };
        const size_t npos = std::string::npos;
        size_t idx_empty = npos, idx_populated = npos, idx_workspace = npos;
        for (size_t i = 0; i < roots.size(); ++i) {
            const std::string entry = roots.at(i).get<std::string>();
            if (entry == canon(rempty)) idx_empty = i;
            if (entry == canon(rpopulated)) idx_populated = i;
            if (entry == canon(rws)) idx_workspace = i;
        }
        assert(idx_empty != npos && idx_populated != npos && idx_workspace != npos);
        assert(idx_populated < idx_empty);     // populated env root beats the earlier empty env root
        assert(idx_populated < idx_workspace); // populated roots sort before the empty workspace
#ifdef _WIN32
        _putenv_s("BEELLAMA_MEDIA_MODEL_ROOTS", "");
#else
        unsetenv("BEELLAMA_MEDIA_MODEL_ROOTS");
#endif
    }

    // fix17-profiles: friendly auto-create in models() when the config file
    // is missing (or profiles empty without the marker). Complete catalog
    // bundles under the env root seed image-1024 / video-720p-30-to-60 /
    // video-1080p-30-to-60 (ltx2) / audio-music / speech, valid=true, marker
    // persisted; user-deleted profiles are NOT resurrected (marker); an
    // empty root seeds nothing and writes no marker.
    {
        const fs::path fws = root / "friendly-ws";
        const fs::path fmodels = root / "friendly-models";
        fs::create_directories(fws);
        fs::create_directories(fmodels / "FLUX2");
        fs::create_directories(fmodels / "wan");
        fs::create_directories(fmodels / "ltx23");
        fs::create_directories(fmodels / "audio");
        write_file(fmodels / "FLUX2" / "flux-2-klein-9b-Q8_0.gguf", "d");
        write_file(fmodels / "FLUX2" / "Qwen3-8B-Q8_0.gguf", "e");
        write_file(fmodels / "FLUX2" / "flux2-vae.safetensors", "v");
        write_file(fmodels / "wan" / "Wan2.2-TI2V-5B-Q8_0.gguf", "d");
        write_file(fmodels / "wan" / "umt5-xxl-encoder-Q8_0.gguf", "e");
        write_file(fmodels / "wan" / "wan2.2_vae.safetensors", "v");
        write_file(fmodels / "ltx23" / "ltx-2.3-22b-distilled-1.1-Q8_0.gguf", "d");
        write_file(fmodels / "ltx23" / "gemma-3-12b-it-Q8_0.gguf", "e");
        write_file(fmodels / "ltx23" / "ltx-2.3-22b-distilled_video_vae.safetensors", "v");
        write_file(fmodels / "ltx23" / "ltx-2.3-22b-distilled_audio_vae.safetensors", "a");
        write_file(fmodels / "ltx23" / "ltx-2.3-22b-distilled_embeddings_connectors.safetensors", "c");
        write_file(fmodels / "audio" / "stable-audio-3-medium-q8_0.gguf", "a");
        write_file(fmodels / "audio" / "stable-audio-3-small-music-q8_0.gguf", "a");
        write_file(fmodels / "audio" / "kokoro-82m-q8_0.gguf", "t");
        write_file(fmodels / "audio" / "qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf", "t");
#ifdef _WIN32
        _putenv_s("BEELLAMA_MEDIA_PROFILES_CONFIG", "");
        _putenv_s("BEELLAMA_MEDIA_MODEL_ROOTS", fmodels.u8string().c_str());
#else
        unsetenv("BEELLAMA_MEDIA_PROFILES_CONFIG");
        setenv("BEELLAMA_MEDIA_MODEL_ROOTS", fmodels.u8string().c_str(), 1);
#endif
        service fs_svc;
        const auto fcat = fs_svc.models(fws.u8string());
        assert(fcat.at("ok") == true);
        assert(fcat.at("friendly_defaults_seeded") == true);
        assert(fcat.at("profiles").size() == 5);
        auto find_fp = [&](const std::string & id) -> json {
            for (const auto & p : fcat.at("profiles")) {
                if (p.at("id") == id) {
                    assert(p.at("valid") == true);
                    return p;
                }
            }
            assert(false); return {};
        };
        const auto img = find_fp("image-1024");
        assert(img.at("defaults").at("width") == 1024 && img.at("defaults").at("height") == 1024);
        const auto v720 = find_fp("video-720p-30-to-60");
        assert(v720.at("defaults").at("width") == 1280 && v720.at("defaults").at("height") == 720);
        assert(v720.at("defaults").at("video_frames") == 81 && v720.at("defaults").at("fps") == 30);
        assert(v720.at("defaults").at("latent_interp_2x") == true);
        assert(v720.at("defaults").at("latent_interp_mode") == "rife_hip");
        assert(v720.at("defaults").at("interp_rife_weights") == "");
        const auto v1080 = find_fp("video-1080p-30-to-60");
        assert(v1080.at("family") == "ltx2");
        assert(v1080.at("defaults").at("width") == 1920 && v1080.at("defaults").at("height") == 1080);
        assert(v1080.at("defaults").at("video_frames") == 81 && v1080.at("defaults").at("fps") == 30);
        (void)find_fp("audio-music");
        (void)find_fp("speech");
        assert(fcat.at("defaults").at("image") == "image-1024");
        assert(fcat.at("defaults").at("video") == "video-720p-30-to-60");
        assert(fcat.at("defaults").at("video_audio_joint") == "video-1080p-30-to-60");
        assert(fcat.at("defaults").at("audio") == "audio-music");
        assert(fcat.at("defaults").at("speech") == "speech");
        // Persisted with marker; second call does not duplicate.
        const auto fcfg_path = fws / "media-profiles.json";
        assert(fs::is_regular_file(fcfg_path));
        {
            const auto persisted = json::parse(read_file(fcfg_path));
            assert(persisted.at("friendly_defaults_seeded") == true);
            assert(persisted.at("profiles").size() == 5);
        }
        const auto fcat2 = fs_svc.models(fws.u8string());
        assert(fcat2.at("ok") == true && fcat2.at("profiles").size() == 5);
        // User deletes all profiles but keeps the marker: no resurrection.
        {
            auto persisted = json::parse(read_file(fcfg_path));
            persisted["profiles"] = json::array();
            write_file(fcfg_path, persisted.dump());
        }
        const auto fcat3 = fs_svc.models(fws.u8string());
        assert(fcat3.at("ok") == true && fcat3.at("profiles").empty());
        // Empty roots: nothing seeded, no marker written, response still ok.
        const fs::path ews = root / "friendly-empty-ws";
        const fs::path eroots = root / "friendly-empty-roots";
        fs::create_directories(ews);
        fs::create_directories(eroots);
#ifdef _WIN32
        _putenv_s("BEELLAMA_MEDIA_MODEL_ROOTS", eroots.u8string().c_str());
#else
        setenv("BEELLAMA_MEDIA_MODEL_ROOTS", eroots.u8string().c_str(), 1);
#endif
        const auto ecat = fs_svc.models(ews.u8string());
        assert(ecat.at("ok") == true && ecat.at("profiles").empty());
        assert(ecat.at("friendly_defaults_seeded") == false);
        assert(!fs::exists(ews / "media-profiles.json"));
#ifdef _WIN32
        _putenv_s("BEELLAMA_MEDIA_MODEL_ROOTS", "");
#else
        unsetenv("BEELLAMA_MEDIA_MODEL_ROOTS");
#endif
    }

    return 0;
}
