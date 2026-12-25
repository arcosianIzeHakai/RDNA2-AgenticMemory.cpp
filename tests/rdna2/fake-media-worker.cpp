
#include <nlohmann/json.hpp>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
using json = nlohmann::json;
namespace fs = std::filesystem;
static std::mutex output_mu;
static std::atomic<bool> cancelled{false}, busy{false}, loaded{false};
static std::thread task;
static void emit(const json & j) {
    std::lock_guard<std::mutex> lock(output_mu);
    std::cout << j.dump() << std::endl;
}
static void result(const std::string & id, bool ok, json artifacts=json::array(),
        json metrics=json::object(), json error=nullptr) {
    emit({{"protocol",1},{"id",id},{"event","result"},{"ok",ok},{"artifacts",artifacts},
        {"metrics",metrics},{"error",error}});
}
static void fail(const std::string & id, const std::string & code) {
    result(id,false,json::array(),json::object(),{{"code",code},{"message",code}});
}
static const unsigned char png[] = {137,80,78,71,13,10,26,10,0,0,0,13,73,72,68,82,0,0,0,1,0,0,0,1,8,2,0,0,0,144,119,83,222,0,0,0,12,73,68,65,84,120,156,99,80,104,120,0,0,2,68,1,129,113,194,198,177,0,0,0,0,73,69,78,68,174,66,96,130};
static void generate(std::string id, json p) {
    try {
        emit({{"protocol",1},{"id",id},{"event","progress"},{"stage","sampling"},{"current",0},{"total",1}});
        const auto prompt=p.at("prompt").get<std::string>();
        if (prompt=="fixture:slow") {
            for (int i=0; i<500 && !cancelled; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (prompt=="fixture:hang") {
            // Ignores cancellation so the host grace/timeout kill path is exercised.
            for (int i=0; i<6000; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (cancelled) { fail(id,"cancelled"); busy=false; return; }
        if (prompt=="fixture:fail") { fail(id,"fixture_failure"); busy=false; return; }
        auto root=fs::u8path(p.at("output_root").get<std::string>());
        fs::create_directories(root);
        auto path=root/"fixture.png";
        std::ofstream f(path,std::ios::binary);
        f.write(reinterpret_cast<const char *>(png),sizeof(png)); f.close();
        if (!f) throw std::runtime_error("write failed");
        auto seed=p.value("seed",int64_t(123));
        json artifact={{"path",path.u8string()},{"mime","image/png"},{"sha256","fd791fd76f62bb47978d649ef8b069fd89aa5db6b874ed6670ccc1fe4b8f5f57"},
            {"width",1},{"height",1},{"frames",1},{"seed",seed},{"settings",{{"fixture",true}}}};
        result(id,true,json::array({artifact}));
    } catch (const std::exception &) { fail(id,"fixture_exception"); }
    busy=false;
}
int main() {
#ifdef _WIN32
    _setmode(_fileno(stdin),_O_BINARY); _setmode(_fileno(stdout),_O_BINARY);
#endif
    std::string line;
    while (std::getline(std::cin,line)) {
        std::string id;
        try {
            auto j=json::parse(line); id=j.at("id").get<std::string>();
            if (j.at("protocol")!=1) { fail(id,"protocol"); continue; }
            auto cmd=j.at("command").get<std::string>();
            auto p=j.value("params",json::object());
            if (cmd=="health") result(id,true,json::array(),{{"backend","hip"},{"architecture","gfx1030"},
                {"fingerprint",{{"available",true},{"fixture",true}}}});
            else if (cmd=="status") result(id,true,json::array(),{{"resident",loaded.load()},
                {"stage",busy ? "sampling" : "idle"},{"cache",{{"mode","disabled"},{"hits",0},{"misses",0}}}});
            else if (cmd=="cancel") {
                bool match=busy && p.value("target_id",std::string())=="generate";
                if (match) cancelled=true;
                result(id,true,json::array(),{{"cancelled",match}});
            } else if (cmd=="shutdown") {
                cancelled=true; if (task.joinable()) task.join(); result(id,true); return 0;
            } else if (cmd=="load_model") {
                if (p.at("profile").value("id",std::string())=="fixture-fail-load") fail(id,"fixture_load_failure");
                else { loaded=true; result(id,true); }
            } else if (cmd=="unload_model") {
                if (task.joinable()) task.join(); loaded=false; result(id,true);
            } else if (cmd=="generate_image" || cmd=="generate_video") {
                if (!loaded || busy.exchange(true)) { fail(id,"not_ready"); continue; }
                if (task.joinable()) task.join();
                cancelled=false; task=std::thread(generate,id,p);
            } else fail(id,"unknown_command");
        } catch (const std::exception &) { fail(id,"invalid_request"); }
    }
    cancelled=true; if (task.joinable()) task.join(); return 0;
}
