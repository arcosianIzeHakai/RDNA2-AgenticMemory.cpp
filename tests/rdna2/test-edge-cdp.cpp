// 1181 Edge over CDP: drives a real installed Edge (headless) through the
// runtime's own EdgeCdpClient - target discovery, Page.navigate, Runtime.evaluate
// and Page.captureScreenshot - and skips cleanly when Edge is not installed.
#include "../../tools/server/server-os-ipc.h"

#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace server_os_ipc;

static unsigned checks = 0;
static void check(bool value, const char * what) {
    if (!value) { throw std::runtime_error(what); }
    ++checks;
}

static std::wstring find_edge() {
    if (const char * env = std::getenv("EDGE_PATH")) {
        const std::wstring wide(env, env + std::strlen(env));
        if (GetFileAttributesW(wide.c_str()) != INVALID_FILE_ATTRIBUTES) return wide;
    }
    for (const wchar_t * path : { L"C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
                                 L"C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe" }) {
        if (GetFileAttributesW(path) != INVALID_FILE_ATTRIBUTES) return path;
    }
    return {};
}

static uint16_t free_port() {
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return 0;
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    uint16_t port = 0;
    if (s != INVALID_SOCKET && bind(s, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0) {
        int len = sizeof(addr);
        if (getsockname(s, reinterpret_cast<sockaddr *>(&addr), &len) == 0) port = ntohs(addr.sin_port);
    }
    if (s != INVALID_SOCKET) closesocket(s);
    WSACleanup();
    return port;
}

static std::string ws_path_of(const nlohmann::json & targets, std::string & title) {
    for (const auto & t : targets) {
        if (!t.is_object() || t.value("type", std::string()) != "page") continue;
        const std::string url = t.value("webSocketDebuggerUrl", std::string());
        if (url.empty()) continue;
        const size_t slash = url.find('/', url.find("://") + 3);
        if (slash == std::string::npos) continue;
        title = t.value("title", std::string());
        return url.substr(slash);
    }
    return {};
}

static std::string eval_value(const nlohmann::json & response) {
    if (!response.is_object()) return {};
    const auto r = response.find("result");
    if (r == response.end() || !r->is_object() || !r->contains("result")) return {};
    const auto & inner = r->at("result");
    if (!inner.is_object() || !inner.contains("value")) return {};
    return inner.at("value").is_string() ? inner.at("value").get<std::string>() : inner.at("value").dump();
}

int main() {
    const std::wstring edge = find_edge();
    if (edge.empty()) {
        std::printf("SKIP edge_cdp: msedge.exe not found\n");
        return 0;
    }
    HANDLE job = nullptr;
    PROCESS_INFORMATION pi = {};
    try {
        const uint16_t port = free_port();
        check(port != 0, "free port");

        wchar_t temp[MAX_PATH] = {};
        GetTempPathW(MAX_PATH, temp);
        const std::wstring profile = std::wstring(temp) + L"rdna2-edge-cdp-" + std::to_wstring(GetCurrentProcessId());
        std::filesystem::create_directories(profile);

        std::wstring cmd = L"\"" + edge + L"\" --headless=new --disable-gpu --no-first-run "
                L"--no-default-browser-check --remote-debugging-port=" + std::to_wstring(port) +
                L" --user-data-dir=\"" + profile + L"\" about:blank";
        STARTUPINFOW si = {};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESHOWWINDOW;
        si.wShowWindow = SW_HIDE;
        std::vector<wchar_t> mutable_cmd(cmd.begin(), cmd.end());
        mutable_cmd.push_back(L'\0');

        job = CreateJobObjectW(nullptr, nullptr);
        if (job) {
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits = {};
            limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof(limits));
        }
        check(CreateProcessW(nullptr, mutable_cmd.data(), nullptr, nullptr, FALSE,
                CREATE_NO_WINDOW | CREATE_SUSPENDED, nullptr, nullptr, &si, &pi) != 0, "Edge launches");
        if (job) AssignProcessToJobObject(job, pi.hProcess);
        ResumeThread(pi.hThread);
        CloseHandle(pi.hThread);
        pi.hThread = nullptr;

        EdgeCdpClient cdp;
        nlohmann::json targets;
        std::string error;
        for (int i = 0; i < 60; ++i) {
            targets = cdp.list_targets(port, 500, &error);
            if (targets.is_array() && !targets.empty()) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
        check(targets.is_array() && !targets.empty(), "CDP target list is reachable");
        std::string title;
        const std::string ws_path = ws_path_of(targets, title);
        check(!ws_path.empty(), "a page target with a websocket path exists");
        std::printf("edge_cdp: port=%u page=%s ws=%s\n", unsigned(port), title.c_str(), ws_path.c_str());

        // Evaluate: the title and a DOM probe set from JS.
        const auto set_probe = cdp.send_cdp_command(ws_path, "Runtime.evaluate",
                {{"expression", "document.title='rdna2-cdp'; document.body.innerHTML='<h1 id=probe>edge-cdp-ok</h1>'; document.getElementById('probe').textContent"},
                 {"returnByValue", true}}, port, 3000, &error);
        check(eval_value(set_probe) == "edge-cdp-ok", "Runtime.evaluate returns the DOM probe");
        const auto get_title = cdp.send_cdp_command(ws_path, "Runtime.evaluate",
                {{"expression", "document.title"}, {"returnByValue", true}}, port, 3000, &error);
        check(eval_value(get_title) == "rdna2-cdp", "Runtime.evaluate reads the title back");

        // Navigate to a local file and read it back.
        const std::wstring page = profile + L"\\probe.html";
        {
            std::ofstream out(page, std::ios::binary | std::ios::trunc);
            out << "<!doctype html><title>file-page</title><p id=mark>navigated</p>";
        }
        std::string page_utf8;
        for (const wchar_t c : page) page_utf8.push_back(char(c)); // ASCII temp path
        std::string url = "file:///" + page_utf8;
        for (char & c : url) if (c == '\\') c = '/';
        const auto nav = cdp.send_cdp_command(ws_path, "Page.navigate", {{"url", url}}, port, 5000, &error);
        check(nav.contains("result") && !nav.contains("error"), "Page.navigate accepted");
        std::string seen;
        for (int i = 0; i < 40 && seen != "file-page:navigated"; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            const auto probe = cdp.send_cdp_command(ws_path, "Runtime.evaluate",
                    {{"expression", "document.title + ':' + (document.getElementById('mark') ? document.getElementById('mark').textContent : '')"},
                     {"returnByValue", true}}, port, 3000, &error);
            seen = eval_value(probe);
        }
        check(seen == "file-page:navigated", "the navigated file page is live");

        // Screenshot: a real PNG captured from the page.
        const auto shot = cdp.send_cdp_command(ws_path, "Page.captureScreenshot", {{"format", "png"}}, port, 10000, &error);
        std::string data;
        if (shot.is_object() && shot.contains("result") && shot["result"].is_object()) {
            data = shot["result"].value("data", std::string());
        }
        check(!data.empty(), "Page.captureScreenshot returns data");
        check(data.rfind("iVBORw0KGgo", 0) == 0, "the screenshot is a PNG (base64 magic)");
        check(data.size() > 100, "the screenshot has content");
        std::printf("edge_cdp: screenshot base64 bytes=%zu\n", data.size());

        // An invalid websocket path is refused by the client, not the browser.
        std::string refused;
        const auto bad = cdp.send_cdp_command("../evil", "Runtime.evaluate", {}, port, 200, &refused);
        check(bad.is_null() && !refused.empty(), "an invalid CDP path is refused");

        std::printf("PASS edge_cdp checks=%u real_edge=true\n", checks);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL edge_cdp checks=%u: %s\n", checks, e.what());
        if (job) TerminateJobObject(job, 1);
        if (pi.hProcess) CloseHandle(pi.hProcess);
        if (job) CloseHandle(job);
        return 1;
    }
    // Kill the whole Edge tree, then clean the profile.
    if (job) { TerminateJobObject(job, 1); CloseHandle(job); }
    if (pi.hProcess) CloseHandle(pi.hProcess);
    return 0;
}
