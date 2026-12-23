#include "server-computer-use-overlay.h"

#if defined(_WIN32)

// winsock2.h must precede windows.h
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace server_computer_use_overlay {

namespace {

constexpr wchar_t kBorderClass[] = L"RDNA2ComputerUseBorder";
constexpr wchar_t kCursorClass[] = L"RDNA2ComputerUseCursor";
constexpr int     kBorderPx     = 6;
constexpr DWORD   kCursorHoldMs = 800;
constexpr DWORD   kIdleHideMs   = 5000;
constexpr DWORD   kRgbPollMs    = 1000;
constexpr COLORREF kKeyColor    = RGB(0, 0, 0);
constexpr COLORREF kDefaultBorderColor = RGB(30, 110, 255);
constexpr COLORREF kAgentColor = RGB(255, 140, 0);
constexpr int     kCursorSize  = 72;

struct shared_state {
    std::mutex              mu;
    std::condition_variable cv;
    bool     quit            = false;
    bool     action_pending  = false;
    bool     session_end     = false;
    int32_t  x = -1, y = -1;
    int32_t  shown_x = -1, shown_y = -1;
    ULONGLONG last_action_tick = 0;
    ULONGLONG cursor_hide_tick = 0;
    bool     border_visible  = false;
    bool     cursor_visible  = false;
    COLORREF border_color    = kDefaultBorderColor;
    bool     rgb_fallback_logged = false;
};

shared_state g_state;
std::thread  g_worker;
std::mutex   g_worker_mu;
std::once_flag g_start_once;

bool env_enabled() {
    const char * value = std::getenv("LLAMA_COMPUTER_USE_OVERLAY");
    if (value == nullptr || *value == '\0') return true;
    const std::string text(value);
    return text != "0" && text != "false" && text != "off" && text != "no";
}

// ---------------------------------------------------------------- color ---
int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

bool parse_hex_color(const std::string & text, COLORREF & out) {
    if (text.size() != 7 || text[0] != '#') return false;
    int values[6];
    for (int i = 0; i < 6; ++i) {
        values[i] = hex_digit(text[size_t(i) + 1]);
        if (values[i] < 0) return false;
    }
    out = RGB(values[0] * 16 + values[1], values[2] * 16 + values[3], values[4] * 16 + values[5]);
    return true;
}

struct byte_reader {
    const std::vector<uint8_t> & data;
    size_t at = 0;
    bool u32(uint32_t & out) {
        if (at + 4 > data.size()) return false;
        out = uint32_t(data[at]) | (uint32_t(data[at + 1]) << 8) |
              (uint32_t(data[at + 2]) << 16) | (uint32_t(data[at + 3]) << 24);
        at += 4;
        return true;
    }
    bool skip(uint32_t count) {
        if (at + count > data.size()) return false;
        at += count;
        return true;
    }
    bool string_skip() {
        uint32_t length = 0;
        return u32(length) && skip(length);
    }
};

bool recv_exact(SOCKET s, void * dst, size_t size) {
    auto * bytes = static_cast<char *>(dst);
    size_t got = 0;
    while (got < size) {
        const int n = recv(s, bytes + got, int(size - got), 0);
        if (n <= 0) return false;
        got += size_t(n);
    }
    return true;
}

bool send_u32(SOCKET s, uint32_t value) {
    uint8_t bytes[4] = { uint8_t(value), uint8_t(value >> 8), uint8_t(value >> 16), uint8_t(value >> 24) };
    return send(s, reinterpret_cast<const char *>(bytes), 4, 0) == 4;
}

// OpenRGB SDK client (protocol 4): handshake "OpenRGB" + u32 version, then
// request the controller count and each controller's LED values. The average
// of the lit LEDs is the synced color.
bool openrgb_color(COLORREF & out) {
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return false;
    struct wsa_guard { ~wsa_guard() { WSACleanup(); } } guard;
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return false;
    struct socket_guard { SOCKET s; ~socket_guard() { closesocket(s); } } close_guard{ s };
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(6742);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (connect(s, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) return false;
    DWORD timeout = 750;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char *>(&timeout), sizeof(timeout));

    if (send(s, "OpenRGB", 7, 0) != 7 || !send_u32(s, 4)) return false;
    auto request = [&](uint32_t device, uint32_t command) {
        return send_u32(s, device) && send_u32(s, command);
    };
    auto read_header = [&](uint32_t & device, uint32_t & command) {
        uint8_t header[8];
        if (!recv_exact(s, header, sizeof(header))) return false;
        device  = uint32_t(header[0]) | (uint32_t(header[1]) << 8) | (uint32_t(header[2]) << 16) | (uint32_t(header[3]) << 24);
        command = uint32_t(header[4]) | (uint32_t(header[5]) << 8) | (uint32_t(header[6]) << 16) | (uint32_t(header[7]) << 24);
        return true;
    };

    if (!request(0, 0)) return false; // REQUEST_CONTROLLER_COUNT
    uint32_t device = 0, command = 0, count = 0;
    uint8_t count_bytes[4];
    if (!read_header(device, command) || command != 0 || !recv_exact(s, count_bytes, 4)) return false;
    count = uint32_t(count_bytes[0]) | (uint32_t(count_bytes[1]) << 8) | (uint32_t(count_bytes[2]) << 16) | (uint32_t(count_bytes[3]) << 24);
    if (count == 0) return false;

    uint64_t sum_r = 0, sum_g = 0, sum_b = 0, lit = 0;
    const uint32_t probe = std::min<uint32_t>(count, 4);
    for (uint32_t d = 0; d < probe; ++d) {
        if (!request(d, 1)) return false; // REQUEST_CONTROLLER_DATA
        if (!read_header(device, command) || device != d || command != 1) return false;
        std::vector<uint8_t> payload;
        uint8_t buffer[4096];
        for (;;) {
            const int n = recv(s, reinterpret_cast<char *>(buffer), sizeof(buffer), 0);
            if (n > 0) { payload.insert(payload.end(), buffer, buffer + n); continue; }
            break;
        }
        byte_reader rd{ payload };
        for (int i = 0; i < 6; ++i) if (!rd.string_skip()) return false; // name, vendor, description, version, serial, location
        uint32_t modes = 0, active = 0;
        if (!rd.u32(modes) || !rd.u32(active)) return false;
        for (uint32_t m = 0; m < modes; ++m) {
            if (!rd.string_skip()) return false;
            for (int i = 0; i < 9; ++i) { uint32_t v; if (!rd.u32(v)) return false; } // value,flags,min,max,speed_min,speed_max,speed,colors_min,colors_max
            uint32_t colors = 0;
            if (!rd.u32(colors) || !rd.skip(colors * 4)) return false;
            uint32_t speeds = 0;
            if (rd.at < payload.size()) { if (!rd.u32(speeds) || !rd.skip(speeds * 4)) return false; }
        }
        uint32_t zones = 0;
        if (!rd.u32(zones)) return false;
        for (uint32_t z = 0; z < zones; ++z) {
            if (!rd.string_skip()) return false;
            uint32_t type = 0, leds_min = 0, leds_max = 0, leds_count = 0;
            if (!rd.u32(type) || !rd.u32(leds_min) || !rd.u32(leds_max) || !rd.u32(leds_count)) return false;
            if (type == 2) { // matrix zone: height, width, matrix leds
                uint32_t h = 0, w = 0, n = 0;
                if (!rd.u32(h) || !rd.u32(w) || !rd.u32(n)) return false;
            }
        }
        uint32_t leds = 0;
        if (!rd.u32(leds)) return false;
        for (uint32_t i = 0; i < leds; ++i) {
            if (!rd.string_skip()) return false;
            uint32_t value = 0;
            if (!rd.u32(value)) return false;
            const uint32_t r = (value >> 16) & 0xFF, g = (value >> 8) & 0xFF, b = value & 0xFF;
            if (r + g + b == 0) continue; // unlit
            sum_r += r; sum_g += g; sum_b += b; ++lit;
        }
    }
    if (lit == 0) return false;
    out = RGB(uint8_t(sum_r / lit), uint8_t(sum_g / lit), uint8_t(sum_b / lit));
    return true;
}

// Vendor SDK registry colors, only when stored plainly as a hex string.
bool vendor_registry_color(COLORREF & out) {
    struct probe { const wchar_t * path; const wchar_t * value; };
    static const probe probes[] = {
        { L"Software\\Corsair\\CUE\\CurrentColor", L"Color" },
        { L"Software\\Razer\\Synapse3\\Color",      L"Color" },
        { L"Software\\Corsair\\CUE4",              L"CurrentColor" },
    };
    for (const auto & p : probes) {
        HKEY key = nullptr;
        if (RegOpenKeyExW(HKEY_CURRENT_USER, p.path, 0, KEY_READ, &key) != ERROR_SUCCESS) continue;
        wchar_t text[64]{};
        DWORD size = sizeof(text), type = 0;
        const LSTATUS status = RegQueryValueExW(key, p.value, nullptr, &type, reinterpret_cast<LPBYTE>(text), &size);
        RegCloseKey(key);
        if (status != ERROR_SUCCESS || (type != REG_SZ && type != REG_EXPAND_SZ)) continue;
        std::string ascii;
        for (DWORD i = 0; text[i] != 0 && i < size / sizeof(wchar_t); ++i) {
            if (text[i] > 0x7f) { ascii.clear(); break; }
            ascii.push_back(char(text[i]));
        }
        if (parse_hex_color(ascii, out)) return true;
    }
    return false;
}

// The configured border color. LLAMA_COMPUTER_USE_BORDER_COLOR wins; with
// LLAMA_COMPUTER_USE_BORDER_RGB=auto the RGB software is consulted (OpenRGB,
// then plain vendor registry values), falling back to blue and logging once.
COLORREF resolve_border_color(bool & log_fallback) {
    log_fallback = false;
    COLORREF fixed = kDefaultBorderColor;
    if (const char * value = std::getenv("LLAMA_COMPUTER_USE_BORDER_COLOR")) {
        if (*value && parse_hex_color(value, fixed)) return fixed;
    }
    const char * rgb = std::getenv("LLAMA_COMPUTER_USE_BORDER_RGB");
    if (rgb == nullptr || std::string(rgb) != "auto") return fixed;
    COLORREF synced = kDefaultBorderColor;
    if (openrgb_color(synced)) return synced;
    if (vendor_registry_color(synced)) return synced;
    log_fallback = true;
    return kDefaultBorderColor;
}

void paint_border(HWND hwnd, COLORREF color) {
    RECT rc{};
    GetClientRect(hwnd, &rc);
    HDC dc = GetDC(hwnd);
    if (dc == nullptr) return;
    HBRUSH frame = CreateSolidBrush(color);
    HBRUSH hole  = CreateSolidBrush(kKeyColor);
    FillRect(dc, &rc, frame);
    RECT inner{ rc.left + kBorderPx, rc.top + kBorderPx, rc.right - kBorderPx, rc.bottom - kBorderPx };
    if (inner.right > inner.left && inner.bottom > inner.top) FillRect(dc, &inner, hole);
    DeleteObject(frame);
    DeleteObject(hole);
    ReleaseDC(hwnd, dc);
}

void paint_cursor(HWND hwnd) {
    RECT rc{};
    GetClientRect(hwnd, &rc);
    HDC dc = GetDC(hwnd);
    if (dc == nullptr) return;
    HBRUSH background = CreateSolidBrush(kKeyColor);
    FillRect(dc, &rc, background);
    DeleteObject(background);
    HPEN pen = CreatePen(PS_SOLID, 3, kAgentColor);
    HGDIOBJ old_pen = SelectObject(dc, pen);
    HGDIOBJ old_brush = SelectObject(dc, GetStockObject(NULL_BRUSH));
    Ellipse(dc, 6, 6, kCursorSize - 6, kCursorSize - 6);
    SelectObject(dc, old_brush);
    SelectObject(dc, old_pen);
    DeleteObject(pen);
    SetBkMode(dc, TRANSPARENT);
    SetTextColor(dc, kAgentColor);
    HFONT font = CreateFontW(20, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
            OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, DEFAULT_QUALITY, DEFAULT_PITCH, L"Consolas");
    HGDIOBJ old_font = SelectObject(dc, font);
    RECT text_rc{ 0, kCursorSize - 26, kCursorSize, kCursorSize };
    DrawTextW(dc, L"AI", -1, &text_rc, DT_CENTER | DT_SINGLELINE);
    SelectObject(dc, old_font);
    DeleteObject(font);
    ReleaseDC(hwnd, dc);
}

void worker_main() {
    const HINSTANCE hinst = GetModuleHandleW(nullptr);
    WNDCLASSW wc{};
    wc.lpfnWndProc   = DefWindowProcW;
    wc.hInstance     = hinst;
    wc.hCursor       = nullptr;
    wc.lpszClassName = kBorderClass;
    RegisterClassW(&wc);
    wc.lpszClassName = kCursorClass;
    RegisterClassW(&wc);

    const int vx = GetSystemMetrics(SM_XVIRTUALSCREEN);
    const int vy = GetSystemMetrics(SM_YVIRTUALSCREEN);
    const int vw = (std::max)(1, GetSystemMetrics(SM_CXVIRTUALSCREEN));
    const int vh = (std::max)(1, GetSystemMetrics(SM_CYVIRTUALSCREEN));

    const DWORD ex_style = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW;
    HWND border = CreateWindowExW(ex_style, kBorderClass, L"", WS_POPUP, vx, vy, vw, vh,
            nullptr, nullptr, hinst, nullptr);
    HWND cursor = CreateWindowExW(ex_style, kCursorClass, L"", WS_POPUP, 0, 0, kCursorSize, kCursorSize,
            nullptr, nullptr, hinst, nullptr);
    if (border == nullptr || cursor == nullptr) {
        if (border) DestroyWindow(border);
        if (cursor) DestroyWindow(cursor);
        return;
    }
    SetLayeredWindowAttributes(border, kKeyColor, 0, LWA_COLORKEY);
    SetLayeredWindowAttributes(cursor, kKeyColor, 0, LWA_COLORKEY);
    paint_cursor(cursor);

    COLORREF border_color = kDefaultBorderColor;
    ULONGLONG next_rgb_poll = 0;

    for (;;) {
        std::unique_lock<std::mutex> lock(g_state.mu);
        g_state.cv.wait_for(lock, std::chrono::milliseconds(50), [] {
            return g_state.quit || g_state.action_pending || g_state.session_end;
        });
        if (g_state.quit) break;
        const ULONGLONG now = GetTickCount64();

        if (g_state.action_pending) {
            g_state.action_pending = false;
            if (g_state.x >= 0 && g_state.y >= 0) {
                g_state.shown_x = g_state.x;
                g_state.shown_y = g_state.y;
            }
            const int32_t sx = g_state.shown_x, sy = g_state.shown_y;
            g_state.last_action_tick = now;
            g_state.cursor_hide_tick = now + kCursorHoldMs;
            lock.unlock();
            ShowWindow(border, SW_SHOWNOACTIVATE);
            // A layered window's surface must be painted after it is shown.
            paint_border(border, border_color);
            if (sx >= 0 && sy >= 0) {
                SetWindowPos(cursor, HWND_TOPMOST, sx - kCursorSize / 2, sy - kCursorSize / 2,
                        kCursorSize, kCursorSize, SWP_NOACTIVATE | SWP_SHOWWINDOW);
                ShowWindow(cursor, SW_SHOWNOACTIVATE);
                paint_cursor(cursor);
            }
            lock.lock();
            g_state.border_visible = true;
            g_state.cursor_visible = (sx >= 0 && sy >= 0);
            next_rgb_poll = 0;
        }
        if (g_state.session_end) {
            g_state.session_end = false;
            lock.unlock();
            ShowWindow(border, SW_HIDE);
            ShowWindow(cursor, SW_HIDE);
            lock.lock();
            g_state.border_visible = false;
            g_state.cursor_visible = false;
        }
        // 1 Hz RGB sync while the indication is visible; stopped when hidden.
        if (g_state.border_visible && now >= next_rgb_poll) {
            next_rgb_poll = now + kRgbPollMs;
            lock.unlock();
            bool log_fallback = false;
            const COLORREF resolved = resolve_border_color(log_fallback);
            bool log_once = false;
            {
                std::lock_guard<std::mutex> inner(g_state.mu);
                if (log_fallback && !g_state.rgb_fallback_logged) {
                    g_state.rgb_fallback_logged = true;
                    log_once = true;
                }
            }
            if (log_once) {
                // Logged once: no RGB source was readable (stderr reaches the server log).
                std::fprintf(stderr, "computer-use overlay: RGB sync unavailable, using the default border color\n");
            }
            if (resolved != border_color) {
                border_color = resolved;
                paint_border(border, border_color);
            }
            lock.lock();
            g_state.border_color = border_color;
        }
        if (g_state.cursor_visible && now >= g_state.cursor_hide_tick) {
            lock.unlock();
            ShowWindow(cursor, SW_HIDE);
            lock.lock();
            g_state.cursor_visible = false;
        }
        if (g_state.border_visible && now - g_state.last_action_tick >= kIdleHideMs) {
            lock.unlock();
            ShowWindow(border, SW_HIDE);
            lock.lock();
            g_state.border_visible = false;
        }
    }

    DestroyWindow(cursor);
    DestroyWindow(border);
}

void ensure_started() {
    std::call_once(g_start_once, [] {
        std::lock_guard<std::mutex> lock(g_worker_mu);
        // A late action after shutdown must not resurrect the worker.
        if (g_state.quit) return;
        g_worker = std::thread(worker_main);
    });
}

} // namespace

struct overlay::impl {};

overlay::overlay() : p(new impl) {}

overlay::~overlay() {
    {
        std::lock_guard<std::mutex> lock(g_state.mu);
        g_state.quit = true;
    }
    g_state.cv.notify_all();
    {
        std::lock_guard<std::mutex> lock(g_worker_mu);
        if (g_worker.joinable()) g_worker.join();
    }
    delete p;
}

overlay & overlay::instance() {
    static overlay singleton;
    return singleton;
}

bool overlay::enabled() const {
    return env_enabled();
}

void overlay::notify_action(int32_t x, int32_t y, const char * kind) {
    (void) kind;
    if (!enabled()) return;
    ensure_started();
    {
        std::lock_guard<std::mutex> lock(g_state.mu);
        g_state.action_pending = true;
        if (x >= 0 && y >= 0) { g_state.x = x; g_state.y = y; }
    }
    g_state.cv.notify_all();
}

void overlay::end_session() {
    bool running = false;
    {
        // The worker's own lifetime is guarded by g_worker_mu; reading
        // joinable() without it raced ensure_started()'s assignment.
        std::lock_guard<std::mutex> lock(g_worker_mu);
        running = g_worker.joinable();
    }
    if (running) {
        {
            std::lock_guard<std::mutex> lock(g_state.mu);
            g_state.session_end = true;
        }
        g_state.cv.notify_all();
    }
}

bool overlay::agent_cursor_position(int32_t & x, int32_t & y) const {
    std::lock_guard<std::mutex> lock(g_state.mu);
    x = g_state.shown_x;
    y = g_state.shown_y;
    return x >= 0 && y >= 0;
}

bool overlay::active() const {
    std::lock_guard<std::mutex> lock(g_state.mu);
    return g_state.border_visible;
}

} // namespace server_computer_use_overlay

#else

namespace server_computer_use_overlay {
struct overlay::impl {};
overlay::overlay() : p(nullptr) {}
overlay::~overlay() { delete p; }
overlay & overlay::instance() { static overlay singleton; return singleton; }
bool overlay::enabled() const { return false; }
void overlay::notify_action(int32_t, int32_t, const char *) {}
void overlay::end_session() {}
bool overlay::agent_cursor_position(int32_t & x, int32_t & y) const { x = y = -1; return false; }
bool overlay::active() const { return false; }
} // namespace server_computer_use_overlay

#endif
