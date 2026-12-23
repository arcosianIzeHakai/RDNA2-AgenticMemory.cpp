#pragma once

#include <cstdint>

// Computer-use active indication and agent cursor (owner requirement, like
// the blue border other assistants show while driving the desktop).
//
// The overlay is part of the runtime behavior, not a standalone tool: while the
// runtime drives the desktop it shows a 6-px border around the virtual screen
// and places an agent cursor (orange ring + "AI" label) at every acted
// position. Both windows are layered, topmost, click-through and
// non-activating, so they never intercept or block human input.
//
// On by default; LLAMA_COMPUTER_USE_OVERLAY=0 disables it. The human cursor is
// saved and restored by the HID layer around every SendInput action, so the
// agent's position is shown by this overlay, not by hijacking the pointer.
namespace server_computer_use_overlay {

class overlay {
public:
    static overlay & instance();

    // Shows the active border and places the agent cursor at an acted
    // position (x < 0 keeps the last position, e.g. for key text).
    void notify_action(int32_t x, int32_t y, const char * kind);
    // Hides the indication immediately (session end / server shutdown).
    void end_session();
    bool enabled() const;

    // Test hooks: what the worker last showed.
    bool agent_cursor_position(int32_t & x, int32_t & y) const;
    bool active() const;

    overlay(const overlay &) = delete;
    overlay & operator=(const overlay &) = delete;
    ~overlay();

private:
    overlay();
    struct impl;
    impl * p;
};

} // namespace server_computer_use_overlay
