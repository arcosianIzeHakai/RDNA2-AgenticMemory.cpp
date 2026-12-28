#pragma once
#include "nlohmann/json.hpp"
#include <functional>
#include <string>

// Observe server-generated metadata on the private child connection without
// changing response bytes. Text in a model answer is never a receipt.
namespace server_visual_consumption {
class receipt_stream {
public:
    using sink = std::function<void(const nlohmann::json &)>;
    receipt_stream(bool sse, sink acknowledge) : sse_(sse), acknowledge_(std::move(acknowledge)) {}
    void feed(const std::string & bytes, bool more) {
        pending_ += bytes;
        if (sse_) {
            size_t end;
            while ((end = pending_.find('\n')) != std::string::npos) {
                const auto line = pending_.substr(0, end);
                if (line.rfind("data: ", 0) == 0) packet(line.substr(6));
                pending_.erase(0, end + 1);
            }
        } else if (!more) { packet(pending_); pending_.clear(); }
    }
private:
    void packet(const std::string & bytes) {
        try {
            const auto p = nlohmann::json::parse(bytes);
            if (!p.is_object() || !p.contains("timings") || !p.at("timings").is_object()) return;
            const auto & t = p.at("timings");
            if (!t.contains("visual_input_receipt")) return;
            const auto & r = t.at("visual_input_receipt");
            if (!r.is_object() || r.value("schema", 0) != 1 ||
                    !r.at("profile_id").is_string() || !r.at("conversation_id").is_string() ||
                    !r.at("branch_id").is_string() || !r.at("encoder_id").is_string() ||
                    r.at("encoder_id").get<std::string>().empty() || !r.at("image_ids").is_array()) return;
            for (const auto & image : r.at("image_ids")) if (!image.is_string()) return;
            acknowledge_(r);
        } catch (...) { /* Error or incomplete packets cannot prove evaluation. */ }
    }
    bool sse_;
    sink acknowledge_;
    std::string pending_;
};
}
