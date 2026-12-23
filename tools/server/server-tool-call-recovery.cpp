#include "server-tool-call-recovery.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <set>
#include <utility>

namespace server_tool_call_recovery {

namespace {

std::string trim(const std::string & value) {
    size_t begin = 0;
    size_t end = value.size();
    while (begin < end && std::isspace((unsigned char) value[begin])) ++begin;
    while (end > begin && std::isspace((unsigned char) value[end - 1])) --end;
    return value.substr(begin, end - begin);
}

bool parse_json(const std::string & text, nlohmann::json & out) {
    try {
        out = nlohmann::json::parse(text);
        return true;
    } catch (...) {
        return false;
    }
}

// Replaces every byte that is not part of a valid UTF-8 sequence with '?'.
// JSON serialization rejects invalid UTF-8, and model output is not trusted.
std::string sanitize_utf8(const std::string & value) {
    std::string out;
    out.reserve(value.size());
    size_t i = 0;
    while (i < value.size()) {
        const unsigned char c = (unsigned char) value[i];
        size_t length = 0;
        if (c < 0x80) length = 1;
        else if ((c & 0xe0) == 0xc0) length = 2;
        else if ((c & 0xf0) == 0xe0) length = 3;
        else if ((c & 0xf8) == 0xf0) length = 4;
        bool valid = length > 0 && i + length <= value.size();
        if (valid) {
            for (size_t k = 1; k < length; ++k) {
                if (((unsigned char) value[i + k] & 0xc0) != 0x80) {
                    valid = false;
                    break;
                }
            }
        }
        if (valid) {
            out.append(value, i, length);
            i += length;
        } else {
            out += '?';
            ++i;
        }
    }
    return out;
}

// Decodes the XML entities models emit inside parameter values.
std::string decode_entities(const std::string & value) {
    std::string out;
    out.reserve(value.size());
    size_t i = 0;
    while (i < value.size()) {
        if (value[i] == '&') {
            const size_t semi = value.find(';', i);
            if (semi != std::string::npos && semi - i <= 10) {
                const std::string entity = value.substr(i + 1, semi - i - 1);
                std::string decoded;
                if (entity == "lt") decoded = "<";
                else if (entity == "gt") decoded = ">";
                else if (entity == "amp") decoded = "&";
                else if (entity == "quot") decoded = "\"";
                else if (entity == "apos") decoded = "'";
                else if (!entity.empty() && entity[0] == '#') {
                    const bool hex = entity.size() > 1 && (entity[1] == 'x' || entity[1] == 'X');
                    const std::string digits = entity.substr(hex ? 2 : 1);
                    if (!digits.empty() && digits.find_first_not_of(hex ? "0123456789abcdefABCDEF" : "0123456789") == std::string::npos) {
                        const unsigned long code = std::strtoul(digits.c_str(), nullptr, hex ? 16 : 10);
                        if (code >= 0x20 && code <= 0x10ffff) {
                            // UTF-8 encode the code point.
                            if (code < 0x80) decoded += (char) code;
                            else if (code < 0x800) {
                                decoded += (char) (0xc0 | (code >> 6));
                                decoded += (char) (0x80 | (code & 0x3f));
                            } else if (code < 0x10000) {
                                decoded += (char) (0xe0 | (code >> 12));
                                decoded += (char) (0x80 | ((code >> 6) & 0x3f));
                                decoded += (char) (0x80 | (code & 0x3f));
                            } else {
                                decoded += (char) (0xf0 | (code >> 18));
                                decoded += (char) (0x80 | ((code >> 12) & 0x3f));
                                decoded += (char) (0x80 | ((code >> 6) & 0x3f));
                                decoded += (char) (0x80 | (code & 0x3f));
                            }
                        }
                    }
                }
                if (!decoded.empty()) {
                    out += decoded;
                    i = semi + 1;
                    continue;
                }
            }
        }
        out += value[i++];
    }
    return out;
}

void replace_all(std::string & text, const std::string & from, const std::string & to) {
    size_t at = 0;
    while ((at = text.find(from, at)) != std::string::npos) {
        text.replace(at, from.size(), to);
        at += to.size();
    }
}

// Conservative JSON repair for model-authored argument blobs:
// smart quotes, single-quoted strings, Python literals, trailing commas and
// raw control characters inside strings. It never invents structure.
std::string repair_json(const std::string & raw) {
    std::string text = raw;
    replace_all(text, "\xe2\x80\x9c", "\"");
    replace_all(text, "\xe2\x80\x9d", "\"");
    replace_all(text, "\xe2\x80\x98", "'");
    replace_all(text, "\xe2\x80\x99", "'");

    std::string out;
    out.reserve(text.size());
    bool in_string = false;
    char quote = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (in_string) {
            if (c == '\\' && i + 1 < text.size()) {
                out += c;
                out += text[++i];
                continue;
            }
            if (c == quote) {
                out += '"';
                in_string = false;
                continue;
            }
            if (c == '\n') { out += "\\n"; continue; }
            if (c == '\r') { out += "\\r"; continue; }
            if (c == '\t') { out += "\\t"; continue; }
            if (quote == '\'' && c == '"') { out += "\\\""; continue; }
            out += c;
            continue;
        }
        if (c == '"' || c == '\'') {
            in_string = true;
            quote = c;
            out += '"';
            continue;
        }
        // Python literals outside strings.
        auto literal = [&](const char * word, const char * replacement) -> bool {
            const size_t length = std::strlen(word);
            if (text.compare(i, length, word) != 0) return false;
            const bool before_ok = i == 0 || !(std::isalnum((unsigned char) text[i - 1]) || text[i - 1] == '_');
            const bool after_ok = i + length >= text.size() ||
                    !(std::isalnum((unsigned char) text[i + length]) || text[i + length] == '_');
            if (!before_ok || !after_ok) return false;
            out += replacement;
            i += length - 1;
            return true;
        };
        if (literal("True", "true") || literal("False", "false") || literal("None", "null")) continue;
        out += c;
    }
    // Trailing commas before a closing bracket.
    std::string cleaned;
    cleaned.reserve(out.size());
    for (size_t i = 0; i < out.size(); ++i) {
        if (out[i] == ',') {
            size_t next = i + 1;
            while (next < out.size() && std::isspace((unsigned char) out[next])) ++next;
            if (next < out.size() && (out[next] == '}' || out[next] == ']')) continue;
        }
        cleaned += out[i];
    }
    return cleaned;
}

bool parse_json_lenient(const std::string & text, nlohmann::json & out) {
    if (parse_json(text, out)) return true;
    return parse_json(repair_json(text), out);
}

// Span of the first balanced JSON object/array at or after `from`. String-aware.
bool balanced_value(const std::string & text, size_t from, size_t & begin, size_t & end) {
    size_t start = from;
    while (start < text.size() && std::isspace((unsigned char) text[start])) ++start;
    if (start >= text.size()) return false;
    const char open = text[start];
    if (open != '{' && open != '[') return false;
    const char close = open == '{' ? '}' : ']';
    int depth = 0;
    bool in_string = false;
    for (size_t i = start; i < text.size(); ++i) {
        const char c = text[i];
        if (in_string) {
            if (c == '\\') { ++i; continue; }
            if (c == '"') in_string = false;
            continue;
        }
        if (c == '"') { in_string = true; continue; }
        if (c == open) ++depth;
        else if (c == close && --depth == 0) {
            begin = start;
            end = i + 1;
            return true;
        }
    }
    return false;
}

// A parameter value keeps its JSON type only when the whole trimmed value is
// exactly valid JSON (and not a bare string); otherwise it stays text.
nlohmann::json parameter_value(const std::string & raw) {
    const std::string text = trim(sanitize_utf8(decode_entities(raw)));
    nlohmann::json parsed;
    if (!text.empty() && parse_json_lenient(text, parsed) && !parsed.is_string()) {
        return parsed;
    }
    return text;
}

std::string normalize_name(std::string name) {
    name = trim(name);
    const std::string quotes = "\"'";
    if (name.size() >= 2 && quotes.find(name.front()) != std::string::npos && name.back() == name.front()) {
        name = trim(name.substr(1, name.size() - 2));
    }
    for (const char * prefix : {"functions.", "default_api."}) {
        const std::string p = prefix;
        while (name.rfind(p, 0) == 0) name = name.substr(p.size());
    }
    // Kimi and similar formats append a numeric call index: NAME:0.
    const size_t colon = name.rfind(':');
    if (colon != std::string::npos && colon + 1 < name.size() &&
            name.find_first_not_of("0123456789", colon + 1) == std::string::npos) {
        name = name.substr(0, colon);
    }
    return trim(name);
}

bool make_call(const std::string & raw_name, const nlohmann::json & args, common_chat_tool_call & out) {
    const std::string name = normalize_name(raw_name);
    if (name.empty()) return false;
    out.name = name;
    if (args.is_null()) out.arguments = "{}";
    else if (args.is_string()) out.arguments = normalize_arguments(args.get<std::string>());
    else out.arguments = normalize_arguments(args.dump());
    out.arguments_complete = true;
    return true;
}

bool make_call_text(const std::string & raw_name, const std::string & args_text, common_chat_tool_call & out) {
    const std::string name = normalize_name(raw_name);
    if (name.empty()) return false;
    out.name = name;
    out.arguments = normalize_arguments(args_text);
    out.arguments_complete = true;
    return true;
}

// Converts one JSON tool-call shape into a real call. Accepts
// {name|tool_name, arguments|parameters|args} and the OpenAI
// {function: {name, arguments}} envelope.
bool tool_call_from_json(const nlohmann::json & value, common_chat_tool_call & out) {
    if (!value.is_object()) return false;
    std::string name;
    nlohmann::json args = nlohmann::json();
    auto take = [&](const nlohmann::json & object) {
        if (!object.is_object()) return;
        if (name.empty()) {
            for (const char * key : {"name", "tool_name"}) {
                if (object.contains(key) && object.at(key).is_string()) {
                    name = object.at(key).get<std::string>();
                    break;
                }
            }
        }
        if (args.is_null()) {
            for (const char * key : {"arguments", "parameters", "args"}) {
                if (object.contains(key)) {
                    args = object.at(key);
                    break;
                }
            }
        }
    };
    take(value);
    if (value.contains("function")) take(value.at("function"));
    if (name.empty()) return false;
    return make_call(name, args, out);
}

std::vector<common_chat_tool_call> calls_from_json_value(const nlohmann::json & value) {
    std::vector<common_chat_tool_call> calls;
    if (value.is_array()) {
        for (const auto & item : value) {
            common_chat_tool_call call;
            if (tool_call_from_json(item, call)) calls.push_back(std::move(call));
        }
    } else {
        common_chat_tool_call call;
        if (tool_call_from_json(value, call)) calls.push_back(std::move(call));
    }
    return calls;
}


// <function=NAME> ... </function> with <parameter=KEY>VALUE</parameter> children.
std::vector<common_chat_tool_call> parse_function_blocks(const std::string & body) {
    std::vector<common_chat_tool_call> calls;
    size_t at = 0;
    while (true) {
        const size_t open = body.find("<function=", at);
        if (open == std::string::npos) break;
        const size_t name_end = body.find(">", open);
        if (name_end == std::string::npos) break;
        const std::string name = trim(body.substr(open + 10, name_end - open - 10));
        const size_t close = body.find("</function>", name_end + 1);
        const size_t body_end = close == std::string::npos ? body.size() : close;
        const std::string inner = body.substr(name_end + 1, body_end - name_end - 1);
        nlohmann::json args = nlohmann::json::object();
        size_t p = 0;
        while (true) {
            const size_t popen = inner.find("<parameter=", p);
            if (popen == std::string::npos) break;
            const size_t key_end = inner.find(">", popen);
            if (key_end == std::string::npos) break;
            const std::string key = trim(inner.substr(popen + 11, key_end - popen - 11));
            const size_t pclose = inner.find("</parameter>", key_end + 1);
            const size_t value_end = pclose == std::string::npos ? inner.size() : pclose;
            if (!key.empty()) {
                args[key] = parameter_value(inner.substr(key_end + 1, value_end - key_end - 1));
            }
            p = pclose == std::string::npos ? inner.size() : pclose + 12;
        }
        common_chat_tool_call call;
        if (!name.empty() && make_call(name, args, call)) calls.push_back(std::move(call));
        at = close == std::string::npos ? body.size() : close + 11;
    }
    return calls;
}

// GLM: <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>
std::vector<common_chat_tool_call> parse_glm_block(const std::string & body) {
    const size_t first_key = body.find("<arg_key>");
    if (first_key == std::string::npos) return {};
    const std::string name = trim(body.substr(0, first_key));
    nlohmann::json args = nlohmann::json::object();
    size_t p = first_key;
    while (true) {
        const size_t kopen = body.find("<arg_key>", p);
        if (kopen == std::string::npos) break;
        const size_t kclose = body.find("</arg_key>", kopen);
        if (kclose == std::string::npos) break;
        const std::string key = trim(body.substr(kopen + 9, kclose - kopen - 9));
        const size_t vopen = body.find("<arg_value>", kclose);
        if (vopen == std::string::npos) break;
        const size_t vclose = body.find("</arg_value>", vopen);
        if (vclose == std::string::npos) break;
        if (!key.empty()) {
            args[key] = parameter_value(body.substr(vopen + 11, vclose - vopen - 11));
        }
        p = vclose + 12;
    }
    std::vector<common_chat_tool_call> calls;
    common_chat_tool_call call;
    if (make_call(name, args, call)) calls.push_back(std::move(call));
    return calls;
}

// MiniMax and similar: an invoke block with a name attribute and child tags;
// a child is <parameter name=...>V</parameter> (M2) or <K>V</K> (M3). `prefix`
// names the family's tag namespace ("" for MiniMax, "atem:" for Muse).
std::vector<common_chat_tool_call> parse_invoke_blocks(const std::string & body, const std::string & prefix = "") {
    std::vector<common_chat_tool_call> calls;
    const char quote = char(34);
    const std::string invoke_open = std::string("<") + prefix + "invoke ";
    const std::string invoke_close = std::string("</") + prefix + "invoke>";
    const std::string name_attr = std::string("name") + '=' + quote;
    size_t at = 0;
    while (true) {
        const size_t open = body.find(invoke_open, at);
        if (open == std::string::npos) break;
        const size_t open_end = body.find(">", open);
        if (open_end == std::string::npos) break;
        const std::string head = body.substr(open, open_end - open);
        const size_t name_at = head.find(name_attr);
        if (name_at == std::string::npos) { at = open_end + 1; continue; }
        const size_t name_begin = name_at + name_attr.size();
        const size_t name_end = head.find(quote, name_begin);
        if (name_end == std::string::npos) { at = open_end + 1; continue; }
        const std::string name = head.substr(name_begin, name_end - name_begin);
        const size_t close = body.find(invoke_close, open_end);
        const size_t inner_end = close == std::string::npos ? body.size() : close;
        const std::string inner = body.substr(open_end + 1, inner_end - open_end - 1);
        nlohmann::json args = nlohmann::json::object();
        size_t p = 0;
        while (true) {
            const size_t tag_open = inner.find("<", p);
            if (tag_open == std::string::npos) break;
            const size_t tag_end = inner.find(">", tag_open);
            if (tag_end == std::string::npos) break;
            std::string tag = trim(inner.substr(tag_open + 1, tag_end - tag_open - 1));
            if (tag.empty() || tag[0] == '/') { p = tag_end + 1; continue; }
            std::string key = tag;
            const size_t attr = tag.find(name_attr);
            if (attr != std::string::npos) {
                const size_t value_begin = attr + name_attr.size();
                const size_t value_end = tag.find(quote, value_begin);
                if (value_end == std::string::npos) { p = tag_end + 1; continue; }
                key = tag.substr(value_begin, value_end - value_begin);
                tag = trim(tag.substr(0, attr));
            }
            const std::string close_tag = std::string("</") + tag + ">";
            const size_t value_close = inner.find(close_tag, tag_end + 1);
            if (value_close == std::string::npos) { p = tag_end + 1; continue; }
            if (!key.empty()) {
                args[key] = parameter_value(inner.substr(tag_end + 1, value_close - tag_end - 1));
            }
            p = value_close + close_tag.size();
        }
        common_chat_tool_call call;
        if (make_call(name, args, call)) calls.push_back(std::move(call));
        at = inner_end;
    }
    return calls;
}

// Dispatches a tool-call wrapper body across the families that reuse it.
std::vector<common_chat_tool_call> parse_tool_call_body(const std::string & body) {
    if (body.find("<function=") != std::string::npos) return parse_function_blocks(body);
    if (body.find("<arg_key>") != std::string::npos) return parse_glm_block(body);
    if (body.find("<invoke ") != std::string::npos) return parse_invoke_blocks(body);
    nlohmann::json value;
    if (parse_json_lenient(trim(body), value)) return calls_from_json_value(value);
    return {};
}

// Finds open/close marker pairs, parses each body, and removes only the blocks
// whose body produced calls.
template <typename Parse>
void consume_marked_blocks(std::string & content, const std::string & open, const std::string & close,
        Parse parse, std::vector<common_chat_tool_call> & calls) {
    std::string cleaned;
    size_t p = 0;
    while (true) {
        const size_t at = content.find(open, p);
        if (at == std::string::npos) {
            cleaned += content.substr(p);
            break;
        }
        const size_t close_at = content.find(close, at + open.size());
        if (close_at == std::string::npos) {
            cleaned += content.substr(p);
            break;
        }
        auto parsed = parse(content.substr(at + open.size(), close_at - at - open.size()));
        if (parsed.empty()) {
            cleaned += content.substr(p, close_at + close.size() - p);
        } else {
            cleaned += content.substr(p, at - p);
            for (auto & call : parsed) calls.push_back(std::move(call));
        }
        p = close_at + close.size();
    }
    content = cleaned;
}

// Marker matching for token-like delimiters. In `pattern`, '?' matches one
// separator (U+2581, '?' or '_') and '|' matches an ASCII or fullwidth bar,
// because templates and model output spell the same marker differently.
size_t match_marker(const std::string & text, size_t pos, const std::string & pattern) {
    size_t t = pos;
    for (size_t p = 0; p < pattern.size(); ++p) {
        if (t >= text.size()) return 0;
        const char pc = pattern[p];
        if (pc == '?') {
            if (text.compare(t, 3, "\xe2\x96\x81") == 0) { t += 3; continue; }
            if (text[t] == '?' || text[t] == '_') { ++t; continue; }
            return 0;
        }
        if (pc == '|') {
            if (text.compare(t, 3, "\xef\xbc\x9c") == 0) { t += 3; continue; }
            if (text[t] == '|') { ++t; continue; }
            return 0;
        }
        if (text[t] != pc) return 0;
        ++t;
    }
    return t - pos;
}

size_t find_marker(const std::string & text, size_t from, const std::string & pattern) {
    for (size_t i = from; i < text.size(); ++i) {
        if (match_marker(text, i, pattern)) return i;
    }
    return std::string::npos;
}

void consume_hermes(std::string & content, std::vector<common_chat_tool_call> & calls) {
    consume_marked_blocks(content, "<tool_call>", std::string("</") + "tool_call>",
            parse_tool_call_body, calls);
}

void consume_seed(std::string & content, std::vector<common_chat_tool_call> & calls) {
    consume_marked_blocks(content, "<seed:tool_call>", std::string("</") + "seed:tool_call>",
            parse_tool_call_body, calls);
}

void consume_minimax(std::string & content, std::vector<common_chat_tool_call> & calls) {
    consume_marked_blocks(content, "<minimax:tool_call>", std::string("</") + "minimax:tool_call>",
            [](const std::string & body) { return parse_invoke_blocks(body); }, calls);
}

// Unwrapped <function=...> blocks (Llama 3.x style without the wrapper).
void consume_function(std::string & content, std::vector<common_chat_tool_call> & calls) {
    if (content.find("<function=") == std::string::npos) return;
    auto parsed = parse_function_blocks(content);
    if (parsed.empty()) return;
    const std::string close_tag = std::string("</") + "function>";
    const std::string python_tag = "<|python_tag|>";
    std::string cleaned;
    size_t p = 0;
    while (true) {
        const size_t open = content.find("<function=", p);
        if (open == std::string::npos) {
            cleaned += content.substr(p);
            break;
        }
        // Llama 3.1 and Functionary v3.1 prefix the block with <|python_tag|>;
        // it belongs to the call we understood, so it goes too.
        size_t cut = open;
        size_t before = open;
        while (before > p && std::isspace((unsigned char) content[before - 1])) --before;
        if (before >= python_tag.size() &&
                content.compare(before - python_tag.size(), python_tag.size(), python_tag) == 0) {
            cut = before - python_tag.size();
        }
        cleaned += content.substr(p, cut - p);
        const size_t close = content.find(close_tag, open);
        if (close == std::string::npos) break;
        p = close + close_tag.size();
    }
    content = cleaned;
    for (auto & call : parsed) calls.push_back(std::move(call));
}

// DeepSeek: a calls section containing call blocks NAME<sep>ARGS.
void consume_deepseek(std::string & content, std::vector<common_chat_tool_call> & calls) {
    const std::string section_open = "<|tool?calls?begin|>";
    const std::string section_close = "<|tool?calls?end|>";
    const std::string call_open = "<|tool?call?begin|>";
    const std::string call_close = "<|tool?call?end|>";
    const std::string sep = "<|tool?sep|>";
    std::string cleaned;
    size_t p = 0;
    while (true) {
        const size_t at = find_marker(content, p, section_open);
        if (at == std::string::npos) {
            cleaned += content.substr(p);
            break;
        }
        const size_t at_len = match_marker(content, at, section_open);
        const size_t close = find_marker(content, at + at_len, section_close);
        if (close == std::string::npos) {
            cleaned += content.substr(p);
            break;
        }
        const size_t close_len = match_marker(content, close, section_close);
        const std::string section = content.substr(at + at_len, close - at - at_len);
        std::vector<common_chat_tool_call> section_calls;
        size_t q = 0;
        while (true) {
            const size_t copen = find_marker(section, q, call_open);
            if (copen == std::string::npos) break;
            const size_t copen_len = match_marker(section, copen, call_open);
            const size_t cclose = find_marker(section, copen + copen_len, call_close);
            if (cclose == std::string::npos) break;
            const size_t cclose_len = match_marker(section, cclose, call_close);
            const std::string body = section.substr(copen + copen_len, cclose - copen - copen_len);
            const size_t sep_at = find_marker(body, 0, sep);
            common_chat_tool_call call;
            if (sep_at != std::string::npos) {
                const size_t sep_len = match_marker(body, sep_at, sep);
                if (make_call_text(body.substr(0, sep_at), body.substr(sep_at + sep_len), call)) {
                    section_calls.push_back(std::move(call));
                }
            }
            q = cclose + cclose_len;
        }
        if (section_calls.empty()) {
            cleaned += content.substr(p, close + close_len - p);
        } else {
            cleaned += content.substr(p, at - p);
            for (auto & call : section_calls) calls.push_back(std::move(call));
        }
        p = close + close_len;
    }
    content = cleaned;
}

// Kimi: a tool-calls section of call blocks whose name carries a numeric id.
void consume_kimi(std::string & content, std::vector<common_chat_tool_call> & calls) {
    const std::string section_open = "<|tool_calls_section_begin|>";
    const std::string section_close = "<|tool_calls_section_end|>";
    const std::string call_open = "<|tool_call_begin|>";
    const std::string args_begin = "<|tool_call_argument_begin|>";
    const std::string call_close = "<|tool_call_end|>";
    std::string cleaned;
    size_t p = 0;
    while (true) {
        const size_t at = content.find(section_open, p);
        if (at == std::string::npos) {
            cleaned += content.substr(p);
            break;
        }
        const size_t close = content.find(section_close, at);
        if (close == std::string::npos) {
            cleaned += content.substr(p);
            break;
        }
        const std::string section = content.substr(at + section_open.size(),
                close - at - section_open.size());
        std::vector<common_chat_tool_call> section_calls;
        size_t q = 0;
        while (true) {
            const size_t copen = section.find(call_open, q);
            if (copen == std::string::npos) break;
            const size_t args_at = section.find(args_begin, copen);
            const size_t cclose = section.find(call_close, copen);
            if (args_at == std::string::npos || cclose == std::string::npos) break;
            const std::string name = section.substr(copen + call_open.size(),
                    args_at - copen - call_open.size());
            const std::string args = section.substr(args_at + args_begin.size(),
                    cclose - args_at - args_begin.size());
            common_chat_tool_call call;
            if (make_call_text(name, args, call)) section_calls.push_back(std::move(call));
            q = cclose + call_close.size();
        }
        if (section_calls.empty()) {
            cleaned += content.substr(p, close + section_close.size() - p);
        } else {
            cleaned += content.substr(p, at - p);
            for (auto & call : section_calls) calls.push_back(std::move(call));
        }
        p = close + section_close.size();
    }
    content = cleaned;
}

void consume_command_r(std::string & content, std::vector<common_chat_tool_call> & calls) {
    consume_marked_blocks(content, "<|START_ACTION|>", "<|END_ACTION|>",
            [](const std::string & body) {
                nlohmann::json value;
                if (!parse_json_lenient(trim(body), value)) return std::vector<common_chat_tool_call>();
                return calls_from_json_value(value);
            }, calls);
}

// Granite and similar: a marker followed by a bare JSON array.
void consume_granite(std::string & content, std::vector<common_chat_tool_call> & calls) {
    const std::string marker = "<|tool_call|>";
    std::string cleaned;
    size_t p = 0;
    while (true) {
        const size_t at = content.find(marker, p);
        if (at == std::string::npos) {
            cleaned += content.substr(p);
            break;
        }
        size_t begin = 0;
        size_t end = 0;
        nlohmann::json value;
        if (!balanced_value(content, at + marker.size(), begin, end) ||
                !parse_json_lenient(content.substr(begin, end - begin), value)) {
            cleaned += content.substr(p, at + marker.size() - p);
            p = at + marker.size();
            continue;
        }
        auto parsed = calls_from_json_value(value);
        if (parsed.empty()) {
            cleaned += content.substr(p, end - p);
            p = end;
            continue;
        }
        cleaned += content.substr(p, at - p);
        for (auto & call : parsed) calls.push_back(std::move(call));
        p = end;
    }
    content = cleaned;
}

// Mistral Nemo: [TOOL_CALLS][{name, arguments, id}].
void consume_mistral_nemo(std::string & content, std::vector<common_chat_tool_call> & calls) {
    const std::string marker = "[TOOL_CALLS]";
    std::string cleaned;
    size_t p = 0;
    while (true) {
        const size_t at = content.find(marker, p);
        if (at == std::string::npos) {
            cleaned += content.substr(p);
            break;
        }
        size_t start = at + marker.size();
        while (start < content.size() && std::isspace((unsigned char) content[start])) ++start;
        size_t begin = 0;
        size_t end = 0;
        nlohmann::json value;
        if (start >= content.size() || content[start] != '[' ||
                !balanced_value(content, start, begin, end) ||
                !parse_json_lenient(content.substr(begin, end - begin), value)) {
            cleaned += content.substr(p, start - p);
            p = start;
            continue;
        }
        auto parsed = calls_from_json_value(value);
        if (parsed.empty()) {
            cleaned += content.substr(p, end - p);
            p = end;
            continue;
        }
        cleaned += content.substr(p, at - p);
        for (auto & call : parsed) calls.push_back(std::move(call));
        p = end;
    }
    content = cleaned;
}

// Mistral Small: [TOOL_CALLS]NAME[ARGS]{json}[CALL_ID]id.
void consume_mistral_small(std::string & content, std::vector<common_chat_tool_call> & calls) {
    const std::string marker = "[TOOL_CALLS]";
    const std::string args_marker = "[ARGS]";
    const std::string id_marker = "[CALL_ID]";
    std::string cleaned;
    size_t p = 0;
    while (true) {
        const size_t at = content.find(marker, p);
        if (at == std::string::npos) {
            cleaned += content.substr(p);
            break;
        }
        const size_t args_at = content.find(args_marker, at);
        if (args_at == std::string::npos) {
            cleaned += content.substr(p);
            break;
        }
        size_t begin = 0;
        size_t end = 0;
        nlohmann::json value;
        if (!balanced_value(content, args_at + args_marker.size(), begin, end) ||
                !parse_json_lenient(content.substr(begin, end - begin), value)) {
            cleaned += content.substr(p, args_at + args_marker.size() - p);
            p = args_at + args_marker.size();
            continue;
        }
        std::string name = content.substr(at + marker.size(), args_at - at - marker.size());
        // Mistral Small 3.2 writes [CALL_ID]id before [ARGS]; older templates after it.
        std::string id;
        const size_t id_in_name = name.find(id_marker);
        if (id_in_name != std::string::npos) {
            id = trim(name.substr(id_in_name + id_marker.size()));
            name = name.substr(0, id_in_name);
        }
        size_t span_end = end;
        const size_t id_at = content.find(id_marker, end);
        if (id_at != std::string::npos) {
            size_t id_end = id_at + id_marker.size();
            while (id_end < content.size() && !std::isspace((unsigned char) content[id_end])) ++id_end;
            if (id.empty()) id = trim(content.substr(id_at + id_marker.size(), id_end - id_at - id_marker.size()));
            span_end = id_end;
        }
        common_chat_tool_call call;
        if (make_call(name, value, call)) {
            call.id = id;
            cleaned += content.substr(p, at - p);
            calls.push_back(std::move(call));
            p = span_end;
        } else {
            cleaned += content.substr(p, span_end - p);
            p = span_end;
        }
    }
    content = cleaned;
}

// Functionary: >>>NAME followed by a JSON argument object.
void consume_functionary(std::string & content, std::vector<common_chat_tool_call> & calls) {
    std::string cleaned;
    size_t p = 0;
    while (true) {
        const size_t at = content.find(">>>", p);
        if (at == std::string::npos) {
            cleaned += content.substr(p);
            break;
        }
        const size_t line_end = content.find('\n', at);
        if (line_end == std::string::npos) {
            cleaned += content.substr(p);
            break;
        }
        const std::string name = trim(content.substr(at + 3, line_end - at - 3));
        size_t begin = 0;
        size_t end = 0;
        nlohmann::json value;
        if (name.empty() || name == "all" || name.find(' ') != std::string::npos ||
                !balanced_value(content, line_end, begin, end) ||
                !parse_json_lenient(content.substr(begin, end - begin), value)) {
            cleaned += content.substr(p, line_end + 1 - p);
            p = line_end + 1;
            continue;
        }
        common_chat_tool_call call;
        if (!make_call(name, value, call)) {
            cleaned += content.substr(p, end - p);
            p = end;
            continue;
        }
        cleaned += content.substr(p, at - p);
        calls.push_back(std::move(call));
        p = end;
    }
    content = cleaned;
}

// Harmony XML arguments: <rfl:parameter name="KEY">\nVALUE\n</rfl:parameter>
// repeated. The grammar is the one documented in
// common/parsers/harmony-xml.cpp (PARAM_OPEN / PARAM_CLOSE): the value ends at
// the newline before the closing tag, a missing closing tag is tolerated up to
// the next parameter or the call end, and a value that is exactly JSON keeps
// its type (otherwise it stays the exact string).
bool parse_harmony_xml_args(const std::string & body, nlohmann::json & out) {
    static const std::string param_open  = "<rfl:parameter name=\"";
    static const std::string param_close = "\n</rfl:parameter>";
    if (body.rfind(param_open, 0) != 0) return false;
    out = nlohmann::json::object();
    size_t p = 0;
    while (p < body.size()) {
        if (body.compare(p, param_open.size(), param_open) != 0) return false;
        const size_t name_end = body.find("\">\n", p + param_open.size());
        if (name_end == std::string::npos) return false;
        const std::string key = body.substr(p + param_open.size(), name_end - p - param_open.size());
        if (key.empty()) return false;
        const size_t value_begin = name_end + 3;
        size_t value_end = body.find(param_close, value_begin);
        size_t next = std::string::npos;
        if (value_end == std::string::npos) {
            // tolerate the missing closing tag the parser accepts
            next = body.find(param_open, value_begin);
            value_end = next == std::string::npos ? body.size() : next;
        } else {
            next = value_end + param_close.size();
        }
        std::string value = body.substr(value_begin, value_end - value_begin);
        if (next == std::string::npos && !value.empty() && value.back() == '\n') value.pop_back();
        nlohmann::json typed;
        if (parse_json_lenient(value, typed) && !value.empty()) {
            out[key] = std::move(typed);
        } else {
            out[key] = value;
        }
        p = next;
    }
    return !out.empty();
}

// GPT-OSS / Harmony: <|start|>assistant [<|channel|>C] to=functions.NAME
// [<|constrain|>json|xml] <|message|>ARGS <|end|>
void consume_harmony(std::string & content, std::vector<common_chat_tool_call> & calls) {
    const std::string recipient = " to=functions.";
    const std::string message_marker = "<|message|>";
    const std::string end_marker = "<|end|>";
    std::string cleaned;
    size_t p = 0;
    while (true) {
        const size_t at = content.find(recipient, p);
        if (at == std::string::npos) {
            cleaned += content.substr(p);
            break;
        }
        size_t name_end = at + recipient.size();
        while (name_end < content.size()) {
            const unsigned char c = static_cast<unsigned char>(content[name_end]);
            if (std::isalnum(c) || c == '_' || c == '-' || c == '.') ++name_end;
            else break;
        }
        const std::string name = content.substr(at + recipient.size(), name_end - at - recipient.size());
        const size_t message_at = content.find(message_marker, name_end);
        if (name.empty() || message_at == std::string::npos) {
            cleaned += content.substr(p, name_end - p);
            p = name_end;
            continue;
        }
        size_t body_end = content.find(end_marker, message_at + message_marker.size());
        if (body_end == std::string::npos) body_end = content.size();
        const std::string body = content.substr(message_at + message_marker.size(),
                body_end - message_at - message_marker.size());
        common_chat_tool_call call;
        nlohmann::json xml_args;
        const bool xml_call = parse_harmony_xml_args(trim(body), xml_args) &&
                make_call(name, xml_args, call);
        if (!xml_call && !make_call_text(name, body, call)) {
            cleaned += content.substr(p, body_end - p);
            p = body_end;
            continue;
        }
        // Remove the whole envelope, including its <|start|>assistant header.
        size_t cut = at;
        const size_t start_at = content.rfind("<|start|>", at);
        if (start_at != std::string::npos && start_at >= p) cut = start_at;
        cleaned += content.substr(p, cut - p);
        calls.push_back(std::move(call));
        p = body_end;
        if (content.compare(p, end_marker.size(), end_marker) == 0) p += end_marker.size();
    }
    content = cleaned;
}

// GigaChat v3: <|message_sep|> function call <|role_sep|> {json name/arguments}
void consume_gigachat(std::string & content, std::vector<common_chat_tool_call> & calls) {
    const std::string marker = "function call<|role_sep|>";
    std::string cleaned;
    size_t p = 0;
    while (true) {
        const size_t at = content.find(marker, p);
        if (at == std::string::npos) {
            cleaned += content.substr(p);
            break;
        }
        size_t start = at + marker.size();
        while (start < content.size() && std::isspace((unsigned char) content[start])) ++start;
        size_t begin = 0;
        size_t end = 0;
        nlohmann::json value;
        if (!balanced_value(content, start, begin, end) ||
                !parse_json_lenient(content.substr(begin, end - begin), value)) {
            cleaned += content.substr(p, start - p);
            p = start;
            continue;
        }
        common_chat_tool_call call;
        if (!tool_call_from_json(value, call)) {
            cleaned += content.substr(p, end - p);
            p = end;
            continue;
        }
        size_t cut = at;
        const size_t separator = content.rfind("<|message_sep|>", at);
        if (separator != std::string::npos && separator >= p) cut = separator;
        cleaned += content.substr(p, cut - p);
        calls.push_back(std::move(call));
        p = end;
    }
    content = cleaned;
}

// Gemma function calling: a ```tool_code fenced block holding Python-style
// calls, e.g. print(default_api.get_weather(city="Paris", days=3)). The model
// emits a print() wrapper around one or more keyword calls.
size_t matching_paren(const std::string & text, size_t open) {
    int depth = 0;
    char quote = 0;
    bool escape = false;
    for (size_t i = open; i < text.size(); ++i) {
        const char c = text[i];
        if (quote) {
            if (escape) escape = false;
            else if (c == '\\') escape = true;
            else if (c == quote) quote = 0;
            continue;
        }
        if (c == '"' || c == '\'') { quote = c; continue; }
        if (c == '(' || c == '[' || c == '{') ++depth;
        else if (c == ')' || c == ']' || c == '}') {
            if (--depth == 0) return c == ')' ? i : std::string::npos;
        }
    }
    return std::string::npos;
}

std::vector<std::string> split_top_level(const std::string & text) {
    std::vector<std::string> parts;
    std::string current;
    int depth = 0;
    char quote = 0;
    bool escape = false;
    for (char c : text) {
        if (quote) {
            current += c;
            if (escape) escape = false;
            else if (c == '\\') escape = true;
            else if (c == quote) quote = 0;
            continue;
        }
        if (c == '"' || c == '\'') { quote = c; current += c; continue; }
        if (c == '(' || c == '[' || c == '{') ++depth;
        if (c == ')' || c == ']' || c == '}') --depth;
        if (c == ',' && depth == 0) { parts.push_back(current); current.clear(); continue; }
        current += c;
    }
    if (!trim(current).empty()) parts.push_back(current);
    return parts;
}

std::vector<common_chat_tool_call> parse_python_calls(const std::string & body) {
    std::vector<common_chat_tool_call> calls;
    size_t at = 0;
    while (true) {
        const size_t open = body.find('(', at);
        if (open == std::string::npos) break;
        size_t begin = open;
        while (begin > at && (std::isalnum((unsigned char) body[begin - 1]) ||
                body[begin - 1] == '_' || body[begin - 1] == '.')) --begin;
        const std::string name = trim(body.substr(begin, open - begin));
        const size_t close = matching_paren(body, open);
        if (close == std::string::npos) break;
        const std::string inner = body.substr(open + 1, close - open - 1);
        if (name == "print") {
            auto nested = parse_python_calls(inner);
            for (auto & call : nested) calls.push_back(std::move(call));
        } else if (!name.empty()) {
            nlohmann::json args = nlohmann::json::object();
            bool ok = true;
            for (const auto & part : split_top_level(inner)) {
                const size_t equals = part.find('=');
                if (equals == std::string::npos || part.find("==") != std::string::npos) { ok = false; continue; }
                const std::string key = trim(part.substr(0, equals));
                if (key.empty()) { ok = false; continue; }
                // Python literals: a quoted string is a string, not text with
                // quotes; numbers, True/False/None and containers keep type.
                const std::string raw = trim(part.substr(equals + 1));
                nlohmann::json value;
                args[key] = parse_json_lenient(raw, value) ? value : parameter_value(raw);
            }
            common_chat_tool_call call;
            if (ok && make_call(name, args, call)) calls.push_back(std::move(call));
        }
        at = close + 1;
    }
    return calls;
}

void consume_gemma(std::string & content, std::vector<common_chat_tool_call> & calls) {
    consume_marked_blocks(content, "```tool_code", "```", parse_python_calls, calls);
}

// --- newer template families (documented by their in-tree chat templates) ---

std::string tag_text(const std::string & text, const std::string & tag) {
    const std::string open = "<" + tag + ">";
    const std::string close = "</" + tag + ">";
    const size_t at = text.find(open);
    if (at == std::string::npos) return {};
    const size_t end = text.find(close, at + open.size());
    if (end == std::string::npos) return {};
    return trim(text.substr(at + open.size(), end - at - open.size()));
}

// MiniCPM5 wraps a multi-line parameter value in CDATA.
std::string unwrap_cdata(const std::string & raw) {
    const std::string text = trim(raw);
    if (text.size() >= 12 && text.compare(0, 9, "<![CDATA[") == 0 &&
            text.compare(text.size() - 3, 3, "]]>") == 0) {
        return text.substr(9, text.size() - 12);
    }
    return text;
}

// MiniCPM5: <function name="NAME"><param name="K">V</param></function>.
std::vector<common_chat_tool_call> parse_named_function(const std::string & block) {
    const std::string open = "<function name=\"";
    if (block.compare(0, open.size(), open) != 0) return {};
    const size_t name_end = block.find('"', open.size());
    if (name_end == std::string::npos) return {};
    const std::string name = block.substr(open.size(), name_end - open.size());
    const std::string param_open = "<param name=\"";
    const std::string param_close = "</param>";
    nlohmann::json args = nlohmann::json::object();
    size_t p = name_end;
    while (true) {
        const size_t kopen = block.find(param_open, p);
        if (kopen == std::string::npos) break;
        const size_t kname_end = block.find('"', kopen + param_open.size());
        if (kname_end == std::string::npos) break;
        const size_t key_end = block.find('>', kname_end);
        if (key_end == std::string::npos) break;
        const size_t vclose = block.find(param_close, key_end + 1);
        if (vclose == std::string::npos) break;
        const std::string key = block.substr(kopen + param_open.size(), kname_end - kopen - param_open.size());
        if (!key.empty()) {
            args[key] = parameter_value(unwrap_cdata(block.substr(key_end + 1, vclose - key_end - 1)));
        }
        p = vclose + param_close.size();
    }
    std::vector<common_chat_tool_call> calls;
    common_chat_tool_call call;
    if (make_call(name, args, call)) calls.push_back(std::move(call));
    return calls;
}

void consume_minicpm5(std::string & content, std::vector<common_chat_tool_call> & calls) {
    const std::string open = "<function name=\"";
    const std::string close_tag = "</function>";
    std::string cleaned;
    size_t p = 0;
    while (true) {
        const size_t at = content.find(open, p);
        if (at == std::string::npos) {
            cleaned += content.substr(p);
            break;
        }
        const size_t close = content.find(close_tag, at);
        if (close == std::string::npos) {
            cleaned += content.substr(p);
            break;
        }
        auto parsed = parse_named_function(content.substr(at, close + close_tag.size() - at));
        if (parsed.empty()) {
            cleaned += content.substr(p, close + close_tag.size() - p);
        } else {
            cleaned += content.substr(p, at - p);
            for (auto & call : parsed) calls.push_back(std::move(call));
        }
        p = close + close_tag.size();
    }
    content = cleaned;
}

// Muse (Glimmer and Spark): <atem:function_calls><atem:invoke name=...>.
void consume_muse(std::string & content, std::vector<common_chat_tool_call> & calls) {
    consume_marked_blocks(content, "<atem:function_calls>", std::string("</") + "atem:function_calls>",
            [](const std::string & body) { return parse_invoke_blocks(body, "atem:"); }, calls);
}

// Olala: <toolcalls><call id=...><name>N</name><arguments>{json}</arguments></call>.
std::vector<common_chat_tool_call> parse_olala_calls(const std::string & body) {
    std::vector<common_chat_tool_call> calls;
    const std::string open = "<call ";
    const std::string close_tag = "</call>";
    size_t at = 0;
    while (true) {
        const size_t begin = body.find(open, at);
        if (begin == std::string::npos) break;
        const size_t begin_end = body.find('>', begin);
        if (begin_end == std::string::npos) break;
        const size_t close = body.find(close_tag, begin_end);
        if (close == std::string::npos) break;
        const std::string inner = body.substr(begin_end + 1, close - begin_end - 1);
        const std::string name = tag_text(inner, "name");
        std::string arguments = tag_text(inner, "arguments");
        if (!name.empty()) {
            common_chat_tool_call call;
            if (make_call_text(name, arguments.empty() ? "{}" : arguments, call)) calls.push_back(std::move(call));
        }
        at = close + close_tag.size();
    }
    return calls;
}

void consume_olala(std::string & content, std::vector<common_chat_tool_call> & calls) {
    const size_t before = calls.size();
    consume_marked_blocks(content, "<toolcalls>", std::string("</") + "toolcalls>", parse_olala_calls, calls);
    if (calls.size() == before) return;
    // The tools channel that carried the calls is template markup around them.
    const std::string channel_open = "<|channel_start|>tools<|content|>";
    const std::string channel_close = "<|channel_end|>";
    size_t at = content.find(channel_open);
    while (at != std::string::npos) {
        const size_t close = content.find(channel_close, at);
        if (close == std::string::npos) break;
        if (trim(content.substr(at + channel_open.size(), close - at - channel_open.size())).empty()) {
            content.erase(at, close + channel_close.size() - at);
        }
        at = content.find(channel_open, at + 1);
    }
}

// Apertus: <|tools_prefix|>[{"NAME": {args}}, ...]<|tools_suffix|>.
std::vector<common_chat_tool_call> parse_apertus_calls(const std::string & body) {
    nlohmann::json value;
    if (!parse_json_lenient(trim(body), value)) return {};
    std::vector<common_chat_tool_call> calls;
    auto take = [&](const nlohmann::json & item) {
        if (!item.is_object()) return;
        for (auto it = item.begin(); it != item.end(); ++it) {
            common_chat_tool_call call;
            if (make_call(it.key(), it.value(), call)) calls.push_back(std::move(call));
        }
    };
    if (value.is_array()) {
        for (const auto & item : value) take(item);
    } else {
        take(value);
    }
    return calls;
}

void consume_apertus(std::string & content, std::vector<common_chat_tool_call> & calls) {
    consume_marked_blocks(content, "<|tools_prefix|>", "<|tools_suffix|>", parse_apertus_calls, calls);
}

// Inkling: <|message_model|>NAME<|content_invoke_tool_json|>
// {"name": ..., "args": {...}}<|end_message|>
void consume_inkling(std::string & content, std::vector<common_chat_tool_call> & calls) {
    const std::string model_marker = "<|message_model|>";
    const std::string json_marker = "<|content_invoke_tool_json|>";
    const std::string end_marker = "<|end_message|>";
    std::string cleaned;
    size_t p = 0;
    while (true) {
        const size_t at = content.find(model_marker, p);
        if (at == std::string::npos) {
            cleaned += content.substr(p);
            break;
        }
        const size_t name_begin = at + model_marker.size();
        const size_t json_at = content.find(json_marker, name_begin);
        if (json_at == std::string::npos) {
            cleaned += content.substr(p);
            break;
        }
        const std::string name = trim(content.substr(name_begin, json_at - name_begin));
        size_t begin = 0;
        size_t end = 0;
        nlohmann::json value;
        if (name.empty() || !balanced_value(content, json_at + json_marker.size(), begin, end) ||
                !parse_json_lenient(content.substr(begin, end - begin), value)) {
            cleaned += content.substr(p, json_at + json_marker.size() - p);
            p = json_at + json_marker.size();
            continue;
        }
        // The payload repeats the name; args (or arguments) holds the arguments.
        std::string call_name = name;
        nlohmann::json args;
        if (value.is_object()) {
            if (value.contains("name") && value.at("name").is_string()) {
                call_name = value.at("name").get<std::string>();
            }
            for (const char * key : {"args", "arguments"}) {
                if (value.contains(key)) {
                    args = value.at(key);
                    break;
                }
            }
        }
        common_chat_tool_call call;
        if (!make_call(call_name, args, call)) {
            cleaned += content.substr(p, end - p);
            p = end;
            continue;
        }
        cleaned += content.substr(p, at - p);
        calls.push_back(std::move(call));
        p = end;
        if (content.compare(p, end_marker.size(), end_marker) == 0) p += end_marker.size();
    }
    content = cleaned;
}

// K2 Horizon: one <ifm|tool_call> body is JSON {"name", "arguments"} or
// NAME followed by <ifm|arg_key>/<ifm|arg_type>/<ifm|arg_value> triples.
std::vector<common_chat_tool_call> parse_k2_horizon_call(const std::string & body) {
    const std::string text = trim(body);
    if (text.empty()) return {};
    if (text[0] == '{' || text[0] == '[') {
        nlohmann::json value;
        if (parse_json_lenient(text, value)) return calls_from_json_value(value);
        return {};
    }
    const size_t line_end = text.find('\n');
    const std::string name = trim(text.substr(0, line_end == std::string::npos ? text.size() : line_end));
    const std::string key_open = "<ifm|arg_key>";
    const std::string key_close = "</ifm|arg_key>";
    const std::string value_open = "<ifm|arg_value>";
    const std::string value_close = "</ifm|arg_value>";
    nlohmann::json args = nlohmann::json::object();
    size_t p = 0;
    while (true) {
        const size_t kopen = text.find(key_open, p);
        if (kopen == std::string::npos) break;
        const size_t kclose = text.find(key_close, kopen);
        if (kclose == std::string::npos) break;
        const size_t vopen = text.find(value_open, kclose);
        if (vopen == std::string::npos) break;
        const size_t vclose = text.find(value_close, vopen);
        if (vclose == std::string::npos) break;
        const std::string key = trim(text.substr(kopen + key_open.size(), kclose - kopen - key_open.size()));
        if (!key.empty()) {
            args[key] = parameter_value(text.substr(vopen + value_open.size(), vclose - vopen - value_open.size()));
        }
        p = vclose + value_close.size();
    }
    std::vector<common_chat_tool_call> calls;
    common_chat_tool_call call;
    if (make_call(name, args, call)) calls.push_back(std::move(call));
    return calls;
}

void consume_k2_horizon(std::string & content, std::vector<common_chat_tool_call> & calls) {
    consume_marked_blocks(content, "<ifm|tool_calls>", std::string("</") + "ifm|tool_calls>",
            [](const std::string & section) {
                std::vector<common_chat_tool_call> parsed;
                const std::string open = "<ifm|tool_call>";
                const std::string close = "</ifm|tool_call>";
                size_t p = 0;
                while (true) {
                    const size_t at = section.find(open, p);
                    if (at == std::string::npos) break;
                    const size_t end = section.find(close, at);
                    if (end == std::string::npos) break;
                    for (auto & call : parse_k2_horizon_call(
                                section.substr(at + open.size(), end - at - open.size()))) {
                        parsed.push_back(std::move(call));
                    }
                    p = end + close.size();
                }
                return parsed;
            }, calls);
}

// Gemma 4 literal syntax: unquoted keys, strings as <|"|>text<|"|>, containers
// as {...} / [...], other scalars as JSON. A plain JSON blob parses too.
struct gemma4_reader {
    const std::string & text;
    size_t pos = 0;

    explicit gemma4_reader(const std::string & t) : text(t) {}

    void skip() {
        while (pos < text.size() && std::isspace((unsigned char) text[pos])) ++pos;
    }

    bool value(nlohmann::json & out) {
        skip();
        if (pos >= text.size()) return false;
        const std::string quote = "<|\"|>";
        if (text.compare(pos, quote.size(), quote) == 0) {
            const size_t begin = pos + quote.size();
            const size_t end = text.find(quote, begin);
            if (end == std::string::npos) return false;
            out = text.substr(begin, end - begin);
            pos = end + quote.size();
            return true;
        }
        if (text[pos] == '{') {
            ++pos;
            out = nlohmann::json::object();
            while (true) {
                skip();
                if (pos < text.size() && text[pos] == '}') {
                    ++pos;
                    return true;
                }
                const size_t key_begin = pos;
                while (pos < text.size() && text[pos] != ':') ++pos;
                if (pos >= text.size()) return false;
                std::string key = trim(text.substr(key_begin, pos - key_begin));
                if (key.size() >= 2 && key.front() == '"' && key.back() == '"') {
                    key = key.substr(1, key.size() - 2);
                }
                ++pos; // ':'
                nlohmann::json item;
                if (!value(item)) return false;
                out[key] = item;
                skip();
                if (pos < text.size() && text[pos] == ',') {
                    ++pos;
                    continue;
                }
                if (pos < text.size() && text[pos] == '}') {
                    ++pos;
                    return true;
                }
                return false;
            }
        }
        if (text[pos] == '[') {
            ++pos;
            out = nlohmann::json::array();
            while (true) {
                skip();
                if (pos < text.size() && text[pos] == ']') {
                    ++pos;
                    return true;
                }
                nlohmann::json item;
                if (!value(item)) return false;
                out.push_back(item);
                skip();
                if (pos < text.size() && text[pos] == ',') {
                    ++pos;
                    continue;
                }
                if (pos < text.size() && text[pos] == ']') {
                    ++pos;
                    return true;
                }
                return false;
            }
        }
        const size_t begin = pos;
        while (pos < text.size() && text[pos] != ',' && text[pos] != '}' && text[pos] != ']') ++pos;
        const std::string token = trim(text.substr(begin, pos - begin));
        if (token.empty()) return false;
        nlohmann::json parsed;
        out = parse_json(token, parsed) ? parsed : nlohmann::json(token);
        return true;
    }
};

void consume_gemma4(std::string & content, std::vector<common_chat_tool_call> & calls) {
    const std::string open = "<|tool_call>call:";
    const std::string close = "<tool_call|>";
    std::string cleaned;
    size_t p = 0;
    while (true) {
        const size_t at = content.find(open, p);
        if (at == std::string::npos) {
            cleaned += content.substr(p);
            break;
        }
        const size_t name_begin = at + open.size();
        const size_t brace = content.find('{', name_begin);
        const size_t close_at = content.find(close, name_begin);
        if (brace == std::string::npos || (close_at != std::string::npos && close_at < brace)) {
            cleaned += content.substr(p, name_begin - p);
            p = name_begin;
            continue;
        }
        const std::string name = trim(content.substr(name_begin, brace - name_begin));
        gemma4_reader reader(content);
        reader.pos = brace;
        nlohmann::json args;
        common_chat_tool_call call;
        if (name.empty() || !reader.value(args) || !make_call(name, args, call)) {
            cleaned += content.substr(p, brace - p);
            p = brace;
            continue;
        }
        cleaned += content.substr(p, at - p);
        calls.push_back(std::move(call));
        p = reader.pos;
        if (content.compare(p, close.size(), close) == 0) p += close.size();
    }
    content = cleaned;
}

// LFM2.5: <|tool_call_start|>[NAME(k=v, ...), ...]<|tool_call_end|>.
void consume_lfm2(std::string & content, std::vector<common_chat_tool_call> & calls) {
    consume_marked_blocks(content, "<|tool_call_start|>", "<|tool_call_end|>", parse_python_calls, calls);
}

// MiniMax-M1: <tool_calls>{"name": ..., "arguments": ...} ...</tool_calls>.
std::vector<common_chat_tool_call> parse_json_sequence(const std::string & body) {
    std::vector<common_chat_tool_call> calls;
    size_t p = 0;
    while (p < body.size()) {
        size_t begin = 0;
        size_t end = 0;
        if (!balanced_value(body, p, begin, end)) break;
        nlohmann::json value;
        if (parse_json_lenient(body.substr(begin, end - begin), value)) {
            for (auto & call : calls_from_json_value(value)) calls.push_back(std::move(call));
        }
        p = end;
    }
    return calls;
}

void consume_minimax_m1(std::string & content, std::vector<common_chat_tool_call> & calls) {
    consume_marked_blocks(content, "<tool_calls>", std::string("</") + "tool_calls>", parse_json_sequence, calls);
}

// Nemotron v2: <TOOLCALL>[{"name": ..., "arguments": ...}]</TOOLCALL>.
void consume_nemotron_v2(std::string & content, std::vector<common_chat_tool_call> & calls) {
    consume_marked_blocks(content, "<TOOLCALL>", std::string("</") + "TOOLCALL>",
            [](const std::string & body) {
                nlohmann::json value;
                if (!parse_json_lenient(trim(body), value)) return std::vector<common_chat_tool_call>();
                return calls_from_json_value(value);
            }, calls);
}

// Firefunction v2: functools[{"name": ..., "arguments": ...}, ...].
void consume_firefunction(std::string & content, std::vector<common_chat_tool_call> & calls) {
    const std::string marker = "functools[";
    std::string cleaned;
    size_t p = 0;
    while (true) {
        const size_t at = content.find(marker, p);
        if (at == std::string::npos) {
            cleaned += content.substr(p);
            break;
        }
        size_t begin = 0;
        size_t end = 0;
        nlohmann::json value;
        if (!balanced_value(content, at + marker.size() - 1, begin, end) ||
                !parse_json_lenient(content.substr(begin, end - begin), value)) {
            cleaned += content.substr(p, at + marker.size() - p);
            p = at + marker.size();
            continue;
        }
        auto parsed = calls_from_json_value(value);
        if (parsed.empty()) {
            cleaned += content.substr(p, end - p);
            p = end;
            continue;
        }
        cleaned += content.substr(p, at - p);
        for (auto & call : parsed) calls.push_back(std::move(call));
        p = end;
    }
    content = cleaned;
}

std::string attribute(const std::string & head, const std::string & key) {
    const std::string needle = key + "=\"";
    const size_t at = head.find(needle);
    if (at == std::string::npos) return {};
    const size_t begin = at + needle.size();
    const size_t end = head.find('"', begin);
    return end == std::string::npos ? std::string() : head.substr(begin, end - begin);
}

// Kimi K3 XTML: <|open|>tools<|sep|> with <|open|>call tool="NAME" index="N"<|sep|>,
// <|open|>argument key="K" type="T"<|sep|>V<|close|>argument<|sep|> (or one
// <|open|>json type="object"<|sep|>{json}<|close|>json<|sep|> block), then
// <|close|>call<|sep|> and <|close|>tools<|sep|>.
void consume_kimi3(std::string & content, std::vector<common_chat_tool_call> & calls) {
    const std::string open_marker = "<|open|>";
    const std::string close_marker = "<|close|>";
    const std::string sep = "<|sep|>";
    std::string cleaned;
    size_t p = 0;
    while (true) {
        const size_t tools_at = content.find(open_marker + "tools" + sep, p);
        if (tools_at == std::string::npos) {
            cleaned += content.substr(p);
            break;
        }
        const std::string tools_close_tag = close_marker + "tools" + sep;
        const size_t tools_close = content.find(tools_close_tag, tools_at);
        if (tools_close == std::string::npos) {
            cleaned += content.substr(p);
            break;
        }
        const std::string section = content.substr(tools_at, tools_close - tools_at);
        std::vector<common_chat_tool_call> section_calls;
        size_t q = 0;
        const std::string call_close_tag = close_marker + "call" + sep;
        while (true) {
            const size_t call_at = section.find(open_marker + "call", q);
            if (call_at == std::string::npos) break;
            const size_t head_end = section.find(sep, call_at);
            if (head_end == std::string::npos) break;
            const std::string head = section.substr(call_at, head_end - call_at);
            const std::string name = attribute(head, "tool");
            const size_t call_close = section.find(call_close_tag, head_end);
            if (call_close == std::string::npos) break;
            const std::string body = section.substr(head_end + sep.size(),
                    call_close - head_end - sep.size());
            nlohmann::json args = nlohmann::json::object();
            const std::string json_close_tag = close_marker + "json" + sep;
            const size_t json_at = body.find(open_marker + "json");
            if (json_at != std::string::npos) {
                const size_t json_head_end = body.find(sep, json_at);
                const size_t json_close = body.find(json_close_tag, json_at);
                if (json_head_end != std::string::npos && json_close != std::string::npos) {
                    nlohmann::json value;
                    if (parse_json_lenient(trim(body.substr(json_head_end + sep.size(),
                                json_close - json_head_end - sep.size())), value)) {
                        args = value;
                    }
                }
            } else {
                const std::string arg_close_tag = close_marker + "argument" + sep;
                size_t j = 0;
                while (true) {
                    const size_t arg_at = body.find(open_marker + "argument", j);
                    if (arg_at == std::string::npos) break;
                    const size_t arg_head_end = body.find(sep, arg_at);
                    if (arg_head_end == std::string::npos) break;
                    const std::string arg_head = body.substr(arg_at, arg_head_end - arg_at);
                    const std::string key = attribute(arg_head, "key");
                    const std::string type = attribute(arg_head, "type");
                    const size_t arg_close = body.find(arg_close_tag, arg_head_end);
                    if (arg_close == std::string::npos) break;
                    const std::string raw = body.substr(arg_head_end + sep.size(),
                            arg_close - arg_head_end - sep.size());
                    if (!key.empty()) {
                        if (type == "string") {
                            args[key] = decode_entities(raw);
                        } else {
                            nlohmann::json value;
                            if (parse_json_lenient(trim(raw), value)) {
                                args[key] = value;
                            } else {
                                args[key] = trim(raw);
                            }
                        }
                    }
                    j = arg_close + arg_close_tag.size();
                }
            }
            common_chat_tool_call call;
            if (make_call(name, args, call)) section_calls.push_back(std::move(call));
            q = call_close + call_close_tag.size();
        }
        if (section_calls.empty()) {
            cleaned += content.substr(p, tools_close + tools_close_tag.size() - p);
        } else {
            cleaned += content.substr(p, tools_at - p);
            for (auto & call : section_calls) calls.push_back(std::move(call));
        }
        p = tools_close + tools_close_tag.size();
    }
    content = cleaned;
}

// DSML (DeepSeek V3.2/V4): <|DSML|function_calls> (V4: tool_calls) holding
// <|DSML|invoke name="NAME"> blocks with <|DSML|parameter name="K" string="true">
// children. The bars may be ASCII '|' or fullwidth U+FF5C.
size_t dsml_bar(const std::string & text, size_t pos) {
    if (text.compare(pos, 3, "\xef\xbc\x9c") == 0) return 3;
    if (pos < text.size() && text[pos] == '|') return 1;
    return 0;
}

struct dsml_tag {
    size_t begin = 0;
    size_t end = 0; // just past the tag name
    bool closing = false;
};

bool find_dsml_tag(const std::string & text, size_t from, const std::string & name, dsml_tag & out) {
    for (size_t i = from; i < text.size(); ++i) {
        if (text[i] != '<') continue;
        size_t p = i + 1;
        bool closing = false;
        if (p < text.size() && text[p] == '/') {
            closing = true;
            ++p;
        }
        const size_t bar = dsml_bar(text, p);
        if (bar == 0) continue;
        p += bar;
        if (text.compare(p, 4, "DSML") != 0) continue;
        p += 4;
        const size_t bar2 = dsml_bar(text, p);
        if (bar2 == 0) continue;
        p += bar2;
        if (text.compare(p, name.size(), name) != 0) continue;
        p += name.size();
        if (p < text.size() && text[p] != '>' && !std::isspace((unsigned char) text[p])) continue;
        out.begin = i;
        out.end = p;
        out.closing = closing;
        return true;
    }
    return false;
}

std::vector<common_chat_tool_call> parse_dsml_invokes(const std::string & body) {
    std::vector<common_chat_tool_call> calls;
    size_t p = 0;
    while (true) {
        dsml_tag invoke;
        if (!find_dsml_tag(body, p, "invoke", invoke) || invoke.closing) break;
        const size_t open_end = body.find('>', invoke.end);
        if (open_end == std::string::npos) break;
        const std::string name = attribute(body.substr(invoke.begin, open_end - invoke.begin), "name");
        dsml_tag invoke_close;
        if (!find_dsml_tag(body, open_end + 1, "invoke", invoke_close) || !invoke_close.closing) break;
        const size_t close_end = body.find('>', invoke_close.end);
        if (close_end == std::string::npos) break;
        const std::string inner = body.substr(open_end + 1, invoke_close.begin - open_end - 1);
        nlohmann::json args = nlohmann::json::object();
        size_t q = 0;
        while (true) {
            dsml_tag param;
            if (!find_dsml_tag(inner, q, "parameter", param) || param.closing) break;
            const size_t param_open_end = inner.find('>', param.end);
            if (param_open_end == std::string::npos) break;
            const std::string head = inner.substr(param.begin, param_open_end - param.begin);
            const std::string key = attribute(head, "name");
            const bool is_string = attribute(head, "string") == "true";
            dsml_tag param_close;
            if (!find_dsml_tag(inner, param_open_end + 1, "parameter", param_close) || !param_close.closing) break;
            const size_t param_close_end = inner.find('>', param_close.end);
            if (param_close_end == std::string::npos) break;
            const std::string raw = inner.substr(param_open_end + 1, param_close.begin - param_open_end - 1);
            if (!key.empty()) {
                if (is_string) {
                    args[key] = trim(sanitize_utf8(decode_entities(raw)));
                } else {
                    nlohmann::json value;
                    if (parse_json_lenient(trim(raw), value)) {
                        args[key] = value;
                    } else {
                        args[key] = trim(raw);
                    }
                }
            }
            q = param_close_end + 1;
        }
        common_chat_tool_call call;
        if (make_call(name, args, call)) calls.push_back(std::move(call));
        p = close_end + 1;
    }
    return calls;
}

void consume_dsml(std::string & content, std::vector<common_chat_tool_call> & calls) {
    const char * sections[] = {"function_calls", "tool_calls"};
    for (const char * section : sections) {
        std::string cleaned;
        size_t p = 0;
        while (true) {
            dsml_tag open;
            if (!find_dsml_tag(content, p, section, open) || open.closing) {
                cleaned += content.substr(p);
                break;
            }
            const size_t open_end = content.find('>', open.end);
            if (open_end == std::string::npos) {
                cleaned += content.substr(p);
                break;
            }
            dsml_tag close;
            if (!find_dsml_tag(content, open_end + 1, section, close) || !close.closing) {
                cleaned += content.substr(p);
                break;
            }
            const size_t close_end = content.find('>', close.end);
            if (close_end == std::string::npos) {
                cleaned += content.substr(p);
                break;
            }
            auto parsed = parse_dsml_invokes(content.substr(open_end + 1, close.begin - open_end - 1));
            if (parsed.empty()) {
                cleaned += content.substr(p, close_end + 1 - p);
            } else {
                cleaned += content.substr(p, open.begin - p);
                for (auto & call : parsed) calls.push_back(std::move(call));
            }
            p = close_end + 1;
        }
        content = cleaned;
    }
}

void consume_fenced_json(std::string & content, std::vector<common_chat_tool_call> & calls) {
    std::string cleaned;
    size_t p = 0;
    while (true) {
        const size_t open = content.find("```", p);
        if (open == std::string::npos) {
            cleaned += content.substr(p);
            break;
        }
        const size_t line_end = content.find('\n', open);
        if (line_end == std::string::npos) {
            cleaned += content.substr(p);
            break;
        }
        const std::string language = trim(content.substr(open + 3, line_end - open - 3));
        const size_t close = content.find("```", line_end + 1);
        if (close == std::string::npos) {
            cleaned += content.substr(p);
            break;
        }
        bool converted = false;
        if (language == "json" || language.empty()) {
            nlohmann::json value;
            if (parse_json_lenient(trim(content.substr(line_end + 1, close - line_end - 1)), value)) {
                auto parsed = calls_from_json_value(value);
                if (!parsed.empty()) {
                    cleaned += content.substr(p, open - p);
                    for (auto & call : parsed) calls.push_back(std::move(call));
                    p = close + 3;
                    converted = true;
                }
            }
        }
        if (!converted) {
            cleaned += content.substr(p, close + 3 - p);
            p = close + 3;
        }
    }
    content = cleaned;
}

void consume_whole_json(std::string & content, std::vector<common_chat_tool_call> & calls) {
    if (!calls.empty()) return;
    const std::string trimmed = trim(content);
    if (trimmed.empty()) return;
    nlohmann::json value;
    if (!parse_json_lenient(trimmed, value)) return;
    auto parsed = calls_from_json_value(value);
    if (parsed.empty()) return;
    content.clear();
    for (auto & call : parsed) calls.push_back(std::move(call));
}

} // namespace


result recover(const std::string & content_in, const std::string & family_hint) {
    result out;
    // JSON serialization rejects invalid UTF-8; sanitize once so no adapter can
    // feed a broken byte sequence into a JSON value.
    std::string content = sanitize_utf8(content_in);

    struct adapter {
        const char * family;
        void (*run)(std::string &, std::vector<common_chat_tool_call> &);
    };
    static const adapter adapters[] = {
        {"hermes", consume_hermes},
        {"seed", consume_seed},
        {"minimax", consume_minimax},
        {"llama_function", consume_function},
        {"deepseek", consume_deepseek},
        {"kimi", consume_kimi},
        {"command_r", consume_command_r},
        {"granite", consume_granite},
        {"mistral_nemo", consume_mistral_nemo},
        {"mistral", consume_mistral_small},
        {"functionary", consume_functionary},
        {"harmony", consume_harmony},
        {"gigachat", consume_gigachat},
        {"gemma", consume_gemma},
        {"minicpm5", consume_minicpm5},
        {"muse", consume_muse},
        {"olala", consume_olala},
        {"apertus", consume_apertus},
        {"inkling", consume_inkling},
        {"k2_horizon", consume_k2_horizon},
        {"gemma4", consume_gemma4},
        {"lfm2", consume_lfm2},
        {"dsml", consume_dsml},
        {"kimi3", consume_kimi3},
        {"minimax_m1", consume_minimax_m1},
        {"nemotron_v2", consume_nemotron_v2},
        {"firefunction", consume_firefunction},
    };
    // The hinted family runs first; the rest still run, so a wrong hint never
    // loses a call.
    for (const auto & a : adapters) {
        if (family_hint == a.family) a.run(content, out.calls);
    }
    for (const auto & a : adapters) {
        if (family_hint != a.family) a.run(content, out.calls);
    }
    consume_fenced_json(content, out.calls);
    consume_whole_json(content, out.calls);

    std::vector<common_chat_tool_call> unique;
    std::set<std::pair<std::string, std::string>> seen;
    for (auto & call : out.calls) {
        if (seen.insert({call.name, call.arguments}).second) unique.push_back(std::move(call));
    }
    out.calls = std::move(unique);
    out.remaining_content = trim(content);
    return out;
}

std::string normalize_arguments(const std::string & raw) {
    std::string text = trim(sanitize_utf8(raw));
    if (text.rfind("```", 0) == 0) {
        const size_t first_newline = text.find('\n');
        const size_t close = text.rfind("```");
        if (first_newline != std::string::npos && close != std::string::npos && close > first_newline) {
            text = trim(text.substr(first_newline + 1, close - first_newline - 1));
        }
    }
    nlohmann::json value;
    bool have = false;
    for (int round = 0; round < 3; ++round) {
        if (parse_json_lenient(text, value)) {
            have = true;
            if (value.is_string()) {
                text = trim(sanitize_utf8(value.get<std::string>()));
                have = false;
                continue;
            }
            break;
        }
        have = false;
        size_t begin = 0;
        size_t end = 0;
        if (balanced_value(text, 0, begin, end) && !(begin == 0 && end == text.size())) {
            text = text.substr(begin, end - begin);
            continue;
        }
        break;
    }
    if (!have) return nlohmann::json{{"input", text}}.dump();
    if (value.is_object()) return value.dump();
    return nlohmann::json{{"input", value}}.dump();
}

size_t merge_unique_calls(std::vector<common_chat_tool_call> & into, std::vector<common_chat_tool_call> from) {
    size_t added = 0;
    for (auto & call : from) {
        const std::string arguments = normalize_arguments(call.arguments);
        bool duplicate = false;
        for (const auto & existing : into) {
            if (existing.name == call.name && normalize_arguments(existing.arguments) == arguments) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) continue;
        into.push_back(std::move(call));
        ++added;
    }
    return added;
}

bool coerce_arguments_to_schema(const nlohmann::json & schema, nlohmann::json & arguments,
        std::string * changed_field) {
    if (!schema.is_object() || !arguments.is_object()) return false;
    if (!schema.contains("properties") || !schema.at("properties").is_object()) return false;
    const auto & properties = schema.at("properties");
    bool changed = false;
    for (auto it = arguments.begin(); it != arguments.end(); ++it) {
        if (!properties.contains(it.key()) || !it.value().is_string()) continue;
        const nlohmann::json & property = properties.at(it.key());
        if (!property.is_object()) continue;
        const std::string type = property.value("type", std::string());
        if (type.empty() || type == "string") continue;
        const std::string raw = trim(it.value().get<std::string>());
        if (raw.empty()) continue;
        nlohmann::json parsed;
        bool coerced = false;
        if (type == "integer" || type == "number") {
            if (!parse_json(raw, parsed) || !(parsed.is_number_integer() || parsed.is_number_float())) continue;
            if (type == "integer" && parsed.is_number_float()) {
                const double value = parsed.get<double>();
                if (std::floor(value) != value) continue;
                parsed = (int64_t) value;
            }
            it.value() = parsed;
            coerced = true;
        } else if (type == "boolean") {
            if (raw == "true" || raw == "false") {
                it.value() = raw == "true";
                coerced = true;
            } else if (raw == "1" || raw == "0") {
                it.value() = raw == "1";
                coerced = true;
            }
        } else if (type == "array" || type == "object") {
            if (parse_json(raw, parsed) && parsed.type_name() == type) {
                it.value() = parsed;
                coerced = true;
            }
        }
        if (coerced) {
            changed = true;
            if (changed_field && changed_field->empty()) *changed_field = it.key();
        }
    }
    return changed;
}

} // namespace server_tool_call_recovery
