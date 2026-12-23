#include "chat-auto-parser.h"
#include "chat.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

static int checks = 0;
static void check(bool ok, const char * label) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
    ++checks;
}

static common_json tools() {
    return common_json::parse(R"json([
        {"type":"function","function":{"name":"read_text_file","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}},
        {"type":"function","function":{"name":"retrieve","description":"Retrieve a page","parameters":{"type":"object","properties":{"url":{"type":"string"}},"required":["url"]}}}
    ])json");
}

static std::string read_file(const char * path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error(std::string("cannot read ") + path);
    return std::string(std::istreambuf_iterator<char>(stream), {});
}

static common_chat_params generate(const std::string & source, bool parallel, bool required = false) {
    common_chat_template tmpl(source, "", "");
    autoparser::generation_params p;
    p.messages = common_json::parse(R"json([{"role":"user","content":"Perform the requested task."}])json");
    p.tools = tools();
    p.parallel_tool_calls = parallel;
    p.tool_choice = required ? COMMON_CHAT_TOOL_CHOICE_REQUIRED : COMMON_CHAT_TOOL_CHOICE_AUTO;
    p.add_generation_prompt = true;
    p.reasoning_format = COMMON_REASONING_FORMAT_NONE;
    return autoparser::peg_generator::generate_parser(tmpl, p);
}

static common_chat_msg parse(const common_chat_params & data, const std::string & text, bool partial = false) {
    common_chat_parser_params p(data);
    p.parser = data.parser;
    return common_chat_peg_parse(data.parser, common_chat_input(text), partial, p);
}

static bool rejected(const common_chat_params & data, const std::string & text) {
    try { (void) parse(data, text); return false; }
    catch (const std::exception &) { return true; }
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s glm-adapter.jinja qwen-template.jinja\n", argv[0]);
        return 2;
    }
    const auto glm_source = read_file(argv[1]);
    const auto qwen_source = read_file(argv[2]);
    const auto glm = generate(glm_source, false);

    // Synthetic regression strings for parser behavior. These do not validate
    // model factual correctness or reproduce a private chat payload.
    for (const std::string text : {
            "The challenge ID, computed tool result, and retrieved page title are: 12345, 42, and 'Welcome to the Challenge Page'.",
            "The file D:/fixture/challenge.txt does not exist. Please check the path and try again.",
            "The answer is complete.",
            "Use read_text_file to inspect the file."}) {
        const auto msg = parse(glm, text);
        check(msg.content == text, "GLM ordinary final text preserved");
        check(msg.tool_calls.empty(), "GLM ordinary final is not a tool call");
    }
    const std::string header = "read_text_file\n";
    const std::string glm_call = header + "{\"path\":\"D:/fixture.txt\"}";
    auto call = parse(glm, glm_call);
    check(call.tool_calls.size() == 1, "GLM valid native call retained");
    check(call.tool_calls[0].name == "read_text_file", "GLM native function name retained");
    check(common_json::parse(call.tool_calls[0].arguments).at("path") == "D:/fixture.txt", "GLM arguments retained");
    check(rejected(glm, header + "{not-json}"), "GLM malformed known tool call rejected");
    for (size_t i = 1; i < header.size(); ++i) {
        const auto msg = parse(glm, header.substr(0, i), true);
        check(msg.content.empty(), "GLM partial tool header withheld from ordinary text");
    }
    for (size_t i = header.size(); i < glm_call.size(); ++i) {
        const auto msg = parse(glm, glm_call.substr(0, i), true);
        check(msg.content.empty(), "GLM partial JSON call does not leak into text");
    }
    const auto glm_required = generate(glm_source, false, true);
    check(rejected(glm_required, "A plain final answer."), "GLM required-tool mode still rejects plain text");
    check(parse(glm_required, glm_call).tool_calls.size() == 1, "GLM required-tool valid call accepted");

    const std::string qwen_one = "<tool_call>\n{\"name\":\"read_text_file\",\"arguments\":{\"path\":\"D:/fixture.txt\"}}\n</tool_call>";
    const std::string qwen_two = qwen_one + "\n<tool_call>\n{\"name\":\"retrieve\",\"arguments\":{\"url\":\"https://example.com\"}}\n</tool_call>";
    const auto sequential = generate(qwen_source, false);
    check(parse(sequential, qwen_one).tool_calls.size() == 1, "Qwen sequential accepts one call");
    check(rejected(sequential, qwen_two), "Qwen sequential rejects second separate wrapper");
    check(parse(sequential, "Task completed.").content == "Task completed.", "Qwen sequential permits final text");
    const auto parallel = generate(qwen_source, true);
    check(parse(parallel, qwen_two).tool_calls.size() == 2, "Qwen parallel true retains two wrappers");
    autoparser::generation_params defaults;
    check(defaults.parallel_tool_calls, "parallel tool default remains true");
    for (size_t i = 1; i < qwen_one.size(); ++i) {
        const auto msg = parse(sequential, qwen_one.substr(0, i), true);
        check(msg.content.empty(), "Qwen partial tool output does not become ordinary text");
    }
    std::printf("PASS: %d real CPU parser assertions; no backend initialization, GPU, model or server started.\n", checks);
    return 0;
}
