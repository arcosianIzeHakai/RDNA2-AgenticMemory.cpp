// 1178-adjacent robustness: tool-call recovery from unrecognized markup and
// lenient schema coercion. Model-free.
#include "server-tool-call-recovery.h"

#include <cstdio>
#include <stdexcept>
#include <string>

using namespace server_tool_call_recovery;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static nlohmann::json args_of(const common_chat_tool_call & call) {
    return nlohmann::json::parse(call.arguments);
}

int main() {
    try {
        // Llama 3.x style: <function=...> with <parameter=...> children.
        {
            const std::string content =
                    "I will look that up.\n<tool_call>\n<function=archive_search>\n"
                    "<parameter=query>\nrocket unlock code\n</parameter>\n</function>\n</tool_call>\nDone.";
            const auto r = recover(content);
            CHECK(r.calls.size() == 1);
            CHECK(r.calls[0].name == "archive_search");
            CHECK(args_of(r.calls[0])["query"] == "rocket unlock code");
            CHECK(r.calls[0].arguments_complete);
            CHECK(r.remaining_content.find("<tool_call>") == std::string::npos);
            CHECK(r.remaining_content.find("I will look that up.") != std::string::npos);
        }
        // Hermes/Qwen style: JSON inside <tool_call>.
        {
            const auto r = recover(
                    "<tool_call>{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.txt\"}}</tool_call>");
            CHECK(r.calls.size() == 1);
            CHECK(r.calls[0].name == "read_file");
            CHECK(args_of(r.calls[0])["path"] == "a.txt");
            CHECK(r.remaining_content.empty());
        }
        // Arguments delivered as a JSON string.
        {
            const auto r = recover(
                    "<tool_call>{\"name\": \"read_file\", \"arguments\": \"{\\\"path\\\": \\\"b.txt\\\"}\"}</tool_call>");
            CHECK(r.calls.size() == 1);
            CHECK(args_of(r.calls[0])["path"] == "b.txt");
        }
        // OpenAI shape.
        {
            const auto r = recover(
                    "<tool_call>{\"function\": {\"name\": \"grep_search\", \"arguments\": {\"pattern\": \"x\"}}}</tool_call>");
            CHECK(r.calls.size() == 1);
            CHECK(r.calls[0].name == "grep_search");
            CHECK(args_of(r.calls[0])["pattern"] == "x");
        }
        // Unwrapped function block.
        {
            const auto r = recover(
                    "<function=load_skill><parameter=name>demo</parameter></function>");
            CHECK(r.calls.size() == 1);
            CHECK(r.calls[0].name == "load_skill");
            CHECK(args_of(r.calls[0])["name"] == "demo");
        }
        // Fenced JSON.
        {
            const auto r = recover(
                    "Sure:\n```json\n{\"name\": \"get_info\", \"arguments\": {}}\n```");
            CHECK(r.calls.size() == 1);
            CHECK(r.calls[0].name == "get_info");
            CHECK(r.remaining_content.find("```") == std::string::npos);
        }
        // Whole-content JSON array.
        {
            const auto r = recover(
                    "[{\"name\": \"a_tool\", \"arguments\": {\"x\": 1}}, {\"name\": \"b_tool\", \"parameters\": {\"y\": 2}}]");
            CHECK(r.calls.size() == 2);
            CHECK(r.calls[0].name == "a_tool");
            CHECK(r.calls[1].name == "b_tool");
            CHECK(args_of(r.calls[1])["y"] == 2);
        }
        // Unparseable markup stays in the content and produces no call.
        {
            const auto r = recover("<tool_call>not a call at all</tool_call>plain answer");
            CHECK(r.calls.empty());
            CHECK(r.remaining_content.find("<tool_call>not a call at all</tool_call>") != std::string::npos);
            CHECK(r.remaining_content.find("plain answer") != std::string::npos);
        }
        // Plain prose is untouched.
        {
            const auto r = recover("just a normal answer");
            CHECK(r.calls.empty());
            CHECK(r.remaining_content == "just a normal answer");
        }
        // Parameter values that are exactly JSON keep their type.
        {
            const auto r = recover(
                    "<tool_call><function=t><parameter=n>8</parameter><parameter=b>true</parameter>"
                    "<parameter=s>eight</parameter></function></tool_call>");
            CHECK(r.calls.size() == 1);
            CHECK(args_of(r.calls[0])["n"] == 8);
            CHECK(args_of(r.calls[0])["b"] == true);
            CHECK(args_of(r.calls[0])["s"] == "eight");
        }

        // Per-family wire formats: each supported family parses to a call and
        // its markup is removed.
        struct family_case {
            const char * family;
            const char * content;
        };
        const family_case families[] = {
            {"mistral_nemo", "[TOOL_CALLS][{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}, \"id\": \"abc123456\"}]"},
            {"mistral", "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}[CALL_ID]abc123456"},
            {"deepseek", "<|tool?calls?begin|><|tool?call?begin|>get_weather<|tool?sep|>{\"city\": \"Paris\"}<|tool?call?end|><|tool?calls?end|>"},
            {"kimi", "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\": \"Paris\"}<|tool_call_end|><|tool_calls_section_end|>"},
            {"command_r", "<|START_ACTION|>[{\"tool_call_id\": \"0\", \"tool_name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}]<|END_ACTION|>"},
            {"granite", "<|tool_call|>[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}]"},
            {"functionary", ">>>get_weather\n{\"city\": \"Paris\"}"},
            {"harmony", "<|start|>assistant to=functions.get_weather<|channel|>commentary<|constrain|>json<|message|>{\"city\": \"Paris\"}<|end|>"},
            {"gigachat", "<|message_sep|>\n\nfunction call<|role_sep|>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}"},
            {"gemma", "```tool_code\nprint(default_api.get_weather(city=\"Paris\", days=2))\n```"},
        };
        for (const auto & f : families) {
            const auto r = recover(f.content, f.family);
            CHECK(r.calls.size() == 1);
            CHECK(r.calls[0].name == "get_weather");
            CHECK(args_of(r.calls[0])["city"] == "Paris");
            CHECK(r.remaining_content.find("get_weather") == std::string::npos);
        }
        // Newer template families, sampled exactly as their in-tree chat
        // templates render them (models/templates/<family>.jinja).
        const family_case families_v2[] = {
            // openbmb-MiniCPM5-1B.jinja: <function name=...><param name=...>
            {"minicpm5", "<function name=\"get_weather\"><param name=\"city\">Paris</param></function>"},
            // muse-glimmer.jinja and muse-spark.jinja: ATEM invoke blocks
            {"muse", "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                     "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
                     "</atem:invoke>\n</atem:function_calls>"},
            // OVHaiLLM-Olala-v1.0-mini.jinja: a tools channel holding <toolcalls>
            {"olala", "<|channel_start|>tools<|content|><toolcalls>\n"
                      "<call id=\"call_0\"><name>get_weather</name>"
                      "<arguments>{\"city\": \"Paris\"}</arguments></call>\n"
                      "</toolcalls><|channel_end|>"},
            // swiss-ai-Apertus-v1.5.jinja: <|tools_prefix|>[{"NAME": args}]
            {"apertus", "<|tools_prefix|>[{\"get_weather\": {\"city\": \"Paris\"}}]<|tools_suffix|>"},
            // thinkingmachines-Inkling.jinja: <|message_model|>NAME
            // <|content_invoke_tool_json|>{"name": ..., "args": ...}
            {"inkling", "<|message_model|>get_weather<|content_invoke_tool_json|>"
                        "{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>"},
            // IFM-K2-Horizon.jinja: the JSON and the XML tool_call_format
            {"k2_horizon", "<ifm|tool_calls>\n<ifm|tool_call>{\"name\": \"get_weather\", "
                           "\"arguments\": {\"city\": \"Paris\"}}</ifm|tool_call>\n</ifm|tool_calls>"},
            {"k2_horizon", "<ifm|tool_calls>\n<ifm|tool_call>get_weather\n"
                           "<ifm|arg_key>city</ifm|arg_key>\n<ifm|arg_value>Paris</ifm|arg_value>\n"
                           "</ifm|tool_call>\n</ifm|tool_calls>"},
            // google-gemma-4-31B-it.jinja: call:NAME{key:<|"|>value<|"|>}
            {"gemma4", "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>,days:2}<tool_call|>"},
            // LFM2.5-8B-A1B.jinja: <|tool_call_start|>[NAME(k=v)]
            {"lfm2", "<|tool_call_start|>[get_weather(city='Paris', days=2)]<|tool_call_end|>"},
        };
        for (const auto & f : families_v2) {
            const auto r = recover(f.content, f.family);
            CHECK(r.calls.size() == 1);
            CHECK(r.calls[0].name == "get_weather");
            CHECK(args_of(r.calls[0])["city"] == "Paris");
            CHECK(r.remaining_content.find("get_weather") == std::string::npos);
        }
        // Typed values survive each family's own literal syntax.
        {
            const auto gemma4 = recover("<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>,days:2}<tool_call|>");
            CHECK(args_of(gemma4.calls[0])["days"] == 2);
            const auto lfm2 = recover("<|tool_call_start|>[get_weather(city='Paris', days=2)]<|tool_call_end|>");
            CHECK(args_of(lfm2.calls[0])["days"] == 2);
        }
        // MiniCPM5 wraps a multi-line value in CDATA.
        {
            const auto r = recover("<function name=\"echo\"><param name=\"note\">"
                    "<![CDATA[a < b & c]]></param></function>");
            CHECK(r.calls.size() == 1);
            CHECK(args_of(r.calls[0])["note"] == "a < b & c");
        }
        // Apertus lists several calls as single-key objects in one array.
        {
            const auto r = recover("<|tools_prefix|>[{\"a\": {\"x\": 1}}, {\"b\": {\"y\": 2}}]<|tools_suffix|>");
            CHECK(r.calls.size() == 2);
            CHECK(r.calls[0].name == "a");
            CHECK(r.calls[1].name == "b");
        }
        // Olala's tools channel is removed with its calls; prose outside stays.
        {
            const auto r = recover("Checking.\n<|channel_start|>tools<|content|><toolcalls>\n"
                    "<call id=\"call_0\"><name>get_weather</name><arguments>{\"city\": \"Paris\"}</arguments></call>\n"
                    "</toolcalls><|channel_end|>\nDone.");
            CHECK(r.calls.size() == 1);
            CHECK(r.remaining_content.find("<|channel_start|>") == std::string::npos);
            CHECK(r.remaining_content.find("Checking.") != std::string::npos);
            CHECK(r.remaining_content.find("Done.") != std::string::npos);
        }
        // K2 Horizon's typed XML form carries an arg_type tag the reader ignores.
        {
            const auto r = recover("<ifm|tool_calls>\n<ifm|tool_call>get_weather\n"
                    "<ifm|arg_key>city</ifm|arg_key>\n<ifm|arg_type>string</ifm|arg_type>\n"
                    "<ifm|arg_value>Paris</ifm|arg_value>\n</ifm|tool_call>\n</ifm|tool_calls>");
            CHECK(r.calls.size() == 1);
            CHECK(args_of(r.calls[0])["city"] == "Paris");
        }
        // DSML (deepseek-ai-DeepSeek-V3.2.jinja): a function_calls section with
        // invoke/parameter tags; string="false" parameters stay JSON typed.
        {
            const auto r = recover("<|DSML|function_calls>\n<|DSML|invoke name=\"get_weather\">\n"
                    "<|DSML|parameter name=\"city\" string=\"true\">Paris</|DSML|parameter>\n"
                    "<|DSML|parameter name=\"days\" string=\"false\">3</|DSML|parameter>\n"
                    "</|DSML|invoke>\n</|DSML|function_calls>");
            CHECK(r.calls.size() == 1);
            CHECK(r.calls[0].name == "get_weather");
            CHECK(args_of(r.calls[0])["city"] == "Paris");
            CHECK(args_of(r.calls[0])["days"] == 3);
            CHECK(r.remaining_content.empty());
        }
        // DSML spelled with fullwidth bars (as the V4 template detection shows)
        // and the V4 tool_calls section name.
        {
            const std::string bar = "\xef\xbc\x9c";
            const std::string tag = "<" + bar + "DSML" + bar;
            const std::string content = tag + "tool_calls>\n" + tag + "invoke name=\"t\">\n" +
                    tag + "parameter name=\"x\" string=\"false\">[1,2]</" + bar + "DSML" + bar + "parameter>\n" +
                    "</" + bar + "DSML" + bar + "invoke>\n</" + bar + "DSML" + bar + "tool_calls>";
            const auto r = recover(content);
            CHECK(r.calls.size() == 1);
            CHECK(args_of(r.calls[0])["x"] == nlohmann::json::array({1, 2}));
        }
        // Kimi K3 (Kimi-K3.jinja): XTML open/close tags with argument children.
        {
            const auto r = recover("<|open|>tools<|sep|><|open|>call tool=\"get_weather\" index=\"1\"<|sep|>"
                    "<|open|>argument key=\"city\" type=\"string\"<|sep|>Paris<|close|>argument<|sep|>"
                    "<|open|>argument key=\"days\" type=\"number\"<|sep|>2<|close|>argument<|sep|>"
                    "<|close|>call<|sep|><|close|>tools<|sep|>");
            CHECK(r.calls.size() == 1);
            CHECK(r.calls[0].name == "get_weather");
            CHECK(args_of(r.calls[0])["city"] == "Paris");
            CHECK(args_of(r.calls[0])["days"] == 2);
            CHECK(r.remaining_content.empty());
        }
        // Kimi K3 may carry the arguments as one json block instead.
        {
            const auto r = recover("<|open|>tools<|sep|><|open|>call tool=\"get_weather\" index=\"1\"<|sep|>"
                    "<|open|>json type=\"object\"<|sep|>{\"city\": \"Paris\"}<|close|>json<|sep|>"
                    "<|close|>call<|sep|><|close|>tools<|sep|>");
            CHECK(r.calls.size() == 1);
            CHECK(args_of(r.calls[0])["city"] == "Paris");
        }
        // Llama 3.1's <|python_tag|> wrapper goes with the function block it
        // introduces (meta-llama-Llama-3.1-8B-Instruct.jinja).
        {
            const auto r = recover("<|python_tag|><function=archive_search><parameter=query>rocket</parameter></function>");
            CHECK(r.calls.size() == 1);
            CHECK(r.calls[0].name == "archive_search");
            CHECK(r.remaining_content.find("<|python_tag|>") == std::string::npos);
        }
        // Mistral Small 3.2 writes [CALL_ID] before [ARGS]
        // (Mistral-Small-3.2-24B-Instruct-2506.jinja); the id stays on the call.
        {
            const auto r = recover("[TOOL_CALLS]get_weather[CALL_ID]abc123456[ARGS]{\"city\": \"Paris\"}");
            CHECK(r.calls.size() == 1);
            CHECK(r.calls[0].name == "get_weather");
            CHECK(r.calls[0].id == "abc123456");
            CHECK(args_of(r.calls[0])["city"] == "Paris");
            CHECK(r.remaining_content.empty());
        }
        // MiniMax-M1 (MiniMax-M1.jinja), Nemotron v2
        // (NVIDIA-Nemotron-Nano-v2.jinja) and Firefunction v2
        // (fireworks-ai-llama-3-firefunction-v2.jinja) each wrap JSON their own way.
        {
            const auto m1 = recover("<tool_calls>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_calls>");
            CHECK(m1.calls.size() == 1);
            CHECK(args_of(m1.calls[0])["city"] == "Paris");
            const auto nemotron = recover("<TOOLCALL>[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}]</TOOLCALL>");
            CHECK(nemotron.calls.size() == 1);
            CHECK(args_of(nemotron.calls[0])["city"] == "Paris");
            const auto firefunction = recover("functools[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}]");
            CHECK(firefunction.calls.size() == 1);
            CHECK(args_of(firefunction.calls[0])["city"] == "Paris");
            CHECK(firefunction.remaining_content.empty());
        }
        // A wrong hint never loses a call: the remaining adapters still run.
        {
            const auto r = recover("[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}[CALL_ID]abc123456", "kimi");
            CHECK(r.calls.size() == 1);
            CHECK(r.calls[0].name == "get_weather");
        }
        // DeepSeek markers spelled with a fullwidth bar (byte-built: the test
        // source stays ASCII).
        {
            const std::string bar = "\xef\xbc\x9c";
            const std::string content = "<" + bar + "tool?calls?begin" + bar + "><" + bar + "tool?call?begin" + bar +
                    ">t<" + bar + "tool?sep" + bar + ">{\"x\": 1}<" + bar + "tool?call?end" + bar + "><" +
                    bar + "tool?calls?end" + bar + ">";
            const auto r = recover(content);
            CHECK(r.calls.size() == 1);
            CHECK(r.calls[0].name == "t");
            CHECK(args_of(r.calls[0])["x"] == 1);
        }
        // Families that reuse an XML wrapper.
        {
            const auto r = recover("<tool_call>get_weather\n<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>");
            CHECK(r.calls.size() == 1);
            CHECK(r.calls[0].name == "get_weather");
            CHECK(args_of(r.calls[0])["city"] == "Paris");
            CHECK(r.remaining_content.empty());
        }
        {
            const std::string close_invoke = std::string("</") + "invoke>";
            const auto r = recover("<minimax:tool_call>\n<invoke name=\"get_weather\">\n" +
                    std::string("<parameter name=\"city\">Paris</parameter>\n") + close_invoke + "\n</minimax:tool_call>");
            CHECK(r.calls.size() == 1);
            CHECK(r.calls[0].name == "get_weather");
            CHECK(args_of(r.calls[0])["city"] == "Paris");
        }
        {
            const std::string close_invoke = std::string("</") + "invoke>";
            const auto r = recover("<tool_call>\n<invoke name=\"get_weather\">\n<city>Paris</city>\n" +
                    close_invoke + "\n</tool_call>");
            CHECK(r.calls.size() == 1);
            CHECK(r.calls[0].name == "get_weather");
            CHECK(args_of(r.calls[0])["city"] == "Paris");
        }
        {
            const auto r = recover("<seed:tool_call><function=get_weather><parameter=city>Paris</parameter></function></seed:tool_call>");
            CHECK(r.calls.size() == 1);
            CHECK(r.calls[0].name == "get_weather");
            CHECK(args_of(r.calls[0])["city"] == "Paris");
        }
        // Harmony may put the recipient in the channel header instead of the
        // role header; both spellings are the same call.
        {
            const auto r = recover("<|start|>assistant<|channel|>commentary to=functions.get_weather "
                    "<|constrain|>json<|message|>{\"city\": \"Paris\"}<|end|>");
            CHECK(r.calls.size() == 1);
            CHECK(r.calls[0].name == "get_weather");
            CHECK(args_of(r.calls[0])["city"] == "Paris");
            CHECK(r.remaining_content.empty());
        }
        // Harmony XML tool body: the grammar documented in
        // common/parsers/harmony-xml.cpp - each argument is
        // <rfl:parameter name="KEY">\nVALUE\n</rfl:parameter>, the value ends at
        // the newline before the closing tag and a missing closing tag is
        // tolerated up to the next parameter. The rendering template is not
        // in-tree, so the sample follows that documented grammar.
        {
            const auto r = recover("<|start|>assistant to=functions.get_weather<|channel|>analysis "
                    "<|constrain|>xml<|message|>"
                    "<rfl:parameter name=\"city\">\nParis\n</rfl:parameter>"
                    "<rfl:parameter name=\"days\">\n2\n</rfl:parameter>"
                    "<|end|>", "harmony");
            CHECK(r.calls.size() == 1);
            CHECK(r.calls[0].name == "get_weather");
            CHECK(args_of(r.calls[0])["city"] == "Paris");
            CHECK(args_of(r.calls[0])["days"] == 2);
            CHECK(r.calls[0].arguments_complete);
            CHECK(r.remaining_content.empty());
        }
        // A JSON value keeps its type and the last parameter may omit its
        // closing tag; a multi-line plain value stays one exact string.
        {
            const auto r = recover("<|start|>assistant to=functions.configure<|channel|>analysis "
                    "<|constrain|>xml<|message|>"
                    "<rfl:parameter name=\"opts\">\n{\"unit\": \"c\", \"level\": 3}\n</rfl:parameter>"
                    "<rfl:parameter name=\"note\">\nline one\nline two<|end|>", "harmony");
            CHECK(r.calls.size() == 1);
            CHECK(r.calls[0].name == "configure");
            CHECK(args_of(r.calls[0])["opts"]["unit"] == "c");
            CHECK(args_of(r.calls[0])["opts"]["level"] == 3);
            CHECK(args_of(r.calls[0])["note"] == "line one\nline two");
        }
        // Repair: single quotes, trailing commas and Python literals.
        {
            const auto r = recover("<tool_call>{'name': 'get_weather', 'arguments': {'city': 'Paris',}}</tool_call>");
            CHECK(r.calls.size() == 1);
            CHECK(r.calls[0].name == "get_weather");
            CHECK(args_of(r.calls[0])["city"] == "Paris");
        }
        {
            const auto r = recover("<tool_call>{\"name\": \"t\", \"arguments\": {\"ok\": True, \"none\": None,}}</tool_call>");
            CHECK(r.calls.size() == 1);
            CHECK(args_of(r.calls[0])["ok"] == true);
            CHECK(args_of(r.calls[0])["none"].is_null());
        }
        // A raw newline inside a JSON string is escaped, not rejected.
        {
            const auto r = recover("<tool_call>{\"name\": \"t\", \"arguments\": {\"note\": \"line1\nline2\"}}</tool_call>");
            CHECK(r.calls.size() == 1);
            CHECK(args_of(r.calls[0])["note"] == "line1\nline2");
        }
        // XML entities in parameter values are decoded.
        {
            const auto r = recover("<tool_call><function=t><parameter=expr>a &lt; b &amp; c</parameter></function></tool_call>");
            CHECK(r.calls.size() == 1);
            CHECK(args_of(r.calls[0])["expr"] == "a < b & c");
        }
        // Invalid UTF-8 never reaches the JSON serializer.
        {
            const std::string bad = std::string("<tool_call>{\"name\": \"t\", \"arguments\": {\"x\": \"") +
                    "\xff" + "\"}}</tool_call>";
            const auto r = recover(bad);
            CHECK(r.calls.size() == 1);
            CHECK(args_of(r.calls[0]).contains("x"));
        }
        // Identical calls recovered twice are deduplicated.
        {
            const auto r = recover(
                    "<tool_call>{\"name\": \"t\", \"arguments\": {\"x\": 1}}</tool_call>"
                    "<tool_call>{\"name\": \"t\", \"arguments\": {\"x\": 1}}</tool_call>");
            CHECK(r.calls.size() == 1);
        }
        // normalize_arguments: double-encoded and non-object values.
        {
            const auto doubled = nlohmann::json::parse(normalize_arguments("\"{\\\"a\\\": 1}\""));
            CHECK(doubled["a"] == 1);
            const auto scalar = nlohmann::json::parse(normalize_arguments("42"));
            CHECK(scalar["input"] == 42);
        }
        // Schema coercion: stringly typed values become the declared type.
        {
            const nlohmann::json schema = {
                {"type", "object"},
                {"properties", {
                    {"count", {{"type", "integer"}}},
                    {"flag", {{"type", "boolean"}}},
                    {"items", {{"type", "array"}}},
                    {"text", {{"type", "string"}}},
                }},
            };
            nlohmann::json args = {
                {"count", "8"}, {"flag", "true"}, {"items", "[1,2]"}, {"text", "8"},
            };
            std::string field;
            CHECK(coerce_arguments_to_schema(schema, args, &field));
            CHECK(args["count"] == 8);
            CHECK(args["flag"] == true);
            CHECK(args["items"] == nlohmann::json::array({1, 2}));
            CHECK(args["text"] == "8"); // declared string: never coerced away
            CHECK(field == "count");
        }
        // No coercion when the value does not parse exactly to the type.
        {
            const nlohmann::json schema = {{"type", "object"},
                    {"properties", {{"count", {{"type", "integer"}}}, {"flag", {{"type", "boolean"}}}}}};
            nlohmann::json args = {{"count", "eight"}, {"flag", "yes"}};
            CHECK(!coerce_arguments_to_schema(schema, args));
            CHECK(args["count"] == "eight");
            CHECK(args["flag"] == "yes");
        }
        // A float where an integer is declared is only accepted when exact.
        {
            const nlohmann::json schema = {{"type", "object"}, {"properties", {{"count", {{"type", "integer"}}}}}};
            nlohmann::json exact = {{"count", "8.0"}};
            CHECK(coerce_arguments_to_schema(schema, exact));
            CHECK(exact["count"] == 8);
            nlohmann::json fractional = {{"count", "8.5"}};
            CHECK(!coerce_arguments_to_schema(schema, fractional));
        }
        // Mixed parsed + recovered calls: only the new call is merged, and a
        // recovered call with differently-spelled but equal arguments is a
        // duplicate after normalization.
        {
            std::vector<common_chat_tool_call> into = {{"get_weather", "{\"city\": \"Paris\"}", "id-1"}};
            std::vector<common_chat_tool_call> from = {
                {"get_weather", "{ \"city\" : \"Paris\" }", ""},
                {"get_time", "{\"zone\": \"UTC\"}", ""},
            };
            CHECK(merge_unique_calls(into, std::move(from)) == 1);
            CHECK(into.size() == 2);
            CHECK(into[0].id == "id-1"); // the parsed call keeps its identity
            CHECK(into[1].name == "get_time");
            // Nothing new: no append and the existing vector is untouched.
            CHECK(merge_unique_calls(into, {{"get_time", "{'zone': 'UTC'}", ""}}) == 0);
            CHECK(into.size() == 2);
        }

        std::printf("PASS tool_call_recovery checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL tool_call_recovery checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
