#pragma once
// Tool-call recovery and per-model tool-format adapters.
//
// A model may emit a perfectly usable tool call in markup that the configured
// chat parser does not know (or in plain JSON inside prose). Treating that as
// ordinary text loses the call. This module recognizes the wire shapes of the
// supported model families after the normal parse produced no tool calls,
// converts them to real calls, normalizes the arguments, and removes only the
// markup it understood from the content.
//
// It is deliberately conservative: a block that cannot be interpreted is left
// in the content untouched.

#include "chat.h"
#include "nlohmann/json.hpp"

#include <string>
#include <vector>

namespace server_tool_call_recovery {

struct result {
    std::vector<common_chat_tool_call> calls;
    // Content with the recognized call markup removed.
    std::string remaining_content;
};

// Family adapters, marker-driven; each parses its own wire shape:
//   hermes_qwen     <tool_call>{json}</tool_call>; also <function=...>, GLM
//                   <arg_key>/<arg_value> and MiniMax <invoke> bodies
//   seed_oss        <seed:tool_call><function=...></seed:tool_call>
//   minimax         <minimax:tool_call><invoke name="..."><parameter ...>...
//   llama_function  unwrapped <function=NAME><parameter=K>V</parameter></function>
//   deepseek        <|tool▁calls▁begin|><|tool▁call▁begin|>NAME<|tool▁sep|>{json}<|tool▁call▁end|>...
//   kimi            <|tool_calls_section_begin|><|tool_call_begin|>functions.NAME:N<|tool_call_argument_begin|>{json}<|tool_call_end|>...
//   command_r       <|START_ACTION|>[{"tool_name": ..., "parameters": {...}}]<|END_ACTION|>
//   granite         <|tool_call|>[{...}]
//   mistral_nemo    [TOOL_CALLS][{"name": ..., "arguments": {...}}]
//   mistral         [TOOL_CALLS]NAME[ARGS]{json}[CALL_ID]id
//   functionary     >>>NAME\n{json}
//   harmony         <|start|>assistant [<|channel|>C] to=functions.NAME
//                   [<|constrain|>json]<|message|>ARGS<|end|> (GPT-OSS)
//   gigachat        <|message_sep|>function call<|role_sep|>{json name/arguments}
//   gemma           ```tool_code fenced Python: print(default_api.NAME(k=v, ...))
//   minicpm5        <function name="NAME"><param name="K">V</param></function>
//                   (CDATA around multi-line values)
//   muse            <atem:function_calls><atem:invoke name="NAME">
//                   <atem:parameter name="K">V</atem:parameter></atem:invoke>...
//   olala           <toolcalls><call id="..."><name>NAME</name>
//                   <arguments>{json}</arguments></call>...</toolcalls>
//   apertus         <|tools_prefix|>[{"NAME": {args}}, ...]<|tools_suffix|>
//   inkling         <|message_model|>NAME<|content_invoke_tool_json|>
//                   {"name": ..., "args": {...}}<|end_message|>
//   k2_horizon      <ifm|tool_calls><ifm|tool_call>{json}</ifm|tool_call>...
//                   or <ifm|tool_call>NAME<ifm|arg_key>K</ifm|arg_key>
//                   <ifm|arg_value>V</ifm|arg_value><ifm|arg_type>T</ifm|arg_type>...
//   gemma4          <|tool_call>call:NAME{k:<|"|>v<|"|>, ...}<tool_call|>
//   lfm2            <|tool_call_start|>[NAME(k=v, ...), ...]<|tool_call_end|>
//   dsml            <|DSML|function_calls> (V4: tool_calls) with
//                   <|DSML|invoke name="NAME"> and <|DSML|parameter name="K"
//                   string="true|false">V</|DSML|parameter> (bar may be fullwidth)
//   kimi3           <|open|>tools<|sep|><|open|>call tool="NAME"<|sep|>
//                   <|open|>argument key="K" type="T"<|sep|>V<|close|>argument<|sep|>...
//   minimax_m1      <tool_calls>{"name": ..., "arguments": ...}...</tool_calls>
//   nemotron_v2     <TOOLCALL>[{"name": ..., "arguments": ...}]</TOOLCALL>
//   firefunction    functools[{"name": ..., "arguments": ...}, ...]
//   generic         fenced JSON and whole-content JSON
//
// `family_hint` (an adapter id such as "kimi") runs that adapter first; the
// remaining adapters still run, so a wrong hint never loses a call.
result recover(const std::string & content, const std::string & family_hint = {});

// Normalizes an argument blob to a JSON object string: repairs conservative
// JSON damage (single quotes, trailing commas, Python literals, smart quotes,
// raw newlines in strings), unwraps double-encoded arguments and wraps
// non-object values as {"input": ...}. Invalid UTF-8 is replaced. Never throws.
std::string normalize_arguments(const std::string & raw);

// Appends the recovered calls that are not already present in `into` (same
// name and same normalized arguments) and returns how many were appended.
// Existing calls keep their order and identity.
size_t merge_unique_calls(std::vector<common_chat_tool_call> & into, std::vector<common_chat_tool_call> from);

// Leniently coerces argument values to the types declared by a tool schema
// before strict validation. Only string -> number/integer/boolean/array/object
// conversions that parse exactly are applied; nothing is invented.
bool coerce_arguments_to_schema(const nlohmann::json & schema, nlohmann::json & arguments,
        std::string * changed_field = nullptr);

} // namespace server_tool_call_recovery
