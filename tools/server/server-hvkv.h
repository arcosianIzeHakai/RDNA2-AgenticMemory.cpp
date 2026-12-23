#pragma once
// 1241 HVKV now lives in the core library (src/llama-kv-hvkv.h) because the KV
// cache consumes it; this shim keeps the server-side include working.
#include "../../src/llama-kv-hvkv.h"
