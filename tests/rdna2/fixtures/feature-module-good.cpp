// 1224 fixture: a well-formed ABI v1 feature module.
#include "server-feature-module.h"

static const char * const fixture_capabilities[] = {"read_only", "workspace_write"};

extern "C" __declspec(dllexport)
const rdna2_feature_descriptor_v1 * __cdecl rdna2_feature_descriptor() {
    static const rdna2_feature_descriptor_v1 descriptor{
        sizeof(rdna2_feature_descriptor_v1), rdna2_feature_abi_v1,
        "fixture-good", "1.2.3", fixture_capabilities, 2};
    return &descriptor;
}

extern "C" __declspec(dllexport)
int __cdecl rdna2_ext_entry(const char *, char * output, size_t capacity) {
    if (capacity < 3) return 1;
    output[0] = '{';
    output[1] = '}';
    output[2] = '\0';
    return 0;
}
