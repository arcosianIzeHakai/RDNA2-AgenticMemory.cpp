// 1224 fixture: a module declaring an ABI version this runtime does not implement.
#include "server-feature-module.h"

extern "C" __declspec(dllexport)
const rdna2_feature_descriptor_v1 * __cdecl rdna2_feature_descriptor() {
    static const rdna2_feature_descriptor_v1 descriptor{
        sizeof(rdna2_feature_descriptor_v1), rdna2_feature_abi_v1 + 1,
        "fixture-bad-abi", "9.0.0", nullptr, 0};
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
