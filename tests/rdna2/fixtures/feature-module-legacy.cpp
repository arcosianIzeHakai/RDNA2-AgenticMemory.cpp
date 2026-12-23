// 1224 fixture: a legacy module with only the entry point.
#include <cstddef>

extern "C" __declspec(dllexport)
int __cdecl rdna2_ext_entry(const char *, char * output, size_t capacity) {
    if (capacity < 3) return 1;
    output[0] = '{';
    output[1] = '}';
    output[2] = '\0';
    return 0;
}
