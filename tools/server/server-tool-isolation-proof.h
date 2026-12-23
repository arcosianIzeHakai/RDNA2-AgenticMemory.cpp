#pragma once
// Windows LPAC behavioral attestation shared by parent and CPU worker.
// https://learn.microsoft.com/windows/win32/secauthz/implementing-an-appcontainer
// Class 46 is rejected on some Windows builds. No undocumented token layouts or
// native calls are used. Two AccessCheck probes verify the documented exclusion
// of ALL APPLICATION PACKAGES and inclusion of ALL RESTRICTED APPLICATION PACKAGES.
#ifdef _WIN32
#include <windows.h>
#include <sddl.h>
#include <vector>
namespace server_tool_isolation {
struct LpacProof {
    bool verified = false;
    bool class46_available = false;
    bool all_applications_denied = false;
    bool restricted_applications_allowed = false;
    DWORD error = 0;
};
inline LpacProof verify_lpac(HANDLE primary_token) {
    LpacProof proof;
    DWORD bytes = 0, app = 0, lpac = 0;
    if (!GetTokenInformation(primary_token, TokenIsAppContainer, &app, sizeof(app), &bytes) || !app) { proof.error = GetLastError(); return proof; }
    proof.class46_available = GetTokenInformation(primary_token, static_cast<TOKEN_INFORMATION_CLASS>(46), &lpac, sizeof(lpac), &bytes) != FALSE;
    if (proof.class46_available && !lpac) { proof.error = ERROR_ACCESS_DENIED; return proof; }
    HANDLE impersonation = nullptr;
    if (!DuplicateToken(primary_token, SecurityImpersonation, &impersonation)) { proof.error = GetLastError(); return proof; }
    auto probe = [&](const wchar_t * sddl, bool & allowed) {
        PSECURITY_DESCRIPTOR sd = nullptr;
        if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, SDDL_REVISION_1, &sd, nullptr)) { proof.error = GetLastError(); return false; }
        GENERIC_MAPPING mapping = {1, 2, 4, 7};
        DWORD granted = 0, privilege_bytes = 4096;
        std::vector<unsigned char> privileges(privilege_bytes);
        BOOL access = FALSE;
        BOOL ok = AccessCheck(sd, impersonation, 1, &mapping, reinterpret_cast<PRIVILEGE_SET *>(privileges.data()), &privilege_bytes, &granted, &access);
        if (!ok) proof.error = GetLastError();
        allowed = ok && access && (granted & 1);
        LocalFree(sd);
        return ok != FALSE;
    };
    bool ordinary = false, restricted = false;
    bool ok = probe(L"O:SYG:SYD:(A;;0x1;;;WD)(A;;0x1;;;S-1-15-2-1)", ordinary) &&
              probe(L"O:SYG:SYD:(A;;0x1;;;WD)(A;;0x1;;;S-1-15-2-2)", restricted);
    CloseHandle(impersonation);
    proof.all_applications_denied = ok && !ordinary;
    proof.restricted_applications_allowed = ok && restricted;
    proof.verified = proof.all_applications_denied && proof.restricted_applications_allowed;
    if (!proof.verified && !proof.error) proof.error = ERROR_ACCESS_DENIED;
    return proof;
}
}
#endif
