// 1224 feature modules over the stable C ABI: descriptor resolution from a
// loaded DLL, ABI rejection, malformed metadata and the legacy no-descriptor
// module.
#include "server-feature-module.h"

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace server_feature_module;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static bool has_capability(const descriptor & value, const std::string & name) {
    for (const auto & capability : value.capabilities) {
        if (capability == name) return true;
    }
    return false;
}

int main(int argc, char ** argv) {
    try {
        if (argc != 5) throw std::runtime_error("usage: test-feature-module <good.dll> <bad-abi.dll> <malformed.dll> <legacy.dll>");
        const auto wide = [](const char * path) { return std::filesystem::path(path).wstring(); };
        descriptor value;
        std::string error;

        CHECK(probe_file(wide(argv[1]), value, error) == status::ok);
        CHECK(value.abi_version == rdna2_feature_abi_v1);
        CHECK(value.name == "fixture-good");
        CHECK(value.version == "1.2.3");
        CHECK(value.capabilities.size() == 2);
        CHECK(has_capability(value, "read_only"));
        CHECK(has_capability(value, "workspace_write"));

        CHECK(probe_file(wide(argv[2]), value, error) == status::unsupported_abi);
        CHECK(error.find("ABI version 2") != std::string::npos);
        CHECK(value.name.empty());

        CHECK(probe_file(wide(argv[3]), value, error) == status::malformed);
        CHECK(error.find("name") != std::string::npos);

        CHECK(probe_file(wide(argv[4]), value, error) == status::missing_symbol);
        CHECK(std::string(status_name(status::missing_symbol)) == "missing_symbol");

        // An unloadable path is a malformed module, never a silent success.
        CHECK(probe_file(L"Z:\\does-not-exist\\module.dll", value, error) == status::malformed);
        CHECK(!error.empty());

        std::cout << "feature-module OK checks=" << checks << "\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
