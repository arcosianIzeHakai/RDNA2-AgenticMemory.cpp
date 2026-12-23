// CPU-only adapter test of the actual streaming reader/writer. No model/runtime
// is loaded. The byte-addressable tensor backend and file adapter are local.
#include "../../src/llama-io-file.h"
#include <cstring>
#include <iostream>

#if defined(_WIN32)
struct llama_file::impl { FILE * fp = nullptr; bool owned = true; size_t bytes = 0; };
llama_file::llama_file(const char * name, const char * mode, bool) : pimpl(new impl) {
    pimpl->fp = _wfopen(std::filesystem::u8path(name).c_str(), std::wstring(mode, mode+strlen(mode)).c_str());
    if (!pimpl->fp) { throw std::runtime_error("test file open"); }
    seek(0, SEEK_END); pimpl->bytes = tell(); seek(0, SEEK_SET);
}
llama_file::llama_file(FILE * fp) : pimpl(new impl) {
    pimpl->fp = fp; pimpl->owned = false;
    seek(0, SEEK_END); pimpl->bytes = tell(); seek(0, SEEK_SET);
}
llama_file::~llama_file() { if (pimpl->owned) { fclose(pimpl->fp); } }
int llama_file::file_id() const { return _fileno(pimpl->fp); }
size_t llama_file::size() const { return pimpl->bytes; }
size_t llama_file::tell() const {
    LARGE_INTEGER zero{}, out{};
    if (!SetFilePointerEx((HANDLE)_get_osfhandle(file_id()), zero, &out, FILE_CURRENT)) { throw std::runtime_error("tell"); }
    return size_t(out.QuadPart);
}
void llama_file::seek(size_t pos, int whence) const {
    LARGE_INTEGER p{}; p.QuadPart = pos;
    if (!SetFilePointerEx((HANDLE)_get_osfhandle(file_id()), p, nullptr, whence)) { throw std::runtime_error("seek"); }
}
void llama_file::read_raw(void * dst, size_t bytes) {
    DWORD got = 0;
    if (!ReadFile((HANDLE)_get_osfhandle(file_id()), dst, DWORD(bytes), &got, nullptr) || got != bytes) { throw std::runtime_error("short read"); }
}
void llama_file::write_raw(const void * src, size_t bytes) const {
    DWORD got = 0;
    if (!WriteFile((HANDLE)_get_osfhandle(file_id()), src, DWORD(bytes), &got, nullptr) || got != bytes) { throw std::runtime_error("short write"); }
}
static size_t max_transfer = 0, transfers = 0;
extern "C" size_t ggml_nbytes(const ggml_tensor * t) { return size_t(t->ne[0]); }
extern "C" void ggml_backend_tensor_get(const ggml_tensor * t, void * dst, size_t offset, size_t size) {
    max_transfer = std::max(max_transfer, size); ++transfers;
    memcpy(dst, static_cast<uint8_t *>(t->data)+offset, size);
}
extern "C" void ggml_backend_tensor_set(ggml_tensor * t, const void * src, size_t offset, size_t size) {
    max_transfer = std::max(max_transfer, size); ++transfers;
    memcpy(static_cast<uint8_t *>(t->data)+offset, src, size);
}
extern "C" void ggml_backend_tensor_memset(ggml_tensor * t, uint8_t value, size_t offset, size_t size) {
    memset(static_cast<uint8_t *>(t->data)+offset, value, size);
}
int main(int argc, char ** argv) {
    if (argc != 2) { return 2; }
    unsigned checks = 0;
    auto check = [&](bool pass) { ++checks; if (!pass) { throw std::runtime_error("stream fixture failed"); } };
    const auto path = std::filesystem::u8path(argv[1]) / "stream-small.bin";
    const size_t bytes = llama_file_stream::chunk_bytes + 37;
    std::vector<uint8_t> original(bytes), destination(bytes, 0);
    for (size_t i=0; i<bytes; ++i) { original[i] = uint8_t(i*17+3); }
    ggml_tensor source{}, target{};
    source.ne[0] = target.ne[0] = bytes; source.data = original.data(); target.data = destination.data();
    { llama_file file(path.u8string().c_str(), "wb"); llama_io_write_file writer(&file);
      writer.write_tensor(&source, 0, bytes); check(writer.n_bytes() == bytes); }
    check(max_transfer <= llama_file_stream::chunk_bytes && transfers == 2);
    transfers = 0;
    { llama_file file(path.u8string().c_str(), "rb"); llama_io_read_file reader(&file, path.u8string().c_str());
      const auto payload = reader.read_payload(bytes); check(!payload.host && payload.size == bytes);
      reader.stage_tensor_payload(&target, payload, 0, 0, bytes/2);
      reader.stage_tensor_payload(&target, payload, bytes/2, bytes/2, bytes-bytes/2);
      check(destination[0] == 0 && transfers == 0);
      bool committed = false; reader.on_commit([&] { committed = true; });
      HANDLE writer = CreateFileW(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ|FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
      check(writer == INVALID_HANDLE_VALUE); if (writer != INVALID_HANDLE_VALUE) { CloseHandle(writer); }
      reader.commit(); check(destination == original && committed); check(file.tell() == bytes);
      check(transfers == 2 && max_transfer <= llama_file_stream::chunk_bytes); }
    std::fill(destination.begin(), destination.end(), 0);
    { llama_file file(path.u8string().c_str(), "rb"); llama_io_read_file reader(&file, path.u8string().c_str());
      std::vector<uint8_t> owned(31, 123); reader.stage_tensor_set(&target, owned.data(), 4, owned.size());
      std::fill(owned.begin(), owned.end(), 0); reader.commit(); check(destination[4] == 123 && destination[34] == 123); }
    { llama_file file(path.u8string().c_str(), "rb"); llama_io_read_file reader(&file, path.u8string().c_str());
      bool callback = false; reader.read_tensor(&target, 0, 16); reader.on_commit([&]{callback=true;});
      reader.cancel(); reader.commit(); check(!callback && destination[0] == 0); }
    { llama_file file(path.u8string().c_str(), "rb"); llama_io_read_file reader(&file, path.u8string().c_str());
      bool refused = false; try { reader.read_payload(bytes+1); } catch (...) { refused=true; } check(refused); }
    { llama_file file(path.u8string().c_str(), "rb"); llama_io_read_file reader(&file, path.u8string().c_str());
      bool refused = false; try { reader.stage_tensor_clear(&target, bytes, 1); } catch (...) { refused=true; } check(refused); }
    std::filesystem::remove(path);
    size_t spools = 0; for (const auto & entry : std::filesystem::directory_iterator(argv[1])) {
        if (entry.path().filename().u8string().find(".llama-restore-stage-") == 0) { ++spools; }
    }
    check(spools == 0);
    std::cout << checks << " small CPU streaming checks passed; largest transfer " << max_transfer << " bytes\n";
}
#else
int main() { std::cerr << "Windows-only file-pin fixture\n"; return 77; }
#endif
