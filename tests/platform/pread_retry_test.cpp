// Exercise positional reads under memory pressure without exhausting the host.
#include "basalt/platform/file.hpp"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <sys/types.h>

namespace {
constexpr uint64_t start = (1ull << 34) + 1739;
enum class Result { Recover, End, IoError, NoMemory };
Result scenario;
int calls;

ssize_t read_step(void* dst, size_t n, uint64_t off) {
    ++calls;
    if (calls > 64) { errno = EIO; return -1; }
    if (scenario == Result::End) return 0;
    if (scenario == Result::IoError) { errno = EIO; return -1; }
    if (scenario == Result::NoMemory || (calls > 2 && n > 2048)) { errno = ENOMEM; return -1; }
    if (calls == 1) { errno = EINTR; return -1; }
    if (calls == 2 && n > 3071) n = 3071;
    for (size_t i = 0; i < n; ++i) static_cast<uint8_t*>(dst)[i] = (uint8_t) ((off + i) % 251);
    return (ssize_t) n;
}
}  // namespace

extern "C" ssize_t __wrap_pread(int, void* dst, size_t n, off_t off) { return read_step(dst, n, (uint64_t) off); }
extern "C" ssize_t __wrap_pread64(int, void* dst, size_t n, int64_t off) { return read_step(dst, n, (uint64_t) off); }

int main() {
    uint8_t data[65536] = {};
    auto run = [&](Result r) {
        scenario = r;
        calls = 0;
        return basalt::platform::pread_all(10, data, sizeof(data), start);
    };
    if (!run(Result::Recover) || calls <= 2) return 1;
    for (size_t i = 0; i < sizeof(data); ++i)
        if (data[i] != (uint8_t) ((start + i) % 251)) return 1;
    if (run(Result::End) || calls != 1) return 1;
    if (run(Result::IoError) || calls != 1) return 1;
    if (run(Result::NoMemory) || calls <= 1 || calls > 8) return 1;
    std::puts("pread_all: bounded retry, offset, bytes and error handling passed");
    return 0;
}
