#include "../spark/spark_m5_no_mtp_diag.h"

#include <atomic>
#include <cassert>
#include <iostream>
#include <stdexcept>
#include <thread>

using bloodengine::spark::m5_mtp_diag::ScopedV2LoadRequest;
using bloodengine::spark::m5_mtp_diag::should_skip;
extern bool peer_request();

int main() {
    assert(!peer_request());
    for (const char* value : {static_cast<const char*>(nullptr), "", "0", "true", "2", "01", "1 ", "yes"}) {
        const ScopedV2LoadRequest none(value, true);
        assert(!peer_request());
    }
    for (const bool off : {false, true}) {
        const ScopedV2LoadRequest request("1", off);
        assert(peer_request() == off);
        assert(!should_skip(false, 1u, true, 3u));
        assert(!should_skip(true, 2u, true, 3u));
        assert(!should_skip(true, 1u, false, 3u));
        assert(!should_skip(true, 1u, true, 0u));
        for (const bool nested_off : {false, true}) {
            const ScopedV2LoadRequest nested("1", nested_off);
            assert(peer_request() == nested_off);
        }
        assert(peer_request() == off);
    }
    assert(!peer_request());
    try {
        const ScopedV2LoadRequest request("1", true);
        assert(peer_request());
        throw std::runtime_error("injected");
    } catch (const std::runtime_error&) {
        assert(!peer_request());
    }
    std::atomic<bool> started{false};
    std::atomic<bool> finish{false};
    std::thread other([&] {
        assert(!peer_request());
        const ScopedV2LoadRequest request("1", true);
        assert(peer_request());
        started.store(true, std::memory_order_release);
        while (!finish.load(std::memory_order_acquire)) std::this_thread::yield();
        assert(peer_request());
    });
    while (!started.load(std::memory_order_acquire)) std::this_thread::yield();
    assert(!peer_request());
    {
        const ScopedV2LoadRequest request("1", false);
        assert(!peer_request());
    }
    finish.store(true, std::memory_order_release);
    other.join();
    assert(!peer_request());
    std::cout << "PASS: opt-in, explicit spec-off, runtime guard booleans, cross-TU TLS, nesting, exception restoration, thread isolation\n";
}
