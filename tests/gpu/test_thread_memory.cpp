// Copyright (c) 2026 jesus luque.
//
// WHAT A THREAD'S MEMORY BEARS (docs/decisions.md, 18 Nov). A kernel that
// keeps more in a thread's memory than the device gives a thread is built by
// Metal without a word, and its threads read back what others wrote: the path
// tracer's frames differed from run to run for it. Measured here with nothing
// but an array: filled from a buffer, read while it stands, compared with the
// buffer again -- the size from which threads find it changed is the
// device's, and what every kernel that shades has to stay under.
#include "GpuTest.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using namespace athenea;

TEST_CASE("a kernel's thread keeps an array of sixteen kilobytes as it wrote it", "[gpu][threadmemory]") {
    ATHENEA_REQUIRE_GPU(gpu);
    constexpr uint32_t kThreads = 512;   // a side: 1024 groups of 256
    constexpr uint32_t kWords = 1u << 16;
    std::vector<uint32_t> words(kWords);
    uint32_t state = 0x9E3779B9u;
    for (uint32_t& w : words) {
        state = state * 1664525u + 1013904223u;   // bookkeeping: a fill, not data
        w = state;
    }
    gpu::BufferDesc desc;
    desc.bytes = words.size() * sizeof(uint32_t);
    desc.elementBytes = sizeof(uint32_t);
    desc.label = "salts";
    auto salts = gpu::Buffer::create(*gpu->device, desc, words.data());
    REQUIRE(salts);
    struct Size {
        const char* entry;
        uint32_t    kilobytes;
    };
    // Past the first the device does not bear the rest are still run: what
    // they print is the measure.
    // The "Two": two arrays of that size in two functions, one done with
    // before the other is filled -- whether they share their memory.
    constexpr Size kSizes[] = {{"keeps1k", 1},      {"keeps4k", 4},      {"keeps8k", 8},      {"keeps16k", 16},
                               {"keeps24k", 24},    {"keeps32k", 32},    {"keeps48k", 48},    {"keeps64k", 64},
                               {"keeps128k", 128},  {"keeps256k", 256},  {"keepsTwo4k", 4},   {"keepsTwo8k", 8},
                               {"keepsTwo16k", 16}, {"keepsTwo24k", 24}, {"keepsTwo32k", 32}, {"keepsTwo64k", 64}};
    // CUDA's kernel that keeps 24 KB never comes back (docs/decisions.md, 22-23
    // Nov), so there the sizes past the claim are named and not run.
    const bool cuda = gpu->device->backend() == gpu::Backend::CUDA;
    // The first size whose pipeline left the device without memory (below):
    // what keeps as much or more is named and not made after it.
    uint32_t unheld = 0;
    uint64_t perKilobyte = 0;   // bytes of the device's memory a pipeline took for a kilobyte kept: the most so far
    for (const Size& size : kSizes) {
        if (cuda && (size.kilobytes > 16 || std::string(size.entry).find("Two") != std::string::npos)) {
            std::printf("  %s %3u KB: not run on CUDA\n", size.entry, size.kilobytes);
            continue;
        }
        const uint32_t kept = size.kilobytes * (std::string(size.entry).find("Two") != std::string::npos ? 2u : 1u);
        if (unheld != 0 && kept >= unheld) {
            std::printf("  %s %3u KB: not run: %u KB already left the device without memory\n", size.entry,
                        size.kilobytes, unheld);
            continue;
        }
        // A pipeline takes of the device's memory by what its threads keep
        // where the device says so (Vulkan on an RTX 3070: 720 MiB for 16 KB,
        // 3841 for 64, and the driver gives a pipeline's back only some
        // dispatches after it is gone -- never once the card is full). So a
        // size past the claim whose pipeline would not fit what is left, at
        // the most a kilobyte has taken so far, is named and not made.
        const uint64_t before = gpu->device->memoryInUse();
        const uint64_t left = gpu->device->memoryAvailable();
        if (size.kilobytes > 16 && perKilobyte != 0 && perKilobyte * kept > left) {
            std::printf("  %s %3u KB: not run: its pipeline would take about %llu MiB of the %llu the device has left\n",
                        size.entry, size.kilobytes, static_cast<unsigned long long>((perKilobyte * kept) >> 20),
                        static_cast<unsigned long long>(left >> 20));
            continue;
        }
        auto kernel = gpu::ComputeKernel::create(*gpu->library, "athenea/test/thread_memory", size.entry);
        if (const uint64_t after = gpu->device->memoryInUse(); after > before) {
            perKilobyte = std::max(perKilobyte, (after - before) / kept);
        }
        if (!kernel) {
            std::printf("  %s %3u KB: no pipeline: %s\n", size.entry, size.kilobytes, kernel.error().toString().c_str());
            CHECK(size.kilobytes > 16);
            continue;
        }
        // Three times: what a thread reads back of another's is not the same
        // at every run.
        // What the device does not bear may show before a thread runs: on
        // Vulkan (RTX 3070) the pipeline of the kernel that keeps 128 KB took
        // the card's memory past its budget (7457 of 7250 MiB in use), and
        // the engine then refuses the next buffer. That is the measure of a
        // size past the claim, as a pipeline that is not made is; under the
        // claim it fails the case.
        uint32_t worst[4] = {0, 0, 0, 0};
        bool held = true;
        for (int run = 0; run < 3 && held; ++run) {
            gpu::BufferDesc countsDesc;
            countsDesc.bytes = 4 * sizeof(uint32_t);
            countsDesc.elementBytes = sizeof(uint32_t);
            countsDesc.label = "counts";
            const uint32_t zeros[4] = {0, 0, 0, 0};
            auto made = gpu::Buffer::create(*gpu->device, countsDesc, zeros);
            if (!made && made.error().code() != ErrorCode::OutOfMemory) {
                FAIL(made.error().toString());
            }
            if (!made) {
                std::printf("  %s %3u KB: its pipeline leaves no memory to run it: %s\n", size.entry, size.kilobytes,
                            made.error().toString().c_str());
                CHECK(size.kilobytes > 16);
                unheld = kept;
                held = false;
                break;
            }
            gpu::Buffer counts = std::move(*made);
            gpu::CommandBatch batch(*gpu->device);
            kernel->dispatch(batch, {kThreads, kThreads, 1}, [&](rhi::ShaderCursor cursor) {
                cursor["counts"].setBinding(counts.rhi());
                cursor["salts"].setBinding(salts->rhi());
                cursor["memory"]["threads"].setData(kThreads);
                cursor["memory"]["words"].setData(kWords);
            });
            REQUIRE(batch.submit(true));
            uint32_t got[4] = {0, 0, 0, 0};
            REQUIRE(counts.read(*gpu->device, 0, sizeof(got), got));
            REQUIRE(got[0] == kThreads * kThreads);
            if (got[1] >= worst[1]) {
                worst[0] = got[0], worst[1] = got[1], worst[2] = got[2], worst[3] = got[3];
            }
        }
        if (!held) {
            continue;
        }
        const bool two = std::string(size.entry).find("Two") != std::string::npos;
        std::printf("  %s%3u KB: %u of %u threads read their array back changed (%u words)\n", two ? "twice " : "",
                    size.kilobytes, worst[1], worst[0], worst[2]);
        if (size.kilobytes <= 16 && !two) {
            CHECK(worst[1] == 0);
        }
    }
}
