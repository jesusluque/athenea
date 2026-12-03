// Copyright (c) 2026 jesus luque.
//
// Where a slow start goes: a scope that prints how long it took to stderr
// when ATHENEA_PHASE_TIMES is set (read once a process), and a branch
// otherwise.
#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace athenea {

class PhaseTime {
public:
    explicit PhaseTime(const char* name)
        : name_(name), on_(enabled()), from_(std::chrono::steady_clock::now()) {}
    PhaseTime(const PhaseTime&) = delete;
    PhaseTime& operator=(const PhaseTime&) = delete;
    ~PhaseTime() {
        if (on_) {
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from_).count();
            if (ms >= 1.0) {
                std::fprintf(stderr, "phase %-28s %9.1f ms\n", name_, ms);
            }
        }
    }

private:
    static bool enabled() {
        static const bool on = std::getenv("ATHENEA_PHASE_TIMES") != nullptr;
        return on;
    }
    const char* name_;
    bool on_;
    std::chrono::steady_clock::time_point from_;
};

}   // namespace athenea
