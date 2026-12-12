// Copyright (c) 2026 jesus luque.
#include "RunCommand.h"

#include <mutex>
#include <sstream>

#include "Commands.h"


namespace athenea::cli {
namespace {

/// Puts the sink back however the command ends.
struct SinkScope {
    SinkScope(LineSink sink, void* user) { setLineSink(sink, user); }
    ~SinkScope() { setLineSink(nullptr, nullptr); }
    SinkScope(const SinkScope&) = delete;
    SinkScope& operator=(const SinkScope&) = delete;
};

std::mutex& running() {
    static std::mutex held;
    return held;
}

}   // namespace

int runSubcommand(const char* name, void (*add)(CLI::App&), int argc, const char* const* argv, LineSink sink,
                  void* user) {
    std::unique_lock<std::mutex> held(running(), std::try_to_lock);
    if (!held.owns_lock()) {
        const std::string busy = std::string(name) + ": another command is already running\n";
        if (sink != nullptr) sink(1, busy.c_str(), user);
        return kExitBusy;
    }
    const SinkScope scope(sink, user);
    requestCancel(false);
    std::vector<const char*> args{"athenea", name};
    for (int i = 0; i < argc; ++i) {
        args.push_back(argv[i]);
    }
    CLI::App app{"athenea"};
    app.require_subcommand(1);
    add(app);
    try {
        app.parse(static_cast<int>(args.size()), args.data());
    } catch (const CLI::ParseError& error) {
        std::ostringstream out_;
        std::ostringstream err_;
        const int code = app.exit(error, out_, err_);
        if (!out_.str().empty()) out("%s", out_.str().c_str());
        if (!err_.str().empty()) err("%s", err_.str().c_str());
        return code != 0 && cancelRequested() ? kExitCancelled : code;
    } catch (const std::exception& error) {
        err("%s: %s\n", name, error.what());
        return kExitFailure;
    }
    return 0;
}

}   // namespace athenea::cli
