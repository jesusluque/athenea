// Copyright (c) 2026 jesus luque.
//
// The commands athenea-mcp runs in its own process, by name.
#include "CommandGpu.h"
#include "Commands.h"
#include "RunCommand.h"

namespace athenea::cli {

AddCommand embeddableCommand(const std::string& name) {
    if (name == "neural-scene") return addNeuralScene;
    if (name == "aofx") return addAofx;
    if (name == "convert") return addConvert;
    if (name == "flatten") return addFlatten;
    if (name == "mesh2splat") return addMesh2Splat;
    if (name == "vdb2splat") return addVdb2Splat;
    if (name == "compare") return addCompare;
    if (name == "video-decode" || name == "video-encode") return addVideo;
    return nullptr;
}

int runEmbedded(const std::vector<std::string>& args, std::string& lines) {
    if (args.empty()) {
        lines = "no command given\n";
        return kExitFailure;
    }
    const AddCommand add = embeddableCommand(args.front());
    if (add == nullptr) {
        lines = "'" + args.front() + "' is not a command run in this process: neural-scene, aofx, convert, flatten, "
                "mesh2splat, vdb2splat or compare\n";
        return kExitFailure;
    }
    std::vector<const char*> argv;
    for (size_t i = 1; i < args.size(); ++i) {
        argv.push_back(args[i].c_str());
    }
    lines.clear();
    // The process stays: what a command opens on the device stays for the next.
    holdCommandGpu(true);
    const LineSink gather = [](int, const char* text, void* user) { static_cast<std::string*>(user)->append(text); };
    return runSubcommand(args.front().c_str(), add, static_cast<int>(argv.size()), argv.data(), gather, &lines);
}

}   // namespace athenea::cli
