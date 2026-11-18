// Copyright (c) 2026 jesus luque.
//
// One `athenea` command run inside another program: hdAthenea's C entry
// points (Embedded.cpp, for Blender) and athenea-mcp's `athenea` tool (for
// the OpenFX node) both come here. The command's lines go to the caller's
// sink, never to standard output, which in the MCP server is the protocol.
#pragma once

#include <string>
#include <vector>

#include <CLI/CLI.hpp>

#include "Output.h"

namespace athenea::cli {

/// What a command a host stopped returns.
inline constexpr int kExitCancelled = 4;
/// What a command returns when another one is already running.
inline constexpr int kExitBusy = 2;

/// `athenea <name> <argv...>`, with `add` registering the subcommand. One
/// command at a time in a process, whichever: a command's options and its
/// sink are process state. Blocks until the command ends.
int runSubcommand(const char* name, void (*add)(CLI::App&), int argc, const char* const* argv, LineSink sink,
                  void* user);

/// The subcommand registered under `name` among those a host may run in its
/// own process (neural-scene, aofx, convert, flatten, mesh2splat, vdb2splat,
/// compare, video-decode, video-encode); null for another name.
using AddCommand = void (*)(CLI::App&);
[[nodiscard]] AddCommand embeddableCommand(const std::string& name);

/// The same as `runSubcommand`, by name and with the lines gathered: `lines`
/// holds what the command printed, standard output and error interleaved.
int runEmbedded(const std::vector<std::string>& args, std::string& lines);

}   // namespace athenea::cli
