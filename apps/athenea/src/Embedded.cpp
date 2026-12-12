// Copyright (c) 2026 jesus luque.
//
// `athenea mesh2splat`, `athenea flatten` and `athenea compare` from inside
// another program, through hdAthenea.
//
// A program that draws through hdAthenea has loaded one USD already -- its
// own -- and the plugin is built against it. Running the conversion there,
// rather than as an `athenea` process with a USD of its own, is what lets a
// host that cannot ship a second USD (Blender, whose libusd_ms is in a
// namespace of its own) convert a model with the code it already loaded: the
// stage it reads and the stage it writes are that USD's, and the device work
// is the same effect bundle the command runs.
//
// The entries are C, so a host reaches them with dlsym or Python's ctypes.
// Each takes its command's arguments as `athenea <command>` does and its
// lines go to the host's sink. One command at a time, whichever: a command's
// options and its sink are process state.
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include <CLI/CLI.hpp>

#include "Commands.h"
#include "Output.h"
#include "RunCommand.h"

namespace {

int runCommand(const char* name, void (*add)(CLI::App&), int argc, const char* const* argv,
               athenea::cli::LineSink sink, void* user) {
    return athenea::cli::runSubcommand(name, add, argc, argv, sink, user);
}

}   // namespace

// The entry points a host opens by name: exported from the plugin's DLL on
// Windows, default visibility elsewhere.
#ifdef _WIN32
#define ATHENEA_EMBEDDED_ENTRY __declspec(dllexport)
#else
#define ATHENEA_EMBEDDED_ENTRY __attribute__((visibility("default")))
#endif

extern "C" {

/// What the entry points below take; raised when one changes. 2: flatten,
/// compare and the cancel request. 3: neural-scene, aofx and convert.
ATHENEA_EMBEDDED_ENTRY int athenea_embedded_abi() { return 3; }

/// Asks the running command to stop, from any thread. mesh2splat looks
/// between the transfer's slices and between levels of detail; it then
/// returns 4. A command that is not looking finishes as it would have.
ATHENEA_EMBEDDED_ENTRY void athenea_request_cancel() { athenea::cli::requestCancel(true); }

/// Runs `athenea mesh2splat <argv...>` in this process. `argv` is the
/// command's arguments, without `athenea mesh2splat`. Returns the command's
/// exit code (0 done, 1 failure, 2 another command already running, 3 the
/// GPU out of memory, 4 cancelled); its lines go to `sink` (stdout and stderr when null).
/// Blocks until the conversion is written; call it off a host's UI thread.
ATHENEA_EMBEDDED_ENTRY int athenea_mesh2splat(int argc, const char* const* argv,
                                                               athenea::cli::LineSink sink, void* user) {
    return runCommand("mesh2splat", athenea::cli::addMesh2Splat, argc, argv, sink, user);
}

/// Runs `athenea flatten <argv...>`: a stage's TX clouds under its sky and
/// lights, written as standard Gaussian Splatting files. The same contract.
ATHENEA_EMBEDDED_ENTRY int athenea_flatten(int argc, const char* const* argv,
                                                            athenea::cli::LineSink sink, void* user) {
    return runCommand("flatten", athenea::cli::addFlatten, argc, argv, sink, user);
}

/// Runs `athenea compare <argv...>`: two EXRs measured against each other by
/// the Measure effect (relMSE, p99, a heatmap). The same contract.
ATHENEA_EMBEDDED_ENTRY int athenea_compare(int argc, const char* const* argv,
                                                            athenea::cli::LineSink sink, void* user) {
    return runCommand("compare", athenea::cli::addCompare, argc, argv, sink, user);
}

/// Runs `athenea neural-scene <argv...>`: a scene kept in pieces (.aths) --
/// `shoot` a stage path traced into one, `render` it from a view, `info`,
/// `export`. The same contract; `shoot` looks for a stop between its looks.
ATHENEA_EMBEDDED_ENTRY int athenea_neural_scene(int argc, const char* const* argv,
                                                athenea::cli::LineSink sink, void* user) {
    return runCommand("neural-scene", athenea::cli::addNeuralScene, argc, argv, sink, user);
}

/// Runs `athenea convert <argv...>`: a capture (.ply, .splat, .spz, .sog) into
/// a USD ParticleField or a .athc. The same contract.
ATHENEA_EMBEDDED_ENTRY int athenea_convert(int argc, const char* const* argv, athenea::cli::LineSink sink,
                                           void* user) {
    return runCommand("convert", athenea::cli::addConvert, argc, argv, sink, user);
}

/// Runs `athenea aofx <argv...>`: the AOFX effects found (`list`) and one run
/// over EXR files (`run`). The same contract.
ATHENEA_EMBEDDED_ENTRY int athenea_aofx(int argc, const char* const* argv, athenea::cli::LineSink sink,
                                        void* user) {
    return runCommand("aofx", athenea::cli::addAofx, argc, argv, sink, user);
}

}   // extern "C"
