// Copyright (c) 2026 jesus luque.
//
// What the paths have seen of each light, between two passes. The path
// tracer counts, a cell of space and a light, how many of its shadow rays
// were asked for and how many got through (PathTracer.cpp, `seenLearn`), and
// chooses its lights by those counts -- but only by what the passes before
// this one counted, or a pass would read what its own threads were writing
// and no two runs would draw the same picture. So the counts stand twice in
// the paths' `moments`, after everything else it holds: the ones a pass
// reads, then the ones it adds to; this copies the second over the first
// before a pass, or clears both before an image's first.
module light_seen;

struct LightSeenParams {
    uint base;    // where the read counts start in `moments`
    uint words;   // how many there are; the written ones follow
    uint clear;   // 1: an image's first pass, nothing seen yet
    uint pad0;
};

RWStructuredBuffer<uint>          moments;
ConstantBuffer<LightSeenParams>   seen;

[shader("compute")]
[numthreads(256, 1, 1)]
void lightSeenStep(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= seen.words) {
        return;
    }
    const uint read = seen.base + tid.x;
    const uint written = read + seen.words;
    if (seen.clear != 0) {
        moments[read] = 0u;
        moments[written] = 0u;
    } else {
        moments[read] = moments[written];
    }
}
