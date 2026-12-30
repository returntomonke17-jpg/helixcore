// Interleave probes so a brief change in CPU frequency affects several candidates.
// Call once per completed projection, excluding the initial upload and shader warmup.
#pragma once
#include <stdint.h>

struct schedule {
    int rows[4], count, best, next, probes, held;
    uint64_t times[4][3];
};

static void schedule_init(struct schedule *s, int capacity) {
    int groups = capacity / 1024;
    s->count = 1; // candidate zero uses only the CPU
    for (int i = 2; i <= 4; ++i) {
        int rows = (groups * i / 4) * 1024;
        if (rows > s->rows[s->count - 1])
            s->rows[s->count++] = rows;
    }
}

static uint64_t median3(const uint64_t *v) {
    uint64_t lo = v[0] < v[1] ? v[0] : v[1], hi = v[0] > v[1] ? v[0] : v[1];
    return v[2] < lo ? lo : v[2] > hi ? hi : v[2];
}

static void schedule_record(struct schedule *s, uint64_t ns) {
    if (s->held) {
        if (!--s->held)
            s->next = 0;
        return;
    }
    s->times[s->next][s->probes / s->count] = ns;
    s->next = ++s->probes % s->count;
    if (s->probes < 3 * s->count)
        return;
    int best = 0;
    for (int i = 1; i < s->count; ++i)
        if (median3(s->times[i]) < median3(s->times[best]))
            best = i;
    s->best = s->next = best;
    s->held = 96;
    s->probes = 0;
}
