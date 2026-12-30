// Interleave probes so a brief change in CPU frequency affects several candidates.
// Attribute each interval to the split used at the beginning of that interval.
#pragma once
#include <stdint.h>

struct schedule {
    int rows[4], count, best, next, probes, held, slow;
    uint64_t previous, typical, gaps;
    uint64_t times[4][3], costs[4][3], last_cost;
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
        // A sustained change in token cost warrants fresh calibration. A
        // single deschedule or a long prompt should not trigger a new sweep.
        uint64_t baseline = median3(s->times[s->best]);
        s->slow = ns > baseline + baseline / 20 ? s->slow + 1 : 0;
        if (!--s->held || s->slow >= 8) {
            s->next = s->held = s->slow = 0;
        }
        return;
    }
    s->costs[s->next][s->probes / s->count] = s->last_cost;
    s->times[s->next][s->probes / s->count] = ns;
    s->next = ++s->probes % s->count;
    if (s->probes < 3 * s->count)
        return;
    int best = 0;
    for (int i = 1; i < s->count; ++i)
        if (median3(s->times[i]) < median3(s->times[best]))
            best = i;
    // For a near tie, demand a clear reduction in the projection itself.
    // A slower total token interval cannot win on projection time alone.
    uint64_t cpu = median3(s->times[0]), cost = median3(s->costs[0]);
    if (median3(s->times[best]) >= cpu - cpu / 200) {
        best = 0;
        for (int i = 1; i < s->count; i++) {
            uint64_t candidate = median3(s->costs[i]);
            if (candidate && candidate < cost - cost / 20 && median3(s->times[i]) <= cpu &&
                candidate < median3(s->costs[best]))
                best = i;
        }
    }
    s->best = s->next = best;
    s->held = 256;
    s->probes = 0;
}

// Sample successive vocabulary projection starts. This includes readback,
// sampling and the following transformer pass. Ignore long request gaps.
static int schedule_begin(struct schedule *s, uint64_t now) {
    uint64_t start = s->previous;
    s->previous = now;
    if (start && now > start) {
        uint64_t elapsed = now - start;
        if (s->typical && elapsed > 3 * s->typical) {
            s->gaps++;
        } else {
            s->typical = s->typical ? (7 * s->typical + elapsed) / 8 : elapsed;
            schedule_record(s, elapsed);
        }
    }
    return s->rows[s->next];
}
