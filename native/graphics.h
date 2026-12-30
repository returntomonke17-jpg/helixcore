#pragma once
#include <stdbool.h>

struct graphics;
struct graphics *gl_start(void);
void gl_stop(struct graphics *);
bool gl_submit(struct graphics *, const float *weights, const float *input, int k, int rows, int tokens,
               unsigned *cached);
bool gl_collect(struct graphics *, float *out, int stride);
void gl_detach(struct graphics *);
