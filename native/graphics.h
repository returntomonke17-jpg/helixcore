#pragma once
#include <stdbool.h>

struct graphics;
struct graphics *gl_start(void);
void gl_stop(struct graphics *);
bool gl_submit(struct graphics *, const float *weights, const float *input, int k, int rows, int tokens,
               unsigned *cached);
bool gl_collect(struct graphics *, float *out, int stride);
void gl_detach(struct graphics *);

// Single-token path for static Q6_K output weights, packed across 1024 vocabulary rows.
bool gl_vector_init(struct graphics *, int k, int rows, const signed char *codes, const float *scales);
bool gl_vector_submit(struct graphics *, const float *input);
bool gl_vector_collect(struct graphics *, float *out);
