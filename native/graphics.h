#pragma once
#include <stdbool.h>
#include <stdint.h>

struct graphics;
struct graphics *gl_start(void);
void gl_stop(struct graphics *);
bool gl_submit(struct graphics *, const float *weights, const float *input, int k, int rows, int tokens,
               unsigned *cached);
bool gl_collect(struct graphics *, float *out, int stride);
void gl_detach(struct graphics *);

// Single-token path for static Q6_K or Q8_0 output weights, packed across 1024 vocabulary rows.
bool gl_vector_init(struct graphics *, int k, int rows, const uint32_t *packed, const uint16_t *scales,
                    bool q8);
bool gl_vector_submit(struct graphics *, const float *input, int rows);
bool gl_vector_collect(struct graphics *, float *out);

struct ggml_tensor;
bool gl_attn_submit(struct graphics *, const struct ggml_tensor *, int rows, int *keys);
bool gl_attn_collect(struct graphics *, float *out, int depth, int rows);

bool gl_q4_submit(struct graphics *, unsigned *texture, const uint8_t *weights, const uint8_t *second,
                  const float *input, int blocks, int rows);
bool gl_q4_collect(struct graphics *, float *out, int rows);
