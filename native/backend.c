#define _POSIX_C_SOURCE 200809L
#include <time.h>
// HelixCore ggml ACCEL plugin for llama.cpp b13815. All ggml buffers remain on host.
#include "ggml-backend-impl.h"
#include "graphics.h"
#include <math.h>
#include "ivy.h"
#include "kv.h"
#include "schedule.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if GGML_BACKEND_API_VERSION != 3
#error "Build against llama.cpp b13815"
#endif

struct saved_weight {
    const void *address;
    void *snapshot;
    int k, rows;
    enum ggml_type type;
    unsigned texture;
};

struct execution {
    struct ggml_context *ctx;
    struct ggml_tensor *a, *b, *y;
    ggml_backend_graph_plan_t plan;
};

struct hc {
    struct execution exec[4], q4_exec[8];
    unsigned long long q4_calls, kv_calls;
    struct {
        const void *address, *second;
        int blocks;
        unsigned texture;
    } hidden[128];
    int hidden_rows, hidden_count;
    unsigned long long hidden_pairs, hidden_calls, hidden_ns, hidden_wait, hidden_submit, hidden_bytes;
    bool hidden_failed;
    struct execution kv_exec;
    struct ggml_tensor *kv_job;
    int n_threads;
    int lead;
    unsigned long long lead_ns, lead_calls;
    unsigned long long reuses, submit_ns, collect_ns;
    struct saved_weight cache[512];
    size_t used, limit;
    int count;
    unsigned long long hits, vectors;
    const void *output_addr;
    int output_k, output_rows;
    bool q8, ivy;
    struct ivy_input input;
    unsigned long long ivy_calls, attn_calls, attn_rows, kv_bytes, kv_skipped;
    size_t output_bytes;
    struct schedule plan;
    unsigned long long cpu_vectors, steady_gpu, steady_cpu, projection_ns;
    struct graphics *gl;
    ggml_backend_t cpu;
    ggml_backend_set_n_threads_t threads;
    bool disabled;
    struct ggml_context *scratch;
    float *weights, *partial;
    size_t wcap, pcap;
    unsigned long long calls, gpu_rows, cpu_rows, retries;
};

static int setting(const char *key, int fallback, int max) {
    const char *s = getenv(key);
    if (!s)
        return fallback;
    char *end;
    long value = strtol(s, &end, 10);
    return !*end && value > 0 && value <= max ? (int)value : fallback;
}

// Only opt in for an immutable, directly mapped vocabulary projection.
// Thousands of smaller hidden-layer dispatches are slower than CPU on Gen7.
// Negative means ineligible. Zero requests the matching CPU-only Ivy path.
static int decode_rows(const struct ggml_tensor *t) {
    int percent = setting("HELIX_DECODE_PERCENT", 0, 50);
    if (t->ne[1] != 1 || (!percent && !(setting("HELIX_IVY", 0, 1) && ivy_available())))
        return -1;
    const struct ggml_tensor *w = t->src[0];
    int64_t k = w->ne[0], m = w->ne[1];
    bool q8 = w->type == GGML_TYPE_Q8_0;
    if ((strcmp(w->name, "output.weight") && strcmp(w->name, "token_embd.weight")) ||
        (!q8 && w->type != GGML_TYPE_Q6_K) || k < 256 || k > 8192 || k % (q8 ? 64 : 256) || m < 16384 ||
        m > 1048576 || !w->buffer || w->buffer->usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
        w->nb[1] != (size_t)(q8 ? k / 32 * 34 : k / 256 * 210))
        return -1;
    if (!percent)
        return 0;
    int rows = m * percent / 100;
    if (rows < 1024)
        rows = 1024;
    // Keep the main texture height within 16K texels.
    int budget = setting("HELIX_CACHE_MB", 128, 512);
    const char *cache = getenv("HELIX_CACHE_MB");
    if (cache && !strcmp(cache, "0"))
        return -1;
    int groups = rows / 1024;
    int max_groups = (q8 ? 65536 : 262144) / k;
    if (groups > max_groups)
        groups = max_groups;
    // Keep half of the backend cache available for prompt processing.
    int stride = q8 ? k / 32 * 34 : k / 256 * 210;
    if (groups > budget * 512 / stride)
        groups = budget * 512 / stride;
    return groups ? groups * 1024 : -1;
}

// Restrict attention to single-sequence, shared-mask prefill with equal K/V widths.
static int attention_rows(const struct ggml_tensor *t) {
    int share = setting("HELIX_ATTN_PERCENT", 0, 50);
    if (!share || t->op != GGML_OP_FLASH_ATTN_EXT || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t))
        return 0;
    for (int i = 4; i < GGML_MAX_SRC; i++)
        if (t->src[i])
            return 0;
    for (int i = 0; i < 4; i++) {
        const struct ggml_tensor *a = t->src[i];
        if (!a || a->type != (i ? GGML_TYPE_F16 : GGML_TYPE_F32) || a->ne[3] != 1 ||
            a->nb[0] != (i ? 2 : 4) || a->nb[1] % (4 * a->nb[0]) || a->nb[1] > INT32_MAX)
            return 0;
    }
    const struct ggml_tensor *q = t->src[0], *k = t->src[1], *v = t->src[2], *mask = t->src[3];
    int64_t d = q->ne[0], n = q->ne[1], m = k->ne[1], heads = q->ne[2], kv = k->ne[2];
    if ((d != 64 && d != 128) || n < 64 || n > 2048 || m < 4 || m > 2048 || m % 4 || heads < 1 ||
        heads > 64 || kv < 1 || heads % kv || kv * m > 16384 || k->ne[0] != d || !ggml_are_same_shape(k, v) ||
        mask->ne[0] != m || mask->ne[1] != n || mask->ne[2] != 1 || !ggml_is_contiguous(mask) ||
        t->ne[0] != d || t->ne[1] != heads || t->ne[2] != n || t->ne[3] != 1 || t->op_params[1] ||
        t->op_params[2] || t->op_params[4])
        return 0;
    int rows = n * share / 100;
    if (rows < 1)
        rows = 1;
    if (rows * heads > 8192)
        rows = 8192 / heads;
    if (rows * heads * m > 4194304)
        rows = 4194304 / (heads * m);
    return rows;
}

// Direct CPU matvec for dense hidden layers. Vocabulary offload remains independent.
static bool direct4(const struct ggml_tensor *t) {
    const struct ggml_tensor *w = t->src[0];
    return t->op == GGML_OP_MUL_MAT && t->ne[1] == 1 && w && w->type == GGML_TYPE_Q4_K && w->ne[0] >= 256 &&
           w->ne[0] <= 32768 && w->ne[0] % 256 == 0 && w->ne[1] >= 256 && w->ne[1] <= 262144 &&
           w->nb[1] == (size_t)(w->ne[0] / 256) * 144 && w->buffer &&
           w->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && ggml_backend_buffer_is_host(w->buffer) &&
           setting("HELIX_DIRECT_Q4", 0, 1) && ivy_available();
}

static bool supports(ggml_backend_dev_t dev, const struct ggml_tensor *t) {
    if (t->op == GGML_OP_FLASH_ATTN_EXT) {
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        return (attention_rows(t) || (setting("HELIX_DIRECT_KV", 0, 1) && ivy_available() && kv_shape(t))) &&
               cpu && ggml_backend_dev_supports_op(cpu, t);
    }
    if (t->op != GGML_OP_MUL_MAT || !t->src[0] || !t->src[1] || t->src[2] || t->src[3] ||
        t->op_params[1] != 0)
        return false;
    const struct ggml_tensor *w = t->src[0], *x = t->src[1];
    int64_t k = w->ne[0], m = w->ne[1], n = x->ne[1];
    if (!direct4(t) && decode_rows(t) < 0 &&
        (k < 32 || k > 16384 || k % 4 || m < 32 || m > 16384 || m % 4 ||
         n < setting("HELIX_MIN_BATCH", 128, 2048) || n > 2048 || k * m > 16777216 || k * n > 4194304 ||
         m * n > 4194304))
        return false;
    if (k != x->ne[0] || m != t->ne[0] || n != t->ne[1])
        return false;
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    return cpu && ggml_backend_dev_supports_op(cpu, t) && x->type == GGML_TYPE_F32 &&
           t->type == GGML_TYPE_F32 && ggml_is_matrix(w) && ggml_is_matrix(x) && ggml_is_matrix(t) &&
           ggml_is_contiguous(w) && ggml_is_contiguous(x) && ggml_is_contiguous(t) &&
           !ggml_needs_scale(w->type) &&
           (w->type == GGML_TYPE_F32 || ggml_get_type_traits(w->type)->to_float);
}

static bool reserve(float **buf, size_t *cap, size_t count) {
    if (count <= *cap)
        return true;
    float *p = realloc(*buf, count * sizeof(float));
    if (!p)
        return false;
    *buf = p;
    *cap = count;
    return true;
}

// Use the host's optimized ggml kernels, including its quantized dot products.
// Rebuild a tiny no-allocation graph so the scheduler's tensors are never modified.
static enum ggml_status cpu_part(struct hc *h, struct ggml_tensor *t, int first, float *dst) {
    struct ggml_tensor *w = t->src[0], *x = t->src[1];
    if (!h->scratch)
        h->scratch = ggml_init((struct ggml_init_params){.mem_size = 65536, .no_alloc = true});
    struct ggml_context *ctx = h->scratch;
    if (!ctx)
        return GGML_STATUS_ALLOC_FAILED;
    ggml_reset(ctx);
    struct ggml_tensor *a = ggml_new_tensor_2d(ctx, w->type, w->ne[0], w->ne[1] - first);
    struct ggml_tensor *b = ggml_new_tensor_2d(ctx, x->type, x->ne[0], x->ne[1]);
    a->data = (char *)w->data + first * w->nb[1];
    b->data = x->data;
    struct ggml_tensor *y = ggml_mul_mat(ctx, a, b);
    memcpy(y->op_params, t->op_params, sizeof(t->op_params));
    y->data = dst;
    struct ggml_cgraph *graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, y);
    enum ggml_status status = ggml_backend_graph_compute(h->cpu, graph);
    return status;
}

// Retain both the ggml graph and its work buffer. Plans reference the original
// tensors, so rebind all three data pointers on every execution.
static void release_exec(struct hc *h, struct execution *e) {
    if (e->plan)
        ggml_backend_graph_plan_free(h->cpu, e->plan);
    if (e->ctx)
        ggml_free(e->ctx);
    *e = (struct execution){0};
}

static uint64_t now_ns(void);

static bool execute_tail(struct hc *h, struct ggml_tensor *t, int first, const float *deferred) {
    struct ggml_tensor *w = t->src[0], *x = t->src[1];
    struct execution *e = &h->exec[h->plan.count ? (h->vectors ? h->plan.next : h->plan.count - 1) : 0];
    bool q4 = w->type == GGML_TYPE_Q4_K;
    if (q4) {
        e = &h->q4_exec[7];
        for (int i = 0; i < 8; i++) {
            struct execution *slot = &h->q4_exec[i];
            if (!slot->plan || (slot->a->ne[0] == w->ne[0] && slot->a->ne[1] == w->ne[1] - first)) {
                e = slot;
                break;
            }
        }
    }
    int rows = w->ne[1] - first;
    if (e->plan && (e->a->ne[0] != w->ne[0] || e->a->ne[1] != rows ||
                    (!q4 && !h->ivy && memcmp(e->y->op_params, t->op_params, sizeof(t->op_params)))))
        release_exec(h, e);
    if (!e->plan) {
        e->ctx = ggml_init((struct ggml_init_params){.mem_size = 65536, .no_alloc = true});
        if (!e->ctx)
            return false;
        e->a = ggml_new_tensor_2d(e->ctx, w->type, w->ne[0], rows);
        e->b = ggml_new_tensor_2d(e->ctx, x->type, x->ne[0], 1);
        if (q4 || h->ivy) {
            struct ggml_tensor *args[] = {e->a};
            e->y = ggml_custom_4d(e->ctx, GGML_TYPE_F32, rows, 1, 1, 1, args, 1, ivy_tail, GGML_N_TASKS_MAX,
                                  &h->input);
        } else {
            e->y = ggml_mul_mat(e->ctx, e->a, e->b);
            memcpy(e->y->op_params, t->op_params, sizeof(t->op_params));
        }
        struct ggml_cgraph *graph = ggml_new_graph_custom(e->ctx, 16, false);
        ggml_build_forward_expand(graph, e->y);
        e->plan = ggml_backend_graph_plan_create(h->cpu, graph);
        if (!e->plan)
            return false;
    } else {
        h->reuses++;
    }
    e->a->data = (char *)w->data + first * w->nb[1];
    e->b->data = x->data;
    e->y->data = (float *)t->data + first;
    if (q4 || h->ivy) {
        atomic_store_explicit(&h->input.next_row, 0, memory_order_relaxed);
        h->input.end_row = rows;
        if (deferred) {
            // Reuse the same graph and row addresses across both phases.
            // The plan joins its workers before we move the tile boundary.
            int head = (int)((int64_t)rows * h->lead / 100 / 256) * 256;
            uint64_t before = now_ns();
            if (head) {
                h->input.end_row = head;
                if (ggml_backend_graph_plan_compute(h->cpu, e->plan) != GGML_STATUS_SUCCESS)
                    return false;
                atomic_store_explicit(&h->input.next_row, head, memory_order_relaxed);
                h->input.end_row = rows;
                h->lead_calls++;
            }
            uint64_t submit = now_ns();
            h->lead_ns += submit - before;
            if (!gl_vector_submit(h->gl, deferred, first))
                return false;
            h->submit_ns += now_ns() - submit;
        }
        if (q4)
            h->q4_calls++;
        else
            h->ivy_calls++;
    }
    return ggml_backend_graph_plan_compute(h->cpu, e->plan) == GGML_STATUS_SUCCESS;
}

// Compare exact source bytes, not just addresses. A reloaded or edited model
// may reuse its mapping. Cache admission stops at a fixed per-backend budget.
static struct saved_weight *lookup(struct hc *h, const struct ggml_tensor *w, int rows, bool *hit) {
    if (!w->buffer || w->buffer->usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS)
        return NULL;
    size_t bytes = rows * w->nb[1];
    for (int i = 0; i < h->count; i++) {
        struct saved_weight *e = &h->cache[i];
        if (e->address == w->data && e->k == w->ne[0] && e->type == w->type && e->rows == rows) {
            *hit = memcmp(e->snapshot, w->data, bytes) == 0;
            if (*hit)
                h->hits++;
            else
                memcpy(e->snapshot, w->data, bytes);
            return e;
        }
    }
    size_t size = bytes + sizeof(float) * rows * w->ne[0];
    size_t allowance = setting("HELIX_DECODE_PERCENT", 0, 50) ? h->limit / 2 : h->limit;
    if (h->count == 512 || h->used - h->output_bytes + size > allowance)
        return NULL;
    void *copy = malloc(bytes);
    if (!copy)
        return NULL;
    memcpy(copy, w->data, bytes);
    struct saved_weight *e = &h->cache[h->count++];
    *e = (struct saved_weight){w->data, copy, w->ne[0], rows, w->type, 0};
    h->used += size;
    return e;
}

// Keep the original Q6_K byte count, including half and signed subscales.
// Adjacent shader lanes read consecutive vocabulary entries at each dot offset.
static bool pack_output(struct hc *h, const struct ggml_tensor *w, int rows) {
    int k = w->ne[0];
    size_t size = (size_t)rows * k;
    if (w->type == GGML_TYPE_Q8_0) {
        // Transpose whole four-code lanes and keep the original half scales.
        size_t bytes = size + size / 16;
        if (h->used + bytes > h->limit)
            return false;
        uint32_t *codes = malloc(bytes);
        if (!codes)
            return false;
        uint16_t *scales = (uint16_t *)(codes + size / 4);
        for (int r = 0; r < rows; r++) {
            const uint8_t *src = (const uint8_t *)w->data + r * w->nb[1];
            int lane = r % 1024, base = (r / 1024) * k;
            for (int b = 0; b < k; b += 32, src += 34) {
                memcpy(scales + (base + b) / 32 * 1024 + lane, src, 2);
                for (int j = 0; j < 8; j++)
                    memcpy(codes + ((base + b) / 4 + j) * 1024 + lane, src + 2 + j * 4, 4);
            }
        }
        bool ok = gl_vector_init(h->gl, k, rows, codes, scales, true);
        free(codes);
        if (ok)
            h->output_bytes = bytes;
        return ok;
    }
    size_t blocks = size / 256;
    size_t bytes = blocks * 210;
    if (h->used + bytes > h->limit)
        return false;
    uint32_t *packed = malloc(bytes);
    if (!packed)
        return false;
    uint16_t *scales = (uint16_t *)(packed + blocks * 52);
    // Each block has twelve RGBA32UI texels of codes plus one of biased
    // subscales. Keep the original FP16 multiplier in an R16F plane.
    for (int r = 0; r < rows; r++) {
        const uint8_t *p = (const uint8_t *)w->data + r * w->nb[1];
        int lane = r % 1024;
        for (int block = 0; block < k; block += 256, p += 210) {
            int index = ((r / 1024) * k + block) / 256;
            uint32_t *dst = packed + (size_t)(index * 13 * 1024 + lane) * 4;
            memcpy(scales + index * 1024 + lane, p + 208, 2);
            for (int i = 0; i < 4; i++) {
                uint32_t raw;
                memcpy(&raw, p + 192 + i * 4, 4);
                dst[12 * 4096 + i] = raw ^ 0x80808080u;
            }
            for (int g = 0; g < 16; ++g) {
                const uint8_t *lo = p + (g / 8) * 64 + (g % 4) * 16;
                const uint8_t *hi = p + 128 + (g / 8) * 32 + (g % 2) * 16;
                uint32_t words[4] = {0};
                for (int j = 0; j < 16; j++) {
                    uint32_t q =
                        ((lo[j] >> (4 * ((g / 4) % 2))) & 15) | (((hi[j] >> (2 * ((g / 2) % 4))) & 3) << 4);
                    words[j / 4] |= q << (6 * (j % 4));
                }
                for (int c = 0; c < 3; c++) {
                    int word = g * 3 + c;
                    dst[(word / 4) * 4096 + word % 4] = words[c] | ((words[3] >> (8 * c)) << 24);
                }
            }
        }
    }
    bool ok = gl_vector_init(h->gl, k, rows, packed, scales, false);
    free(packed);
    if (ok)
        h->output_bytes = bytes;
    return ok;
}

// Mirror ggml's Q8_K or Q8_0 activation grid before combining GPU and CPU
// logits. This avoids giving one part of the vocabulary different inputs.
static bool round_input(float *dst, const float *src, int k, bool q8, struct ivy_input *input) {
    int block = q8 ? 32 : 256;
    for (int i = 0; i < k; i += block) {
        float peak = 0;
        for (int j = i; j < i + block; j++)
            if (fabsf(src[j]) > fabsf(peak))
                peak = src[j];
        if (q8)
            peak = -fabsf(peak);
        float inv = peak ? -127.f / peak : 1.f;
        float scale = q8 ? ggml_fp16_to_fp32(ggml_fp32_to_fp16(-peak / 127.f)) : 1.f / inv;
        if (input)
            input->scales[i / block] = scale;
        int sum = 0;
        for (int j = i; j < i + block; j++) {
            float code = nearbyintf(src[j] * inv);
            dst[j] = code * scale;
            if (input) {
                if (!(code >= -127 && code <= 127))
                    return false;
                input->codes[j] = (int8_t)code;
                sum += (int)code;
                if ((j & 15) == 15) {
                    input->sums[j / 16] = sum;
                    sum = 0;
                }
            }
        }
    }
    return true;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

static bool vector_product(struct hc *h, struct ggml_tensor *t, int rows) {
    const struct ggml_tensor *w = t->src[0], *x = t->src[1];
    if (rows && !h->gl)
        h->gl = gl_start();
    if (rows && !h->gl)
        return false;
    if (!h->output_addr) {
        if (rows && !pack_output(h, w, rows))
            return false;
        h->used += h->output_bytes;
        h->output_addr = w->data;
        h->output_k = w->ne[0];
        h->output_rows = rows;
        h->q8 = w->type == GGML_TYPE_Q8_0;
        if (rows && setting("HELIX_ADAPTIVE", 0, 1))
            schedule_init(&h->plan, rows);
    } else if (h->output_addr != w->data || h->output_k != w->ne[0] || h->output_rows != rows ||
               h->q8 != (w->type == GGML_TYPE_Q8_0)) {
        return false;
    } else
        h->hits++;
    struct schedule *plan = &h->plan;
    uint64_t start = now_ns();
    if (plan->count && h->vectors) {
        int before = plan->held;
        rows = schedule_begin(plan, start);
        if (!before && plan->held) {
            fprintf(stderr, "helixcore: interval selected=%d medians_us", rows);
            for (int i = 0; i < plan->count; i++)
                fprintf(stderr, " %d=%llu", plan->rows[i],
                        (unsigned long long)(median3(plan->times[i]) / 1000));
            fprintf(stderr, "\nhelixcore: projection medians_us");
            for (int i = 0; i < plan->count; i++)
                fprintf(stderr, " %d=%llu", plan->rows[i],
                        (unsigned long long)(median3(plan->costs[i]) / 1000));
            fprintf(stderr, "\nhelixcore: readback medians_us");
            for (int i = 0; i < plan->count; i++)
                fprintf(stderr, " %d=%llu", plan->rows[i],
                        (unsigned long long)(median3(plan->waits[i]) / 1000));
            fprintf(stderr, "\n");
        }
    }
    plan->last_wait = 0;
    float rounded[8192];
    if ((rows || h->ivy) && !round_input(rounded, x->data, h->output_k, h->q8, h->ivy ? &h->input : NULL))
        return false;
    if (!rows) {
        if (!execute_tail(h, t, 0, NULL))
            return false;
        plan->last_cost = now_ns() - start;
        h->projection_ns += plan->last_cost;
        if (plan->held || !plan->count)
            h->steady_cpu++;
        h->cpu_vectors++;
        h->cpu_rows += w->ne[1];
        return true;
    }
    bool defer = h->ivy && h->lead;
    if (!defer && !gl_vector_submit(h->gl, rounded, rows))
        return false;
    h->submit_ns += now_ns() - start;
    float *out = t->data;
    if (!execute_tail(h, t, rows, defer ? rounded : NULL))
        return false;
    uint64_t wait = now_ns();
    if (!gl_vector_collect(h->gl, out))
        return false;
    plan->last_wait = now_ns() - wait;
    h->collect_ns += plan->last_wait;
    for (int i = 0; i < rows; i++)
        if (!isfinite(out[i]))
            return false;
    if (!h->vectors)
        fprintf(stderr, "helixcore: vector k=%d rows=%lld gpu=%d\n", h->output_k, (long long)w->ne[1], rows);
    h->calls++;
    plan->last_cost = now_ns() - start;
    h->projection_ns += plan->last_cost;
    if (plan->held || !plan->count)
        h->steady_gpu++;
    h->vectors++;
    h->gpu_rows += rows;
    h->cpu_rows += w->ne[1] - rows;
    return true;
}

static bool multiply(struct hc *h, struct ggml_tensor *t) {
    const struct ggml_tensor *w = t->src[0], *x = t->src[1];
    const int m = w->ne[1], n = x->ne[1], k = w->ne[0];
    int rows = decode_rows(t);
    if (rows >= 0)
        return vector_product(h, t, rows);
    h->plan.previous = 0;
    int split = (m * setting("HELIX_GPU_PERCENT", 12, 95) / 100) / 4 * 4;
    if (split < 4)
        split = 4;
    if (split * k > 4194304)
        split = (4194304 / k) / 4 * 4;
    int remaining = m - split;
    if (!h->gl)
        h->gl = gl_start();
    if (!h->gl || !reserve(&h->partial, &h->pcap, (size_t)remaining * n))
        return false;
    const float *weights = w->data;
    bool hit = false;
    struct saved_weight *cache = lookup(h, w, split, &hit);
    if (hit)
        weights = NULL;
    else if (w->type != GGML_TYPE_F32) {
        if (!reserve(&h->weights, &h->wcap, (size_t)split * k))
            return false;
        ggml_to_float_t decode = ggml_get_type_traits(w->type)->to_float;
        for (int i = 0; i < split; i++)
            decode((char *)w->data + i * w->nb[1], h->weights + i * k, k);
        weights = h->weights;
    }
    if (!gl_submit(h->gl, weights, x->data, k, split, n, cache ? &cache->texture : NULL))
        return false;
    if (cpu_part(h, t, split, h->partial) != GGML_STATUS_SUCCESS)
        return false;
    float *out = t->data;
    if (!gl_collect(h->gl, out, m))
        return false;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < split; j++)
            if (!isfinite(out[i * m + j]))
                return false;
        memcpy(out + i * m + split, h->partial + i * remaining, remaining * sizeof(float));
    }
    if (!h->calls)
        fprintf(stderr, "helixcore: hybrid %s k=%d rows=%d tokens=%d gpu=%d cpu=%d\n",
                ggml_type_name(w->type), k, m, n, split, remaining);
    h->calls++;
    h->cpu_rows += remaining;
    h->gpu_rows += split;
    return true;
}

// The output is [depth, heads, query, 1], so a query prefix is contiguous.
static enum ggml_status attention_cpu(struct hc *h, struct ggml_tensor *t, int skip) {
    if (!h->scratch)
        h->scratch = ggml_init((struct ggml_init_params){.mem_size = 65536, .no_alloc = true});
    if (!h->scratch)
        return GGML_STATUS_ALLOC_FAILED;
    ggml_reset(h->scratch);
    struct ggml_tensor out = *t, q = *t->src[0], mask = *t->src[3];
    q.ne[1] -= skip;
    mask.ne[1] -= skip;
    out.ne[2] -= skip;
    q.data = (char *)q.data + skip * q.nb[1];
    mask.data = (char *)mask.data + skip * mask.nb[1];
    out.data = (char *)out.data + skip * out.nb[2];
    out.src[0] = &q;
    out.src[3] = &mask;
    struct ggml_cgraph *graph = ggml_new_graph_custom(h->scratch, 16, false);
    ggml_graph_add_node(graph, &out);
    return ggml_backend_graph_compute(h->cpu, graph);
}

static bool execute_kv(struct hc *h, struct ggml_tensor *t) {
    struct execution *e = &h->kv_exec;
    if (e->ctx && (!e->plan || !ggml_are_same_shape(t, e->y)))
        release_exec(h, e);
    if (!e->plan) {
        e->ctx = ggml_init((struct ggml_init_params){.mem_size = 65536, .no_alloc = true});
        if (!e->ctx)
            return false;
        e->y = ggml_custom_4d(e->ctx, GGML_TYPE_F32, t->ne[0], t->ne[1], 1, 1, NULL, 0, kv_worker,
                              GGML_N_TASKS_MAX, &h->kv_job);
        struct ggml_cgraph *graph = ggml_new_graph_custom(e->ctx, 16, false);
        ggml_build_forward_expand(graph, e->y);
        e->plan = ggml_backend_graph_plan_create(h->cpu, graph);
        if (!e->plan)
            return false;
    }
    h->kv_job = t;
    e->y->data = t->data;
    if (ggml_backend_graph_plan_compute(h->cpu, e->plan) != GGML_STATUS_SUCCESS)
        return false;
    int64_t elements = ggml_nelements(t);
    for (int i = 0; i < elements; i++)
        if (!isfinite(((float *)t->data)[i]))
            return false;
    h->kv_calls++;
    return true;
}

static bool attention_split(struct hc *h, struct ggml_tensor *t) {
    int rows = attention_rows(t), keys = 0;
    if (!h->gl)
        h->gl = gl_start();
    if (!rows || !h->gl || !gl_attn_submit(h->gl, t, rows, &keys))
        return false;
    if (attention_cpu(h, t, rows) != GGML_STATUS_SUCCESS ||
        !gl_attn_collect(h->gl, t->data, t->ne[0], rows * t->ne[1]))
        return false;
    for (int i = 0; i < rows * t->ne[0] * t->ne[1]; i++)
        if (!isfinite(((float *)t->data)[i]))
            return false;
    const struct ggml_tensor *k = t->src[1];
    size_t stride = 2 * sizeof(ggml_fp16_t) * k->ne[0] * k->ne[2];
    h->kv_bytes += keys * stride;
    h->kv_skipped += (k->ne[1] - keys) * stride;
    h->attn_calls++;
    h->attn_rows += rows;
    h->plan.previous = 0;
    return true;
}

// Only immutable large expansion matrices qualify. Reserve half of the
// shared cache for the vocabulary path when that path is also enabled.
static bool hidden_product(struct hc *h, struct ggml_tensor *t, struct ggml_tensor *next) {
    struct ggml_tensor *w = t->src[0];
    int rows = h->hidden_rows, blocks = w->ne[0] / 256;
    if (!rows || h->hidden_failed || h->disabled || w->ne[1] < 16384 || blocks > 32)
        return execute_tail(h, t, 0, NULL) && (!next || execute_tail(h, next, 0, NULL));
    const void *second = next ? next->src[0]->data : NULL;
    int width = second ? 2 * rows : rows;
    int i = 0;
    while (i < h->hidden_count && (h->hidden[i].address != w->data || h->hidden[i].blocks != blocks ||
                                   h->hidden[i].second != second))
        i++;
    bool cold = i == h->hidden_count;
    if (cold) {
        size_t bytes = (size_t)width * blocks * 160;
        size_t allowance = setting("HELIX_DECODE_PERCENT", 0, 50) ? h->limit / 2 : h->limit;
        if (i == 128 || h->used - h->output_bytes + bytes > allowance)
            return execute_tail(h, t, 0, NULL) && (!next || execute_tail(h, next, 0, NULL));
        h->hidden[i].address = w->data;
        h->hidden[i].second = second;
        h->hidden[i].blocks = blocks;
        h->hidden_count++;
        h->used += bytes;
        h->hidden_bytes += bytes;
    }
    uint64_t start = now_ns();
    float input[32][268] = {0};
    for (int b = 0; b < blocks; b++) {
        for (int j = 0; j < 256; j++)
            input[b][j] = h->input.codes[b * 256 + j];
        for (int j = 0; j < 8; j++)
            input[b][256 + j] = h->input.sums[b * 8 + j];
        input[b][264] = h->input.scales[b];
    }
    if (!h->gl)
        h->gl = gl_start();
    if (h->gl && gl_q4_submit(h->gl, &h->hidden[i].texture, w->data, second, input[0], blocks, width)) {
        uint64_t submitted = now_ns();
        bool ok = execute_tail(h, t, rows, NULL);
        if (ok && next)
            ok = execute_tail(h, next, rows, NULL);
        float both[4096];
        uint64_t wait = now_ns();
        if (gl_q4_collect(h->gl, next ? both : t->data, width) && ok) {
            if (next) {
                memcpy(t->data, both, rows * sizeof(float));
                memcpy(next->data, both + rows, rows * sizeof(float));
                h->hidden_pairs++;
            }
            h->hidden_calls++;
            if (!cold) {
                uint64_t end = now_ns();
                h->hidden_ns += end - start;
                h->hidden_wait += end - wait;
                h->hidden_submit += submitted - start;
            }
            return true;
        }
    }
    h->hidden_failed = true;
    h->retries++;
    return execute_tail(h, t, 0, NULL) && (!next || execute_tail(h, next, 0, NULL));
}

static enum ggml_status dispatch(ggml_backend_t backend, struct ggml_cgraph *graph) {
    struct hc *h = backend->context;
    for (int i = 0; i < ggml_graph_n_nodes(graph); i++) {
        struct ggml_tensor *t = ggml_graph_node(graph, i);
        if (!(t->flags & GGML_TENSOR_FLAG_COMPUTE))
            continue;
        if (t->op == GGML_OP_VIEW || t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE ||
            t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE)
            continue;
        if (!supports(backend->device, t) || !t->data || !t->src[0]->data || !t->src[1]->data)
            return GGML_STATUS_FAILED;
        if (direct4(t)) {
            // Neighboring gate/up projections can share one input, draw and transfer.
            struct ggml_tensor *next = NULL;
            if (h->hidden_rows && t->ne[0] >= 16384 && i + 1 < ggml_graph_n_nodes(graph)) {
                struct ggml_tensor *u = ggml_graph_node(graph, i + 1);
                if ((u->flags & GGML_TENSOR_FLAG_COMPUTE) && u->src[1] == t->src[1] && u->data &&
                    u->data != t->data && u->ne[0] == t->ne[0] && direct4(u) && u->src[0]->data &&
                    supports(backend->device, u))
                    next = u;
            }
            if (prepare4(&h->input, t->src[1]->data, t->src[0]->ne[0]) && hidden_product(h, t, next)) {
                if (next)
                    i++;
                continue;
            }
            enum ggml_status status = cpu_part(h, t, 0, t->data);
            h->retries++;
            if (status != GGML_STATUS_SUCCESS)
                return status;
            continue;
        }
        bool attn = t->op == GGML_OP_FLASH_ATTN_EXT;
        if (attn && (!t->src[2]->data || !t->src[3]->data))
            return GGML_STATUS_FAILED;
        if (attn && kv_shape(t)) {
            if (execute_kv(h, t))
                continue;
            h->retries++;
            enum ggml_status status = attention_cpu(h, t, 0);
            if (status != GGML_STATUS_SUCCESS)
                return status;
            continue;
        }
        if (!h->disabled && (attn ? attention_split(h, t) : multiply(h, t)))
            continue;
        if (!h->disabled) {
            fprintf(stderr, "helixcore: GPU unavailable or invalid result, retrying on CPU\n");
            h->disabled = true;
            h->retries++;
        }
        enum ggml_status status = attn ? attention_cpu(h, t, 0) : cpu_part(h, t, 0, t->data);
        if (status != GGML_STATUS_SUCCESS)
            return status;
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status compute(ggml_backend_t backend, struct ggml_cgraph *graph) {
    enum ggml_status status = dispatch(backend, graph);
    gl_detach(((struct hc *)backend->context)->gl);
    return status;
}

static void destroy(ggml_backend_t backend) {
    struct hc *h = backend->context;
    fprintf(stderr,
            "helixcore: matmuls=%llu gpu_rows=%llu cpu_rows=%llu retries=%llu cache_hits=%llu "
            "cache_bytes=%zu vectors=%llu cpu_vectors=%llu selected_rows=%d plan_hits=%llu submit_us=%llu "
            "collect_us=%llu gaps=%llu ivy_calls=%llu attn_calls=%llu attn_rows=%llu kv_bytes=%llu "
            "kv_skipped=%llu q4_calls=%llu kv_calls=%llu steady_gpu=%llu steady_cpu=%llu projection_us=%llu "
            "lead_calls=%llu lead_us=%llu hidden_calls=%llu hidden_count=%d hidden_bytes=%llu hidden_us=%llu "
            "hidden_wait_us=%llu hidden_submit_us=%llu hidden_pairs=%llu\n",
            h->calls, h->gpu_rows, h->cpu_rows, h->retries, h->hits, h->used, h->vectors, h->cpu_vectors,
            h->plan.count ? h->plan.rows[h->plan.best] : h->output_rows, h->reuses, h->submit_ns / 1000,
            h->collect_ns / 1000, (unsigned long long)h->plan.gaps, h->ivy_calls, h->attn_calls, h->attn_rows,
            h->kv_bytes, h->kv_skipped, h->q4_calls, h->kv_calls, h->steady_gpu, h->steady_cpu,
            h->projection_ns / 1000, h->lead_calls, h->lead_ns / 1000, h->hidden_calls, h->hidden_count,
            h->hidden_bytes, h->hidden_ns / 1000, h->hidden_wait / 1000, h->hidden_submit / 1000,
            h->hidden_pairs);
    release_exec(h, &h->kv_exec);
    for (int i = 0; i < 8; i++)
        release_exec(h, &h->q4_exec[i]);
    for (int i = 0; i < 4; i++)
        release_exec(h, &h->exec[i]);
    for (int i = 0; i < h->count; i++)
        free(h->cache[i].snapshot);
    if (h->scratch)
        ggml_free(h->scratch);
    gl_stop(h->gl);
    ggml_backend_free(h->cpu);
    free(h->weights);
    free(h->partial);
    free(h);
    free(backend);
}

static const char *backend_name(ggml_backend_t b) { return "HelixCore"; }
static const char *dev_name(ggml_backend_dev_t d) { return "HelixCore"; }
static const char *description(ggml_backend_dev_t d) { return "HelixCore OpenGL + ggml CPU"; }
static const char *reg_name(ggml_backend_reg_t r) { return "HelixCore"; }
static size_t count(ggml_backend_reg_t r) { return 1; }
static void memory(ggml_backend_dev_t d, size_t *avail, size_t *total) { *avail = *total = 0; }
static enum ggml_backend_dev_type type(ggml_backend_dev_t d) { return GGML_BACKEND_DEVICE_TYPE_ACCEL; }
static ggml_backend_buffer_type_t buft(ggml_backend_dev_t d) { return ggml_backend_cpu_buffer_type(); }
static bool host(ggml_backend_dev_t d, ggml_backend_buffer_type_t t) { return ggml_backend_buft_is_host(t); }
static void props(ggml_backend_dev_t d, struct ggml_backend_dev_props *p) {
    *p = (struct ggml_backend_dev_props){.name = dev_name(d), .description = description(d), .type = type(d)};
}

static void set_threads(ggml_backend_t b, int n) {
    struct hc *h = b->context;
    if (h->threads && h->n_threads != n) {
        for (int i = 0; i < 4; i++)
            release_exec(h, &h->exec[i]);
        for (int i = 0; i < 8; i++)
            release_exec(h, &h->q4_exec[i]);
        release_exec(h, &h->kv_exec);
        h->n_threads = n;
        h->threads(h->cpu, n);
    }
}

static ggml_backend_t init(ggml_backend_dev_t dev, const char *params) {
    static ggml_guid guid = {0x48, 0x43, 0xd2, 0x27, 0x82, 0x21, 0x41, 0x01,
                             0xb3, 0xed, 0x64, 0x62, 0xa1, 0x29, 0x12, 0x10};
    ggml_backend_t b = calloc(1, sizeof(*b));
    struct hc *h = calloc(1, sizeof(*h));
    if (!b || !h || !(h->cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL))) {
        free(b);
        free(h);
        return NULL;
    }
    ggml_backend_dev_t cpu = ggml_backend_get_device(h->cpu);
    atomic_init(&h->input.next_row, 0);
    h->hidden_rows = setting("HELIX_Q4_ROWS", 0, 2048);
    h->lead = setting("HELIX_CPU_LEAD", 0, 75);
    h->ivy = setting("HELIX_IVY", 0, 1) && ivy_available();
    h->threads = (ggml_backend_set_n_threads_t)ggml_backend_reg_get_proc_address(
        cpu->reg, "ggml_backend_set_n_threads");
    const char *cache = getenv("HELIX_CACHE_MB");
    h->limit = cache && !strcmp(cache, "0") ? 0 : setting("HELIX_CACHE_MB", 128, 512) * 1024UL * 1024;
    b->guid = &guid;
    b->context = h;
    b->device = dev;
    b->iface = (struct ggml_backend_i){.get_name = backend_name, .free = destroy, .graph_compute = compute};
    return b;
}

static void *proc(ggml_backend_reg_t r, const char *name) {
    return strcmp(name, "ggml_backend_set_n_threads") == 0 ? (void *)set_threads : NULL;
}

static struct ggml_backend_reg registry;
static struct ggml_backend_device device = {.iface = {.get_name = dev_name,
                                                      .get_description = description,
                                                      .get_memory = memory,
                                                      .get_type = type,
                                                      .get_props = props,
                                                      .init_backend = init,
                                                      .get_buffer_type = buft,
                                                      .supports_op = supports,
                                                      .supports_buft = host,
                                                      .offload_op = supports},
                                            .reg = &registry};
static ggml_backend_dev_t get(ggml_backend_reg_t r, size_t index) { return index == 0 ? &device : NULL; }
static struct ggml_backend_reg registry = {
    .api_version = GGML_BACKEND_API_VERSION,
    .iface = {.get_name = reg_name, .get_device_count = count, .get_device = get, .get_proc_address = proc}};
static ggml_backend_reg_t reg(void) {
    if (!ggml_commit() || strncmp(ggml_commit(), "68ce80193", 9) != 0) {
        fprintf(stderr, "helixcore: unsupported ggml revision, expected llama.cpp b13815\n");
        return NULL;
    }
    return &registry;
}
GGML_BACKEND_DL_IMPL(reg)
