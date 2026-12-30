// HelixCore ggml ACCEL plugin for llama.cpp b13815. All ggml buffers remain on host.
#include "ggml-backend-impl.h"
#include "graphics.h"
#include <math.h>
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

struct hc {
    struct saved_weight cache[512];
    size_t used, limit;
    int count;
    unsigned long long hits;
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

static bool supports(ggml_backend_dev_t dev, const struct ggml_tensor *t) {
    if (t->op != GGML_OP_MUL_MAT || !t->src[0] || !t->src[1] || t->src[2] || t->src[3] ||
        t->op_params[1] != 0)
        return false;
    const struct ggml_tensor *w = t->src[0], *x = t->src[1];
    int64_t k = w->ne[0], m = w->ne[1], n = x->ne[1];
    if (k < 32 || k > 16384 || k % 4 || m < 32 || m > 16384 || m % 4 ||
        n < setting("HELIX_MIN_BATCH", 128, 2048) || n > 2048 || k * m > 16777216 || k * n > 4194304 ||
        m * n > 4194304 || k != x->ne[0] || m != t->ne[0] || n != t->ne[1])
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
    if (h->count == 512 || h->used + size > h->limit)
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

static bool multiply(struct hc *h, struct ggml_tensor *t) {
    const struct ggml_tensor *w = t->src[0], *x = t->src[1];
    const int m = w->ne[1], n = x->ne[1], k = w->ne[0];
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
        if (!h->disabled && multiply(h, t))
            continue;
        if (!h->disabled) {
            fprintf(stderr, "helixcore: GPU unavailable or invalid result, retrying on CPU\n");
            h->disabled = true;
            h->retries++;
        }
        enum ggml_status status = cpu_part(h, t, 0, t->data);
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
    fprintf(
        stderr,
        "helixcore: matmuls=%llu gpu_rows=%llu cpu_rows=%llu retries=%llu cache_hits=%llu cache_bytes=%zu\n",
        h->calls, h->gpu_rows, h->cpu_rows, h->retries, h->hits, h->used);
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
    if (h->threads)
        h->threads(h->cpu, n);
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
