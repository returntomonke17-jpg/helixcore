#include "schedule.h"
// Test the dynamic plugin through ggml itself, independently of llama-server.
#include "ggml-backend.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr)                                                                                          \
    do {                                                                                                     \
        if (!(expr)) {                                                                                       \
            fprintf(stderr, "failed line %d: %s\n", __LINE__, #expr);                                        \
            exit(1);                                                                                         \
        }                                                                                                    \
    } while (0)

static void test(ggml_backend_t backend, enum ggml_type type, int n) {
    enum { K = 512, M = 128 };
    struct ggml_context *ctx = ggml_init((struct ggml_init_params){.mem_size = 4 * 1024 * 1024});
    struct ggml_tensor *w = ggml_new_tensor_2d(ctx, type, K, M);
    w->buffer = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(w));
    CHECK(w->buffer);
    w->data = ggml_backend_buffer_get_base(w->buffer);
    ggml_backend_buffer_set_usage(w->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    struct ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, n);
    struct ggml_tensor *y = ggml_mul_mat(ctx, w, x);
    struct ggml_cgraph *graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, y);
    CHECK(ggml_backend_supports_op(backend, y));
    CHECK(!ggml_backend_supports_op(backend, ggml_add(ctx, y, y)));
    CHECK(!ggml_backend_supports_op(backend,
                                    ggml_mul_mat(ctx, w, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1))));
    float *a = malloc(M * K * sizeof(float));
    float *b = x->data;
    float *out = y->data;
    CHECK(a);
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < M * K; i++)
            a[i] = (rand() / (float)RAND_MAX - 0.5f) * (1 + pass);
        for (int i = 0; i < n * K; i++)
            b[i] = rand() / (float)RAND_MAX - 0.5f;
        if (type == GGML_TYPE_F32)
            memcpy(w->data, a, M * K * sizeof(float));
        else {
            float importance[K];
            for (int i = 0; i < K; i++)
                importance[i] = 1.0f;
            ggml_quantize_chunk(type, a, w->data, 0, M, K,
                                ggml_quantize_requires_imatrix(type) ? importance : NULL);
            for (int i = 0; i < M; i++)
                ggml_get_type_traits(type)->to_float((char *)w->data + i * w->nb[1], a + i * K, K);
        }
        memset(out, 0, M * n * sizeof(float));
        CHECK(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        double err = 0, norm = 0;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < M; j++) {
                double ref = 0;
                for (int l = 0; l < K; l++)
                    ref += (double)a[j * K + l] * b[i * K + l];
                double diff = out[i * M + j] - ref;
                norm += ref * ref;
                err += diff * diff;
            }
        double relative = sqrt(err / norm);
        printf("%s tokens=%d pass=%d relative_rms=%g\n", ggml_type_name(type), n, pass, relative);
        CHECK(relative < (type == GGML_TYPE_F32 ? 0.00001 : 0.02));
    }
    // A hit must reproduce the previous output even after clearing the destination.
    memcpy(a, out, M * n * sizeof(float));
    memset(out, 0, M * n * sizeof(float));
    CHECK(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    for (int i = 0; i < M * n; ++i)
        CHECK(fabsf(a[i] - out[i]) < 1e-5f);
    ggml_backend_buffer_free(w->buffer);
    free(a);
    ggml_free(ctx);
}

// A weight matrix large enough to exercise the separate single-token shader.
// Compare against both ggml CPU and decoded reference weights.
static void vector_test(ggml_backend_t backend) {
    enum { K = 512, M = 32768 };
    bool q8 = getenv("HELIX_TEST_Q8") != NULL;
    bool q4 = getenv("HELIX_DIRECT_Q4") && !strcmp(getenv("HELIX_DIRECT_Q4"), "1");
    struct ggml_context *ctx = ggml_init((struct ggml_init_params){.mem_size = 26 * 1024 * 1024});
    struct ggml_tensor *w = ggml_new_tensor_2d(ctx,
                                               q4   ? GGML_TYPE_Q4_K
                                               : q8 ? GGML_TYPE_Q8_0
                                                    : GGML_TYPE_Q6_K,
                                               K, M);
    ggml_set_name(w, q4 ? "blk.0.ffn_gate.weight" : "output.weight");
    struct ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
    struct ggml_tensor *y = ggml_mul_mat(ctx, w, x);
    CHECK(!ggml_backend_supports_op(backend, y));
    w->buffer = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(w));
    CHECK(w->buffer);
    ggml_backend_buffer_set_usage(w->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    w->data = ggml_backend_buffer_get_base(w->buffer);
    CHECK(ggml_backend_supports_op(backend, y));
    struct ggml_cgraph *graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, y);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    CHECK(cpu);
    float row[K];
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < K; j++)
            row[j] = rand() / (float)RAND_MAX - 0.5f;
        ggml_quantize_chunk(w->type, row, (char *)w->data + i * w->nb[1], 0, 1, K, NULL);
    }
    if (!q4 && !q8) {
        // Exercise subnormal FP16 multipliers and signed scale endpoints on
        // both sides of a 1024-row texture boundary.
        for (int i = 1022; i < 1026; ++i) {
            uint8_t *block = (uint8_t *)w->data + i * w->nb[1];
            for (int j = 0; j < 16; ++j)
                block[192 + j] = j % 2 ? 127 : 128;
            uint16_t half = i % 2 ? 0x8200 : 0x0200;
            memcpy(block + 208, &half, sizeof(half));
        }
    }
    struct ggml_tensor *second = NULL, *z = NULL;
    if (q4 && getenv("HELIX_TEST_PAIR")) {
        second = ggml_dup_tensor(ctx, w);
        second->buffer = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(w));
        CHECK(second->buffer);
        ggml_backend_buffer_set_usage(second->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        second->data = ggml_backend_buffer_get_base(second->buffer);
        for (int r = 0; r < M; r++)
            memcpy((char *)second->data + r * w->nb[1], (char *)w->data + (M - 1 - r) * w->nb[1], w->nb[1]);
        z = ggml_mul_mat(ctx, second, x);
        ggml_build_forward_expand(graph, z);
    }
    float other_input[K], other_output[M];
    void *orig_x = x->data, *orig_y = y->data;
    for (int pass = 0; pass < 3; pass++) {
        x->data = pass == 1 ? other_input : orig_x;
        y->data = pass == 1 ? other_output : orig_y;
        float *input = x->data;
        for (int j = 0; j < K; j++)
            input[j] = rand() / (float)RAND_MAX - 0.5f;
        if (q4 && pass == 2) {
            // Exercise a zero superblock and equal-magnitude signed extrema.
            memset(input, 0, 256 * sizeof(float));
            input[256] = -0.5f;
            input[257] = 0.5f;
        }
        CHECK(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
        float host[M];
        memcpy(host, y->data, sizeof(host));
        memset(y->data, 0, sizeof(host));
        if (z)
            memset(z->data, 0, sizeof(host));
        CHECK(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        int different = 0;
        float max_error = 0;
        double err = 0, norm = 0;
        for (int i = 0; i < M; i++) {
            ggml_get_type_traits(w->type)->to_float((char *)w->data + i * w->nb[1], row, K);
            double ref = 0;
            for (int j = 0; j < K; j++)
                ref += (double)row[j] * input[j];
            if (z) {
                float reversed = ((float *)z->data)[M - 1 - i];
                CHECK(fabsf(reversed - host[i]) < 0.0001f);
                float diff = fabsf(reversed - ((float *)y->data)[i]);
                CHECK(diff < 0.0001f);
                if (diff > 0)
                    different++;
                if (diff > max_error)
                    max_error = diff;
            }
            double delta = ((float *)y->data)[i] - ref;
            CHECK(fabsf(((float *)y->data)[i] - host[i]) < 0.0001f);
            err += delta * delta;
            norm += ref * ref;
        }
        if (z)
            fprintf(stderr, "Q4_K paired rows: different=%d max_abs_error=%g\n", different, max_error);
        CHECK(sqrt(err / norm) < 0.02);
    }
    ggml_backend_free(cpu);
    if (second)
        ggml_backend_buffer_free(second->buffer);
    ggml_backend_buffer_free(w->buffer);
    ggml_free(ctx);
}

static void attention_test(ggml_backend_t backend, int d, bool packed) {
    int N = packed ? 1 : 128, M = packed ? 2304 : 256, H = packed ? 28 : 4, KV = packed ? 4 : 2;
    enum ggml_type type = packed ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    struct ggml_context *ctx = ggml_init((struct ggml_init_params){.mem_size = 4 * 1024 * 1024});
    struct ggml_tensor *q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, N, H);
    struct ggml_tensor *k = ggml_new_tensor_3d(ctx, type, d, M, KV);
    struct ggml_tensor *v = ggml_new_tensor_3d(ctx, type, d, M, KV);
    struct ggml_tensor *mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, M, N);
    for (int i = 0; i < d * N * H; i++)
        ((float *)q->data)[i] = rand() / (float)RAND_MAX - 0.5f;
    if (packed) {
        // Realistic interleaved KV heads and a padded context.
        k->nb[1] = v->nb[1] = KV * ggml_row_size(type, d);
        k->nb[2] = v->nb[2] = ggml_row_size(type, d);
        float row[128];
        for (int i = 0; i < M * KV; i++) {
            for (int j = 0; j < d; j++)
                row[j] = rand() / (float)RAND_MAX * 4 - 2;
            ggml_quantize_chunk(type, row, (char *)k->data + i * k->nb[2], 0, 1, d, NULL);
            for (int j = 0; j < d; j++)
                row[j] = rand() / (float)RAND_MAX - 0.5f;
            ggml_quantize_chunk(type, row, (char *)v->data + i * v->nb[2], 0, 1, d, NULL);
        }
    } else
        for (int i = 0; i < d * M * KV; i++) {
            ((ggml_fp16_t *)k->data)[i] = ggml_fp32_to_fp16(rand() / (float)RAND_MAX - 0.5f);
            ((ggml_fp16_t *)v->data)[i] = ggml_fp32_to_fp16(rand() / (float)RAND_MAX - 0.5f);
        }
    for (int i = 0; i < N * M; i++)
        ((ggml_fp16_t *)mask->data)[i] = ggml_fp32_to_fp16((packed ? i > 2086 || i % 13 == 0 : i % M > i / M)
                                                               ? -INFINITY
                                                               : (packed && i % 3 == 0 ? -0.5f : 0));
    float scale = 1.f / sqrtf(d);
    CHECK(!ggml_backend_supports_op(backend, ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 1, 0)));
    struct ggml_tensor *y = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 0, 0);
    CHECK(ggml_backend_supports_op(backend, y));
    struct ggml_cgraph *graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, y);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    CHECK(cpu && ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
    float *host = malloc(ggml_nbytes(y));
    CHECK(host);
    memcpy(host, y->data, ggml_nbytes(y));
    memset(y->data, 0, ggml_nbytes(y));
    CHECK(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    float maxerr = 0;
    for (int i = 0; i < d * N * H; i++) {
        float err = fabsf(host[i] - ((float *)y->data)[i]);
        CHECK(isfinite(err));
        if (err > maxerr)
            maxerr = err;
    }
    fprintf(stderr, "helixcore: attention d=%d max_error=%g\n", d, maxerr);
    CHECK(maxerr < (packed ? 0.00001f : 0.001f));
    free(host);
    ggml_backend_free(cpu);
    ggml_free(ctx);
}

int main(int argc, char **argv) {
    struct schedule clock_test = {0};
    schedule_init(&clock_test, 1024);
    CHECK(schedule_begin(&clock_test, 100) == 0);
    CHECK(schedule_begin(&clock_test, 120) == 1024);
    CHECK(schedule_begin(&clock_test, 10000) == 1024);
    CHECK(clock_test.gaps == 1 && clock_test.probes == 1);
    CHECK(schedule_begin(&clock_test, 10015) == 0);
    CHECK(clock_test.times[0][0] == 20 && clock_test.times[1][0] == 15);
    struct schedule plan = {0};
    schedule_init(&plan, 8192);
    CHECK(plan.count == 4);
    for (int i = 0; i < 12; i++)
        schedule_record(&plan, i == 2 ? 1000 : plan.next == 2 ? 8 : 10);
    CHECK(plan.rows[plan.next] == 6144);
    for (int i = 0; i < 8; i++)
        schedule_record(&plan, 20);
    CHECK(!plan.held && !plan.next);
    for (int i = 0; i < 12; i++)
        schedule_record(&plan, plan.next ? 11 : 10);
    CHECK(plan.rows[plan.next] == 0 && plan.held == 256);
    for (int i = 0; i < 256; i++)
        schedule_record(&plan, 10);
    CHECK(!plan.held);
    for (int i = 0; i < 12; i++)
        schedule_record(&plan, plan.next ? 995 : 1000);
    CHECK(plan.best == 0);
    struct schedule tie = {0};
    schedule_init(&tie, 8192);
    for (int i = 0; i < 12; i++) {
        // A projection win may break a token tie. Slower tokens must lose.
        const uint64_t costs[] = {100, 80, 70, 95}, times[] = {1000, 998, 1001, 997};
        tie.last_cost = costs[tie.next];
        schedule_record(&tie, times[tie.next]);
    }
    CHECK(tie.best == 1);
    struct schedule pressure = {0};
    schedule_init(&pressure, 8192);
    for (int i = 0; i < 12; i++) {
        const uint64_t times[] = {1000, 985, 980, 990};
        pressure.last_cost = 100;
        pressure.last_wait = pressure.next == 2 ? 12 : 0;
        schedule_record(&pressure, times[pressure.next]);
    }
    CHECK(pressure.best == 1 && pressure.held);
    pressure.last_wait = 10;
    for (int i = 0; i < 3; i++)
        schedule_record(&pressure, 1001);
    CHECK(pressure.held);
    schedule_record(&pressure, 1001);
    CHECK(!pressure.held && pressure.next == 0);
    for (int i = 0; i < 12; i++) {
        pressure.last_wait = pressure.next == 3 ? 10 : 0;
        schedule_record(&pressure, pressure.next == 3 ? 950 : 1000);
    }
    CHECK(pressure.best == 3);
    CHECK(argc == 2);
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("HelixCore");
    CHECK(dev);
    ggml_backend_t backend = ggml_backend_dev_init(dev, NULL);
    CHECK(backend);
    enum ggml_type types[] = {GGML_TYPE_F32,    GGML_TYPE_F16,   GGML_TYPE_BF16,    GGML_TYPE_Q4_0,
                              GGML_TYPE_Q4_1,   GGML_TYPE_Q5_0,  GGML_TYPE_Q5_1,    GGML_TYPE_Q8_0,
                              GGML_TYPE_Q2_K,   GGML_TYPE_Q3_K,  GGML_TYPE_Q4_K,    GGML_TYPE_Q5_K,
                              GGML_TYPE_Q6_K,   GGML_TYPE_Q1_0,  GGML_TYPE_Q2_0,    GGML_TYPE_MXFP4,
                              GGML_TYPE_TQ1_0,  GGML_TYPE_TQ2_0, GGML_TYPE_IQ4_NL,  GGML_TYPE_IQ4_XS,
                              GGML_TYPE_IQ2_S,  GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_XXS,
                              GGML_TYPE_IQ2_XS, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M};
    if (!getenv("HELIX_VECTOR_TEST_ONLY"))
        for (size_t i = 0; i < sizeof(types) / sizeof(*types); i++)
            test(backend, types[i], 33 + i % 4);
    if (getenv("HELIX_TEST_ATTN")) {
        attention_test(backend, 64, false);
        attention_test(backend, 128, false);
    }
    if (getenv("HELIX_DIRECT_KV")) {
        attention_test(backend, 64, true);
        attention_test(backend, 128, true);
        attention_test(backend, 128, true);
    }
    vector_test(backend);
    ggml_backend_free(backend);
    ggml_quantize_free();
    return 0;
}
