// Single-token grouped-query attention over the original Q8_0 cache.
#pragma once
static bool kv_shape(const struct ggml_tensor *t) {
    if (t->op != GGML_OP_FLASH_ATTN_EXT || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
        t->op_params[1] || t->op_params[2] || t->op_params[4])
        return false;
    for (int i = 4; i < GGML_MAX_SRC; ++i)
        if (t->src[i])
            return false;
    const struct ggml_tensor *q = t->src[0], *k = t->src[1], *v = t->src[2], *mask = t->src[3];
    if (!q || !k || !v || !mask || q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_Q8_0 ||
        v->type != GGML_TYPE_Q8_0 || mask->type != GGML_TYPE_F16 || !ggml_are_same_shape(k, v))
        return false;
    int64_t d = q->ne[0], heads = q->ne[2], kv = k->ne[2], m = k->ne[1];
    return (d == 64 || d == 128) && q->ne[1] == 1 && q->ne[3] == 1 && q->nb[0] == 4 && heads >= 1 &&
           heads <= 64 && kv >= 1 && heads % kv == 0 && heads / kv <= 8 && k->ne[0] == d && k->ne[3] == 1 &&
           k->nb[0] == 34 && v->nb[0] == 34 && m >= 256 && m <= 65536 && mask->ne[0] == m &&
           ggml_nelements(mask) == m && mask->nb[0] == 2 && t->ne[0] == d && t->ne[1] == heads &&
           t->ne[2] == 1 && t->ne[3] == 1;
}

#ifdef IVY
// One worker per KV head. Reuse each decoded value across up to eight queries.
// Keep a running softmax, so scratch is independent of sequence length.
static IVY void kv_worker(struct ggml_tensor *dst, int ith, int nth, void *data) {
    const struct ggml_tensor *t = *(struct ggml_tensor **)data;
    const struct ggml_tensor *q = t->src[0], *k = t->src[1], *v = t->src[2];
    const uint16_t *mask = t->src[3]->data;
    int d = q->ne[0], group = q->ne[2] / k->ne[2];
    float scale;
    memcpy(&scale, t->op_params, 4);
    for (int h = ith; h < k->ne[2]; h += nth) {
        int8_t codes[8][128];
        float scales[8][4], maximum[8], sum[8] = {0}, acc[8][128] = {{0}};
        for (int a = 0; a < group; a++) {
            const float *src = (const float *)((const char *)q->data + (h * group + a) * q->nb[2]);
            maximum[a] = -INFINITY;
            for (int i = 0; i < d; i += 32) {
                float peak = 0;
                for (int j = 0; j < 32; j++)
                    peak = fmaxf(peak, fabsf(src[i + j]));
                float step = peak / 127.f;
                scales[a][i / 32] = _cvtsh_ss(_cvtss_sh(step, 0));
                float inv = peak ? 127.f / peak : 0;
                if (!isfinite(inv) || !isfinite(scales[a][i / 32])) {
                    ((float *)dst->data)[(h * group + a) * d] = NAN;
                    return;
                }
                for (int j = 0; j < 32; j++) {
                    float code = nearbyintf(src[i + j] * inv);
                    if (!(code >= -127 && code <= 127)) {
                        // The caller checks output finiteness and retries the full op on ggml.
                        ((float *)dst->data)[(h * group + a) * d] = NAN;
                        return;
                    }
                    codes[a][i + j] = (int8_t)code;
                }
            }
        }
        for (int r = 0; r < k->ne[1]; r++) {
            if (mask[r] == 0xfc00)
                continue;
            float bias = _cvtsh_ss(mask[r]);
            const uint8_t *key = (const uint8_t *)k->data + h * k->nb[2] + r * k->nb[1];
            const uint8_t *val = (const uint8_t *)v->data + h * v->nb[2] + r * v->nb[1];
            float value[128];
            for (int i = 0; i < d; i += 32, val += 34) {
                __m256 factor = _mm256_set1_ps(half_scale(val));
                for (int j = 0; j < 32; j += 8) {
                    __m128i x = _mm_loadl_epi64((const __m128i *)(val + 2 + j));
                    __m128i wide = _mm_cvtepi8_epi16(x);
                    __m256 vec = _mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(wide)));
                    vec = _mm256_insertf128_ps(
                        vec, _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_srli_si128(wide, 8))), 1);
                    _mm256_storeu_ps(value + i + j, _mm256_mul_ps(vec, factor));
                }
            }
            for (int a = 0; a < group; a++) {
                float s = dot8_codes(key, codes[a], scales[a], d) * scale + bias;
                float weight = 1;
                if (s > maximum[a]) {
                    float rescale = expf(maximum[a] - s);
                    maximum[a] = s;
                    sum[a] *= rescale;
                    for (int j = 0; j < d; j++)
                        acc[a][j] *= rescale;
                } else
                    weight = expf(s - maximum[a]);
                sum[a] += weight;
                for (int j = 0; j < d; j += 8)
                    _mm256_storeu_ps(acc[a] + j, _mm256_add_ps(_mm256_loadu_ps(acc[a] + j),
                                                               _mm256_mul_ps(_mm256_set1_ps(weight),
                                                                             _mm256_loadu_ps(value + j))));
            }
        }
        for (int a = 0; a < group; a++) {
            float *out = (float *)dst->data + (h * group + a) * d;
            float norm = sum[a] ? 1.f / sum[a] : 0;
            for (int j = 0; j < d; j++)
                out[j] = acc[a][j] * norm;
        }
    }
}
#else
#define kv_worker NULL
#endif
