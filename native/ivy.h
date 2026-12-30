// Single-token CPU tail for Ivy Bridge. Keep the weights in their GGUF
// layout and share the input quantization with the OpenGL projection.
#pragma once
#include <stdint.h>
#include <stdatomic.h>
#include <string.h>

struct ivy_input {
    atomic_int next_row;
    int8_t codes[8192];
    int16_t sums[8192 / 16];
    float scales[8192 / 32];
};

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#include <cpuid.h>
#define IVY __attribute__((target("avx,ssse3,sse4.1,f16c")))

static bool ivy_available(void) {
    unsigned a, b, c, d;
    unsigned mask = bit_AVX | bit_OSXSAVE | bit_SSSE3 | bit_SSE4_1 | bit_F16C;
    if (!__get_cpuid(1, &a, &b, &c, &d) || (c & mask) != mask)
        return false;
    __asm__ volatile("xgetbv" : "=a"(a), "=d"(d) : "c"(0));
    return (a & 6) == 6;
}

static IVY inline __m128i load16(const void *p) { return _mm_loadu_si128((const __m128i *)p); }

static IVY inline float half_scale(const uint8_t *p) {
    uint16_t bits;
    memcpy(&bits, p, 2);
    return _cvtsh_ss(bits);
}

static IVY inline float reduce4(__m128 v) {
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    return _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps(v, v, 1)));
}

static IVY float dot8(const uint8_t *w, const struct ivy_input *x, int k) {
    __m128 sum = _mm_setzero_ps();
#pragma GCC unroll 2
    for (int i = 0; i < k; i += 32, w += 34) {
        __m128i a = load16(w + 2), b = load16(w + 18);
        // Activation codes are in [-127,127], so sign changes cannot overflow.
        __m128i lo = _mm_maddubs_epi16(_mm_abs_epi8(a), _mm_sign_epi8(load16(x->codes + i), a));
        __m128i hi = _mm_maddubs_epi16(_mm_abs_epi8(b), _mm_sign_epi8(load16(x->codes + i + 16), b));
        __m128i ones = _mm_set1_epi16(1);
        __m128i acc = _mm_add_epi32(_mm_madd_epi16(lo, ones), _mm_madd_epi16(hi, ones));
        __m128 scale = _mm_set1_ps(half_scale(w) * x->scales[i / 32]);
        sum = _mm_add_ps(sum, _mm_mul_ps(scale, _mm_cvtepi32_ps(acc)));
    }
    return reduce4(sum);
}

static IVY float dot6(const uint8_t *w, const struct ivy_input *x, int k) {
    __m128 sum = _mm_setzero_ps();
    for (int i = 0; i < k; i += 256, w += 210) {
        __m128i scales = load16(w + 192);
        // Apply the -32 offset once per group using precomputed input sums.
        __m128i bias = _mm_add_epi32(
            _mm_madd_epi16(_mm_cvtepi8_epi16(scales), load16(x->sums + i / 16)),
            _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_srli_si128(scales, 8)), load16(x->sums + i / 16 + 8)));
        __m128i acc = _mm_sub_epi32(_mm_setzero_si128(), _mm_slli_epi32(bias, 5));
        for (int j = 0; j < 2; j++) {
            __m128i expanded = _mm_cvtepi8_epi16(scales);
            scales = _mm_srli_si128(scales, 8);
            for (int l = 0; l < 2; l++) {
                __m128i hi = load16(w + 128 + j * 32 + l * 16);
                __m128i a = load16(w + j * 64 + l * 16), b = load16(w + j * 64 + 32 + l * 16);
#pragma GCC unroll 4
                for (int g = 0; g < 4; g++) {
                    __m128i lo = (g & 1) ? b : a;
                    if (g >= 2)
                        lo = _mm_srli_epi16(lo, 4);
                    __m128i q = _mm_or_si128(_mm_and_si128(lo, _mm_set1_epi8(15)),
                                             _mm_and_si128(_mm_slli_epi16(hi, 4), _mm_set1_epi8(48)));
                    hi = _mm_srli_epi16(hi, 2);
                    int idx = 8 * j + 2 * g + l;
                    __m128i pairs = _mm_maddubs_epi16(q, load16(x->codes + i + idx * 16));
                    __m128i sc = _mm_shuffle_epi8(expanded, _mm_set1_epi16(0x0100 + 0x0202 * (2 * g + l)));
                    acc = _mm_add_epi32(acc, _mm_madd_epi16(pairs, sc));
                }
            }
        }
        __m128 scale = _mm_set1_ps(half_scale(w + 208) * x->scales[i / 256]);
        sum = _mm_add_ps(sum, _mm_mul_ps(scale, _mm_cvtepi32_ps(acc)));
    }
    return reduce4(sum);
}

static IVY void ivy_tail(struct ggml_tensor *dst, int ith, int nth, void *data) {
    const struct ggml_tensor *w = dst->src[0];
    struct ivy_input *input = data;
    // Stream consecutive tiles and let the first idle worker take the next tile.
    for (;;) {
        int lo = atomic_fetch_add_explicit(&input->next_row, 256, memory_order_relaxed);
        if (lo >= w->ne[1])
            break;
        int end = lo + 256 < w->ne[1] ? lo + 256 : w->ne[1];
        for (int r = lo; r < end; r++) {
            const uint8_t *row = (const uint8_t *)w->data + r * w->nb[1];
            ((float *)dst->data)[r] =
                w->type == GGML_TYPE_Q6_K ? dot6(row, data, w->ne[0]) : dot8(row, data, w->ne[0]);
        }
    }
}
#else
static bool ivy_available(void) { return false; }
#define ivy_tail NULL
#endif
