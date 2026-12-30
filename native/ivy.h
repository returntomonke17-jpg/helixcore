// Single-token CPU tail for Ivy Bridge. Keep the weights in their GGUF
// layout and share the input quantization with the OpenGL projection.
#pragma once
#include <stdint.h>
#include <stdatomic.h>
#include <string.h>

struct ivy_input {
    atomic_int next_row;
    int end_row;
    char pad[64];
    int8_t codes[32768];
    int16_t sums[32768 / 32];
    float scales[8192 / 32];
};

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#include <cpuid.h>
#define IVY __attribute__((target("avx,ssse3,sse4.1,f16c")))

static bool detect_ivy(void) {
    unsigned a, b, c, d;
    unsigned mask = bit_AVX | bit_OSXSAVE | bit_SSSE3 | bit_SSE4_1 | bit_F16C;
    if (!__get_cpuid(1, &a, &b, &c, &d) || (c & mask) != mask)
        return false;
    __asm__ volatile("xgetbv" : "=a"(a), "=d"(d) : "c"(0));
    return (a & 6) == 6;
}

static bool ivy_available(void) {
    // CPUID serializes execution. Avoid repeating it for every hidden layer.
    static atomic_int cached = 0;
    int result = atomic_load_explicit(&cached, memory_order_relaxed);
    if (!result) {
        result = detect_ivy() ? 1 : -1;
        atomic_store_explicit(&cached, result, memory_order_relaxed);
    }
    return result > 0;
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

// Quantize once per vector. The signed extremum follows Q8_K's first tie rule.
// Q4_K needs one sum per 32 inputs, so compute those while codes are hot.
static IVY bool prepare4(struct ivy_input *x, const float *src, int k) {
    const __m128i one = _mm_set1_epi8(1);
    for (int b = 0; b < k; b += 256) {
        float peak = 0;
        for (int j = b; j < b + 256; j++) {
            if (!isfinite(src[j]))
                return false;
            if (fabsf(src[j]) > fabsf(peak))
                peak = src[j];
        }
        float inv = peak ? -127.f / peak : 0;
        if (!isfinite(inv))
            return false;
        x->scales[b / 256] = peak ? 1.f / inv : 0;
        __m128 factor = _mm_set1_ps(inv);
        for (int i = b; i < b + 256; i += 32) {
            __m128i sum = _mm_setzero_si128();
            for (int j = i; j < i + 32; j += 16) {
                __m128i a = _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(src + j), factor));
                __m128i c = _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(src + j + 4), factor));
                __m128i d = _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(src + j + 8), factor));
                __m128i e = _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(src + j + 12), factor));
                __m128i q = _mm_packs_epi16(_mm_packs_epi32(a, c), _mm_packs_epi32(d, e));
                _mm_storeu_si128((__m128i *)(x->codes + j), q);
                sum = _mm_add_epi16(sum, _mm_maddubs_epi16(one, q));
            }
            sum = _mm_hadd_epi16(sum, sum);
            sum = _mm_hadd_epi16(sum, sum);
            x->sums[i / 32] = (int16_t)_mm_extract_epi16(_mm_hadd_epi16(sum, sum), 0);
        }
    }
    return true;
}

// Dot one packed 144-byte Q4_K superblock at a time. Metadata consists of
// eight six-bit scales and eight six-bit minima in twelve bytes.
static IVY float dot4(const uint8_t *w, const struct ivy_input *x, int k) {
    const __m128i nib = _mm_set1_epi8(15);
    __m128 sum = _mm_setzero_ps(), offset = _mm_setzero_ps();
    for (int i = 0; i < k; i += 256, w += 144) {
        __m128i meta = load16(w + 4);
        __m128i first = _mm_and_si128(meta, _mm_set1_epi8(63));
        __m128i tail = _mm_srli_si128(meta, 8);
        __m128i low = _mm_unpacklo_epi32(tail, _mm_srli_epi16(tail, 4));
        __m128i last =
            _mm_or_si128(_mm_and_si128(low, nib), _mm_and_si128(_mm_srli_epi16(meta, 2), _mm_set1_epi8(48)));
        __m128i fields = _mm_unpacklo_epi32(first, last);
        __m128i scales = _mm_cvtepu8_epi16(fields);
        __m128i mins = _mm_cvtepu8_epi16(_mm_srli_si128(fields, 8));
        __m128i bias = _mm_madd_epi16(mins, load16(x->sums + i / 32));
        __m128i acc = _mm_setzero_si128();
#pragma GCC unroll 4
        for (int g = 0; g < 4; g++) {
            const int8_t *q = x->codes + i + 64 * g;
            __m128i a = load16(w + 16 + 32 * g), b = load16(w + 32 + 32 * g);
            // Four products per lane fit in int16 (4 * 15 * 127).
            __m128i lo = _mm_add_epi16(_mm_maddubs_epi16(_mm_and_si128(a, nib), load16(q)),
                                       _mm_maddubs_epi16(_mm_and_si128(b, nib), load16(q + 16)));
            __m128i hi =
                _mm_add_epi16(_mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(a, 4), nib), load16(q + 32)),
                              _mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(b, 4), nib), load16(q + 48)));
            __m128i sl = _mm_shuffle_epi8(scales, _mm_set1_epi16(0x0100 + 0x0404 * g));
            __m128i sh = _mm_shuffle_epi8(scales, _mm_set1_epi16(0x0302 + 0x0404 * g));
            acc = _mm_add_epi32(acc, _mm_add_epi32(_mm_madd_epi16(lo, sl), _mm_madd_epi16(hi, sh)));
        }
        float d = x->scales[i / 256];
        sum = _mm_add_ps(sum, _mm_mul_ps(_mm_cvtepi32_ps(acc), _mm_set1_ps(d * half_scale(w))));
        offset = _mm_add_ps(offset, _mm_mul_ps(_mm_cvtepi32_ps(bias), _mm_set1_ps(d * half_scale(w + 2))));
    }
    return reduce4(sum) - reduce4(offset);
}

static IVY float dot8_codes(const uint8_t *w, const int8_t *codes, const float *scales, int k) {
    __m128 sum = _mm_setzero_ps();
#pragma GCC unroll 2
    for (int i = 0; i < k; i += 32, w += 34) {
        __m128i a = load16(w + 2), b = load16(w + 18);
        // Activation codes are in [-127,127], so sign changes cannot overflow.
        __m128i lo = _mm_maddubs_epi16(_mm_abs_epi8(a), _mm_sign_epi8(load16(codes + i), a));
        __m128i hi = _mm_maddubs_epi16(_mm_abs_epi8(b), _mm_sign_epi8(load16(codes + i + 16), b));
        __m128i ones = _mm_set1_epi16(1);
        __m128i acc = _mm_add_epi32(_mm_madd_epi16(lo, ones), _mm_madd_epi16(hi, ones));
        __m128 scale = _mm_set1_ps(half_scale(w) * scales[i / 32]);
        sum = _mm_add_ps(sum, _mm_mul_ps(scale, _mm_cvtepi32_ps(acc)));
    }
    return reduce4(sum);
}

static IVY float dot8(const uint8_t *w, const struct ivy_input *x, int k) {
    return dot8_codes(w, x->codes, x->scales, k);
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
    // Small key/value projections still need enough tiles for four workers.
    int tile = w->type == GGML_TYPE_Q4_K ? (w->ne[1] <= 1024 ? 32 : 128) : 256;
    // Stream consecutive tiles and let the first idle worker take the next tile.
    for (;;) {
        int lo = atomic_fetch_add_explicit(&input->next_row, tile, memory_order_relaxed);
        if (lo >= input->end_row)
            break;
        int end = lo + tile < input->end_row ? lo + tile : input->end_row;
        for (int r = lo; r < end; r++) {
            const uint8_t *row = (const uint8_t *)w->data + r * w->nb[1];
            ((float *)dst->data)[r] = w->type == GGML_TYPE_Q4_K   ? dot4(row, data, w->ne[0])
                                      : w->type == GGML_TYPE_Q6_K ? dot6(row, data, w->ne[0])
                                                                  : dot8(row, data, w->ne[0]);
        }
    }
}
#else
static bool ivy_available(void) { return false; }
#define ivy_tail NULL
#define prepare4(x, src, k) false
#endif
