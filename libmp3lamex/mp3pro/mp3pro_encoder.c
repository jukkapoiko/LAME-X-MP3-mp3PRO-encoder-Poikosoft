/*
 LAME-X | LAME extended MP3 encoder 
 Modified by Jukka Poikolainen / Poikosoft / https://www.poikosoft.com
 mp3PRO Copyright(c) Jukka Poikolainen & Poikosoft
*/
/* Native scalar Float64 mp3PRO envelope analysis and packet writing.
 * Development implementation. LGPL-2.0-or-later. */
#include "mp3pro_encoder.h"
#if LAME_ENABLE_MP3PRO
#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(_M_IX86) || defined(_M_X64) || defined(__i386__) || defined(__x86_64__)
#include <immintrin.h>
#define PRO_X86 1
#if defined(__GNUC__) || defined(__clang__)
#define PRO_SSE2 __attribute__((target("sse2"),force_align_arg_pointer))
#define PRO_AVX __attribute__((target("avx"),force_align_arg_pointer))
#else
#define PRO_SSE2
#define PRO_AVX
#endif
#endif


#include "mp3pro_qmf_window.inc"
#include "mp3pro_codebook.inc"

struct mp3pro_bands {
    int rate, start, stop, xover, freq_scale, alter, noise_bands;
    int nh, nl, nq, hi[65], lo[65], noise[65];
};

#include "mp3pro_bands.inc"

struct complex64 {
    double r, i;
};

struct mp3pro_encoder;
struct tonal_state;

struct prediction_stats {
    struct complex64 p01, p02, p12;
    double p00, p11, p22;
};


/* Only resolved kernel pointers belong to the instance. The immutable
 * policy table below uses the CPU/OS-validated tier from the MP3 core.
 * The SBR analysis always operates in Float64. */
struct mp3pro_simd_dispatch {
	void (*window)(const double *, const struct complex64 *, struct complex64 *);
    void (*fft)(const struct mp3pro_encoder *, struct complex64 *);
    void (*patch_stats)(const struct mp3pro_encoder *, const struct tonal_state *,
                        const struct complex64 [32][64], const struct complex64 *,
                        const struct complex64 *, const double [4], const double [4],
                        struct prediction_stats [4][64]);
	void (*patch_mean)(const double [18][64], double *, int, int, int, int);
	void (*energy)(const double [18][64], double [18][64],
	               const double *, const double *, int, int, int, int);
};

struct tonal_state {
    struct complex64 history[8][64], a[64], b[64];
    double bw;
    int mode, valid, wave, noise[64], noise_valid[64];
};

/* Candidate envelopes and optional native wave reconstruction. */
struct wave_plan {
    int band, mode, flag, bits, scale, sample[18];
    double amplitude[18]; /* decoder fade weights */
    double projection_error;
};

struct envelope_plan {
    int grid, high, invf, split, limiter;
    int level[4][64], noise[2][64];
    double error;
    double image_energy[3], image_ratio[3];
    struct wave_plan wave, wave2;
};

enum { BASE_PLAN_COUNT = 14, REFINED_PLAN_COUNT = 28, SINGLE_PLAN_COUNT = 56, PLAN_COUNT = 84 };

struct model_input {
    double slot_root[18], image[3], pair_root[9][48], pair_total_root[9];
    int attack[18];
    double total, band[64], high_total;
};

/* Large temporary buffers are owned by the encoder instance. The encoder
 * already serializes frame calls per instance; distinct instances never
 * share scratch memory. A single zero-initialized allocation owns both
 * persistent state and scratch, so no additional allocation can fail. */
/* Wave quantization depends on the original channel slots, not the
 * envelope reconstruction. Cache only the legal scale candidates for
 * bands actually visited. Sixteen bands can pass the lowest trial gate;
 * an overflow entry preserves correctness even outside that bound. */
struct wave_quant {
    double error;
    unsigned char mode, bits, scale;
    signed char sample[18];
};
struct wave_band_cache {
    int valid, prepared, count;
    double proj[18], root[18];
    struct wave_quant quant[3 * 2 * 32];
};
struct wave_cache {
    int count, map[64];
    struct wave_band_cache band[17], overflow;
};
struct frame_scratch {
    double next[2][640];
    struct tonal_state tonal[2];
    struct complex64 channel_slots[2][32][64];
    double power[2][18][64], patched[2][18][64];
    struct envelope_plan fallback[2];
    struct model_input model[2];
    struct wave_cache wave_cache;
    double prediction[18][64]; /* base reconstruction, reused within one candidate */
};

struct mp3pro_encoder {
    struct mp3pro_bands bands;
    int channels, adaptive, wave_enabled, kbps, lc_mode;
    int variable_quality;
    double fade[20];
    struct mp3pro_simd_dispatch simd;
    int source[64], patch[64];
    unsigned code[3][63], length[3][63];
    struct tonal_state tonal[2];
    double history[2][640];
    /* Six full-rate lookahead slots can become the next frame's first six
     * slots. Cache only committed analysis and require identical PCM bytes. */
    int lookahead_valid;
    double lookahead_pcm[384 * 2], lookahead_history[2][640];
    struct complex64 lookahead_slots[2][6][64];
    struct complex64 pre[128], post[64], twiddle[128];
    struct complex64 fft_twiddle[127];
    struct complex64 wave_axis[64];
    double envelope_energy[36], noise_ratio[31], wave_level[2][32];
    int image_region[64], limiter_groups;
    struct frame_scratch scratch;
};

static const int grid_border[3][5] = {
    { 0, 18, 0, 0, 0 },
    { 0, 10, 18, 0, 0 },
    { 0, 4, 10, 14, 18 }
};

struct writer {
    uint8_t bytes[257];
    size_t pos;
    int failed, count_only;
};

static struct complex64 multiply(struct complex64 a, struct complex64 b) {
    struct complex64 c = { a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r };

    return c;
}

static struct complex64 phasor(double phase) {
    struct complex64 c = { cos(phase), sin(phase) };

    return c;
}

static inline void fft128_reorder(struct complex64 x[128]) {
    int i;

    /* The radix-2 transform always has 128 inputs. The immutable swap
     * pairs remove the bit-reversal recurrence from each QMF slot. */
    static const unsigned char swaps[56][2] = {
        { 1, 64 }, { 2, 32 }, { 3, 96 }, { 4, 16 }, { 5, 80 }, { 6, 48 }, { 7, 112 },
        { 9, 72 }, { 10, 40 }, { 11, 104 }, { 12, 24 }, { 13, 88 }, { 14, 56 }, { 15, 120 },
        { 17, 68 }, { 18, 36 }, { 19, 100 }, { 21, 84 }, { 22, 52 }, { 23, 116 }, { 25, 76 },
        { 26, 44 }, { 27, 108 }, { 29, 92 }, { 30, 60 }, { 31, 124 }, { 33, 66 }, { 35, 98 },
        { 37, 82 }, { 38, 50 }, { 39, 114 }, { 41, 74 }, { 43, 106 }, { 45, 90 }, { 46, 58 },
        { 47, 122 }, { 49, 70 }, { 51, 102 }, { 53, 86 }, { 55, 118 }, { 57, 78 }, { 59, 110 },
        { 61, 94 }, { 63, 126 }, { 67, 97 }, { 69, 81 }, { 71, 113 }, { 75, 105 }, { 77, 89 },
        { 79, 121 }, { 83, 101 }, { 87, 117 }, { 91, 109 }, { 95, 125 }, { 103, 115 }, { 111, 123 }
    };

    for (i = 0; i < 56; ++i) {
        unsigned int a = swaps[i][0], b = swaps[i][1];
        struct complex64 v = x[a];

        x[a] = x[b];
        x[b] = v;
    }
}

static void fft128(const struct mp3pro_encoder *enc, struct complex64 x[128]) {
    int i, j, len;
    fft128_reorder(x);
    for (len = 2; len <= 128; len *= 2) {
        int step = 128 / len;

        for (i = 0; i < 128; i += len) {
            for (j = 0; j < len / 2; ++j) {
                struct complex64 a = x[i + j];
                struct complex64 b = multiply(x[i + j + len / 2], enc->twiddle[j * step]);

                x[i + j].r = a.r + b.r;
                x[i + j].i = a.i + b.i;
                x[i + j + len / 2].r = a.r - b.r;
                x[i + j + len / 2].i = a.i - b.i;
            }
        }
    }
}

#if PRO_X86
/** Two adjacent complex butterflies in parallel. Each real and imaginary
 * component uses the same multiply, add and subtract as the scalar FFT. */
static PRO_AVX void fft128_avx(const struct mp3pro_encoder *enc, struct complex64 x[128]) {
    int i, j, half;

    fft128_reorder(x);
    for (i = 0; i < 128; i += 2) {
        struct complex64 a = x[i];
        struct complex64 b = multiply(x[i + 1], enc->twiddle[0]);
        x[i].r = a.r + b.r;
        x[i].i = a.i + b.i;
        x[i + 1].r = a.r - b.r;
        x[i + 1].i = a.i - b.i;
    }
    for (half = 2; half <= 64; half *= 2) {
        const struct complex64 *w = enc->fft_twiddle + half - 1;
        for (i = 0; i < 128; i += 2 * half) {
            for (j = 0; j < half; j += 2) {
                __m256d a = _mm256_loadu_pd(&x[i + j].r);
                __m256d b = _mm256_loadu_pd(&x[i + j + half].r);
                __m256d v = _mm256_loadu_pd(&w[j].r);
                __m256d r = _mm256_mul_pd(b, _mm256_movedup_pd(v));
                __m256d q = _mm256_mul_pd(_mm256_permute_pd(b, 5),
                                          _mm256_permute_pd(v, 15));
                b = _mm256_addsub_pd(r, q);
                _mm256_storeu_pd(&x[i + j].r, _mm256_add_pd(a, b));
                _mm256_storeu_pd(&x[i + j + half].r, _mm256_sub_pd(a, b));
            }
        }
    }
}
#endif

static void window_scalar(const double *history, const struct complex64 *pre, struct complex64 *x) {
    /* Five independent window products per lane. Keep the original
     * addition order, including the initial addition to zero. This fixed
     * trip count lets the compiler vectorize across adjacent phases. */
    for (int i = 0; i < 128; ++i) {
        double v = 0.0 + history[i] * pro_qmf_window[i];

        v += history[i + 128] * pro_qmf_window[i + 128];
        v += history[i + 256] * pro_qmf_window[i + 256];
        v += history[i + 384] * pro_qmf_window[i + 384];
        v += history[i + 512] * pro_qmf_window[i + 512];
        x[i].r = v * pre[i].r;
        x[i].i = v * pre[i].i;
    }
}

#if PRO_X86
static PRO_SSE2 void window_sse2(const double *history, const struct complex64 *pre, struct complex64 *x) {
	for(int i = 0; i < 128; i += 2) {
		__m128d v = _mm_add_pd(_mm_setzero_pd(), _mm_mul_pd(_mm_loadu_pd(history+i), _mm_loadu_pd(pro_qmf_window+i)));
		for(int j = 128; j < 640; j += 128)
			v = _mm_add_pd(v, _mm_mul_pd(_mm_loadu_pd(history+i+j), _mm_loadu_pd(pro_qmf_window+i+j)));
		_mm_storeu_pd(&x[i].r, _mm_mul_pd(_mm_unpacklo_pd(v,v), _mm_loadu_pd(&pre[i].r)));
		_mm_storeu_pd(&x[i+1].r, _mm_mul_pd(_mm_unpackhi_pd(v,v), _mm_loadu_pd(&pre[i+1].r)));
	}
}
/** Four independent QMF window phases, without FMA or reassociation. */
static PRO_AVX void window_avx(const double *history, const struct complex64 *pre, struct complex64 *x) {
	for(int i = 0; i < 128; i += 4) {
		__m256d v = _mm256_add_pd(_mm256_setzero_pd(), _mm256_mul_pd(_mm256_loadu_pd(history+i), _mm256_loadu_pd(pro_qmf_window+i)));
		for(int j = 128; j < 640; j += 128)
			v = _mm256_add_pd(v, _mm256_mul_pd(_mm256_loadu_pd(history+i+j), _mm256_loadu_pd(pro_qmf_window+i+j)));
		__m256d lo = _mm256_unpacklo_pd(v, v), hi = _mm256_unpackhi_pd(v, v);
		_mm256_storeu_pd(&x[i].r, _mm256_mul_pd(_mm256_permute2f128_pd(lo, hi, 0x20), _mm256_loadu_pd(&pre[i].r)));
		_mm256_storeu_pd(&x[i+2].r, _mm256_mul_pd(_mm256_permute2f128_pd(lo, hi, 0x31), _mm256_loadu_pd(&pre[i+2].r)));
	}
}
#endif

/** Mean patch power. Each lane retains the original chronological sum. */
static void patch_mean_scalar(const double patch[18][64], double *mean, int kx, int k2, int l, int u) {
	for(int k = kx; k < k2; ++k) {
		double sum = 0;
		for(int t = l; t < u; ++t)
			sum += patch[t][k];
		mean[k] = sum / (u - l);
	}
}

/** Apply the gain-limited reconstruction model to each QMF slot. */
static void energy_scalar(const double patch[18][64], double out[18][64],
                          const double *g, const double *n, int kx, int k2, int l, int u) {
	for(int t = l; t < u; ++t)
		for(int k = kx; k < k2; ++k)
			out[t][k] = g[k] * patch[t][k] + n[k];
}

#if PRO_X86
/** Two independent band means. */
static PRO_SSE2 void patch_mean_sse2(const double patch[18][64], double *mean, int kx, int k2, int l, int u) {
	int k = kx;
	__m128d denom = _mm_set1_pd((double)(u - l));

	for(; k + 2 <= k2; k += 2) {
		__m128d sum = _mm_setzero_pd();
		for(int t = l; t < u; ++t)
			sum = _mm_add_pd(sum, _mm_loadu_pd(patch[t] + k));
		_mm_storeu_pd(mean + k, _mm_div_pd(sum, denom));
	}
	patch_mean_scalar(patch, mean, k, k2, l, u);
}

/** Four independent band means; no horizontal reduction. */
static PRO_AVX void patch_mean_avx(const double patch[18][64], double *mean, int kx, int k2, int l, int u) {
	int k = kx;
	__m256d denom = _mm256_set1_pd((double)(u - l));

	for(; k + 4 <= k2; k += 4) {
		__m256d sum = _mm256_setzero_pd();
		for(int t = l; t < u; ++t)
			sum = _mm256_add_pd(sum, _mm256_loadu_pd(patch[t] + k));
		_mm256_storeu_pd(mean + k, _mm256_div_pd(sum, denom));
	}
	patch_mean_scalar(patch, mean, k, k2, l, u);
}

/** Two-band gain/noise reconstruction with the scalar multiply/add order. */
static PRO_SSE2 void energy_sse2(const double patch[18][64], double out[18][64],
                                const double *g, const double *n, int kx, int k2, int l, int u) {
	for(int t = l; t < u; ++t) {
		int k = kx;
		for(; k + 2 <= k2; k += 2)
			_mm_storeu_pd(out[t] + k, _mm_add_pd(_mm_mul_pd(_mm_loadu_pd(g + k), _mm_loadu_pd(patch[t] + k)), _mm_loadu_pd(n + k)));
		for(; k < k2; ++k)
			out[t][k] = g[k] * patch[t][k] + n[k];
	}
}

/** Four-band gain/noise reconstruction, deliberately without FMA. */
static PRO_AVX void energy_avx(const double patch[18][64], double out[18][64],
                              const double *g, const double *n, int kx, int k2, int l, int u) {
	for(int t = l; t < u; ++t) {
		int k = kx;
		for(; k + 4 <= k2; k += 4)
			_mm256_storeu_pd(out[t] + k, _mm256_add_pd(_mm256_mul_pd(_mm256_loadu_pd(g + k), _mm256_loadu_pd(patch[t] + k)), _mm256_loadu_pd(n + k)));
		for(; k < k2; ++k)
			out[t][k] = g[k] * patch[t][k] + n[k];
	}
}
#endif

#if PRO_X86
static PRO_AVX void
patch_stats_avx(const struct mp3pro_encoder *, const struct tonal_state *,
                const struct complex64 [32][64], const struct complex64 *,
                const struct complex64 *, const double [4], const double [4],
                struct prediction_stats [4][64]);
#endif

/** Resolve SBR kernels once. The AVX2 tier reuses the non-fused AVX kernels.
 * The caller supplies the existing CPU/OS-validated core tier, not a second
 * hardware detection or an independently mutable policy. */
void mp3pro_encoder_set_simd(struct mp3pro_encoder *enc, int tier) {
	static const struct mp3pro_simd_dispatch profiles[] = {
		{ window_scalar, fft128, NULL, patch_mean_scalar, energy_scalar },
#if PRO_X86
		{ window_sse2, fft128, NULL, patch_mean_sse2, energy_sse2 },
		{ window_avx, fft128_avx, patch_stats_avx, patch_mean_avx, energy_avx },
		{ window_avx, fft128_avx, patch_stats_avx, patch_mean_avx, energy_avx },
#endif
	};
	if((unsigned int)tier >= sizeof(profiles) / sizeof(profiles[0]))
		tier = 0;
	enc->simd = profiles[tier];
    enc->lookahead_valid = 0;
}

/* 64-band full-rate complex analysis, 18 slots per MPEG-2 frame. */
static void analysis_slot(const struct mp3pro_encoder *enc, double history[640],
                          const double *pcm, struct complex64 out[64]) {
    struct complex64 x[128];
    int i;

    memmove(history + 64, history, 576 * sizeof(double));
    for (i = 0; i < 64; ++i)
        history[i] = pcm[(63 - i) * enc->channels] * 32768.0;
    enc->simd.window(history, enc->pre, x);
    enc->simd.fft(enc, x);
    for (i = 0; i < 64; ++i)
        out[i] = multiply(x[i], enc->post[i]);
}

/* Estimate predictability from a complex second-order covariance model.
 * The decoder's patch geometry and chirp rules are mirrored here, but the
 * source is the original full-rate analysis, not the quantized MP3 core. */


static double norm(struct complex64 x) {
    return x.r * x.r + x.i * x.i;
}

static struct complex64 add(struct complex64 a, struct complex64 b) {
    struct complex64 c = { a.r + b.r, a.i + b.i };

    return c;
}

static struct complex64 scale(struct complex64 a, double s) {
    struct complex64 c = { a.r * s, a.i * s };

    return c;
}

static struct complex64 conjugate(struct complex64 a) {
    a.i = -a.i;
    return a;
}

#if defined(_MSC_VER)
static __forceinline void
#elif defined(__GNUC__) || defined(__clang__)
static inline __attribute__((always_inline)) void
#else
static inline void
#endif
accumulate(struct prediction_stats *p, struct complex64 x0,
                       struct complex64 x1, struct complex64 x2) {
    p->p00 += norm(x0);
    p->p11 += norm(x1);
    p->p22 += norm(x2);
    p->p01 = add(p->p01, multiply(x0, conjugate(x1)));
    p->p02 = add(p->p02, multiply(x0, conjugate(x2)));
    p->p12 = add(p->p12, multiply(x1, conjugate(x2)));
}

static void solve_prediction(const struct prediction_stats *p,
                             struct complex64 *a, struct complex64 *b) {
    double det = p->p11 * p->p22 - norm(p->p12) / (1.0 + 1e-6);
    struct complex64 zero = { 0, 0 };

    *a = *b = zero;
    if (det > 0)
        *b = scale(add(multiply(p->p01, p->p12), scale(p->p02, -p->p11)), 1.0 / det);
    if (p->p11 > 0)
        *a = scale(add(p->p01, multiply(*b, conjugate(p->p12))), -1.0 / p->p11);
    if (norm(*a) >= 16 || norm(*b) >= 16)
        *a = *b = zero;
}

/* Predictability is the fraction of energy explained by the predictor.
 * Remove the approximate finite-window bias of a two-tap fit to noise. */
static double predictability(struct prediction_stats p, double gain2, double noise) {
    struct complex64 a, b;
    double explained;

    p.p00 = p.p00 * gain2 + noise;
    p.p11 = p.p11 * gain2 + noise;
    p.p22 = p.p22 * gain2 + noise;
    p.p01 = scale(p.p01, gain2);
    p.p02 = scale(p.p02, gain2);
    p.p12 = scale(p.p12, gain2);
    solve_prediction(&p, &a, &b);
    if (p.p00 <= 1e-20)
        return 0;
    explained = -(a.r * p.p01.r + a.i * p.p01.i + b.r * p.p02.r + b.i * p.p02.i) / p.p00;
    return fmax(0.0, fmin(1.0, (explained - .1111111111111111) / .8888888888888889));
}

static int nearest_border(const int *m, int n, int v, int up) {
    int i = 0;

    if (v <= m[0])
        return m[0];
    if (v >= m[n])
        return m[n];
    while (i < n && m[i] < v)
        ++i;
    return up || m[i] == v ? m[i] : m[i - 1];
}

/* The current encoder uses xover=0, so its high table is the master table. */
static int map_patches(struct mp3pro_encoder *enc) {
    const struct mp3pro_bands *h = &enc->bands;
    int k0 = h->hi[0], k2 = h->hi[h->nh];
    int source = 1, target = k0, count = 0, guard, k;
    int goal = nearest_border(h->hi, h->nh, nearest(2048000.0 / h->rate), 1);

    for (k = 0; k < 64; ++k)
        enc->source[k] = -1;
    for (guard = 0; target < k2 && guard < 16; ++guard) {
        int n = goal - target, d, src;

        if (n >= k0 - source) {
            d = (target - source) & ~1;
            n = nearest_border(h->hi, h->nh, k0 + d, 0) - target;
        }
        d = (n + target - k0 + 1) & ~1;
        src = target - d;
        if (n > 0) {
            if (count >= 7 || src < 0 || src + n > k0 || target + n > k2)
                return 0;
            for (k = 0; k < n; ++k) {
                enc->source[target + k] = src + k;
                enc->patch[target + k] = count;
            }
            target += n;
            ++count;
        }
        source = 1;
        if (goal - target < 3)
            goal = k2;
    }
    if (target != k2 || !count)
        return 0;
    k = k2;
    while (k > k0 && enc->patch[k - 1] == count - 1)
        --k;
    if (count > 1 && k2 - k < 3) {
        for (; k < k2; ++k)
            enc->source[k] = -1;
        --count;
    }
    return count <= 6;
}

static double chirp_target(const struct mp3pro_encoder *enc,
                           const struct tonal_state *state, int mode, double *extra) {
    static const int key[6] = { 0, 5000, 6000, 6500, 7000, 7500 };
    static const double row[6][6] = {
        { 0, .35, .7, .85, .95, .1 }, { 0, .35, .55, .75, .85, .2 },
        { 0, .35, .6, .75, .85, .2 }, { 0, .35, .7, .8, .9, .2 },
        { 0, .35, .7, .8, .9, .1 }, { 0, .75, .7, .85, .95, .1 }
    };
    int hz = enc->bands.hi[0] * enc->bands.rate / 128, j = 0;
    double target, bw;

    while (j < 5 && hz >= key[j + 1])
        ++j;
    target = row[j][mode ? mode + 1 : state->mode == 1 ? 1 : 0];
    bw = target < state->bw ? .75 * target + .25 * state->bw : .90625 * target + .09375 * state->bw;
    *extra = row[j][5];
    return bw < .015625 ? 0 : fmin(bw, .99609375);
}

#if PRO_X86
#if defined(__GNUC__) || defined(__clang__)
#define PRO_AVX_INLINE static inline __attribute__((target("avx"),always_inline))
#elif defined(_MSC_VER)
#define PRO_AVX_INLINE static __forceinline
#else
#define PRO_AVX_INLINE static inline
#endif

struct complex4 {
    __m256d r, i;
};

PRO_AVX_INLINE struct complex4
complex4_add(struct complex4 a, struct complex4 b)
{
    struct complex4 c = { _mm256_add_pd(a.r, b.r), _mm256_add_pd(a.i, b.i) };
    return c;
}

PRO_AVX_INLINE struct complex4
complex4_mul(struct complex4 a, struct complex4 b)
{
    struct complex4 c = {
        _mm256_sub_pd(_mm256_mul_pd(a.r, b.r), _mm256_mul_pd(a.i, b.i)),
        _mm256_add_pd(_mm256_mul_pd(a.r, b.i), _mm256_mul_pd(a.i, b.r))
    };
    return c;
}

PRO_AVX_INLINE struct complex4
complex4_scale(struct complex4 a, __m256d b)
{
    struct complex4 c = { _mm256_mul_pd(a.r, b), _mm256_mul_pd(a.i, b) };
    return c;
}

PRO_AVX_INLINE struct complex4
complex4_broadcast(struct complex64 a)
{
    struct complex4 c = { _mm256_set1_pd(a.r), _mm256_set1_pd(a.i) };
    return c;
}

PRO_AVX_INLINE __m256d
complex4_norm(struct complex4 a)
{
    return _mm256_add_pd(_mm256_mul_pd(a.r, a.r), _mm256_mul_pd(a.i, a.i));
}

PRO_AVX_INLINE struct complex4
complex4_conjugate(struct complex4 a)
{
    a.i = _mm256_xor_pd(a.i, _mm256_set1_pd(-0.0));
    return a;
}

/** Calculate the identical covariance matrices for four independent inverse
 * filter candidates. Each SIMD lane follows the original chronological
 * arithmetic, including the complex multiplication and accumulation order.
 * Candidate selection and all tie-breaks remain scalar. */
static PRO_AVX void
patch_stats_avx(const struct mp3pro_encoder *enc, const struct tonal_state *state,
                const struct complex64 z[32][64], const struct complex64 *a,
                const struct complex64 *b, const double bw[4], const double extra[4],
                struct prediction_stats patch[4][64])
{
    int const kx = enc->bands.hi[0], k2 = enc->bands.hi[enc->bands.nh];
    __m256d const zero = _mm256_setzero_pd();
    for (int k = kx; k < k2; ++k) {
        struct complex4 gen[20];
        struct complex64 aa[4], bb[4];
        int const src = enc->source[k];

        if (src < 0)
            continue;
        for (int mode = 0; mode < 4; ++mode) {
            double const chirp = fmin(.99609375, bw[mode] + (enc->patch[k] && bw[mode] ? extra[mode] : 0));
            aa[mode] = scale(a[src], chirp);
            bb[mode] = scale(b[src], chirp * chirp);
        }
        {
            struct complex4 const av = {
                _mm256_setr_pd(aa[0].r, aa[1].r, aa[2].r, aa[3].r),
                _mm256_setr_pd(aa[0].i, aa[1].i, aa[2].i, aa[3].i)
            };
            struct complex4 const bv = {
                _mm256_setr_pd(bb[0].r, bb[1].r, bb[2].r, bb[3].r),
                _mm256_setr_pd(bb[0].i, bb[1].i, bb[2].i, bb[3].i)
            };
            struct complex4 const prev_a = complex4_broadcast(state->a[k]);
            struct complex4 const prev_b = complex4_broadcast(state->b[k]);
            for (int t = 0; t < 20; ++t) {
                int const pos = t + 6;
                __m256d const w = _mm256_set1_pd(enc->fade[t]);
                __m256d const old = _mm256_set1_pd(1 - enc->fade[t]);
                struct complex4 const ca = complex4_add(complex4_scale(prev_a, old), complex4_scale(av, w));
                struct complex4 const cb = complex4_add(complex4_scale(prev_b, old), complex4_scale(bv, w));
                gen[t] = complex4_add(complex4_broadcast(z[pos][src]),
                         complex4_add(complex4_mul(ca, complex4_broadcast(z[pos - 1][src])),
                                      complex4_mul(cb, complex4_broadcast(z[pos - 2][src]))));
            }
        }
        {
            struct complex4 p01 = { zero, zero }, p02 = { zero, zero }, p12 = { zero, zero };
            __m256d p00 = zero, p11 = zero, p22 = zero;
            double values[9][4];

            for (int t = 2; t < 20; ++t) {
                struct complex4 const x0 = gen[t], x1 = gen[t - 1], x2 = gen[t - 2];
                struct complex4 const cx1 = complex4_conjugate(x1), cx2 = complex4_conjugate(x2);

                p00 = _mm256_add_pd(p00, complex4_norm(x0));
                p11 = _mm256_add_pd(p11, complex4_norm(x1));
                p22 = _mm256_add_pd(p22, complex4_norm(x2));
                p01 = complex4_add(p01, complex4_mul(x0, cx1));
                p02 = complex4_add(p02, complex4_mul(x0, cx2));
                p12 = complex4_add(p12, complex4_mul(x1, cx2));
            }
            _mm256_storeu_pd(values[0], p00);
            _mm256_storeu_pd(values[1], p11);
            _mm256_storeu_pd(values[2], p22);
            _mm256_storeu_pd(values[3], p01.r);
            _mm256_storeu_pd(values[4], p01.i);
            _mm256_storeu_pd(values[5], p02.r);
            _mm256_storeu_pd(values[6], p02.i);
            _mm256_storeu_pd(values[7], p12.r);
            _mm256_storeu_pd(values[8], p12.i);
            for (int mode = 0; mode < 4; ++mode) {
                struct prediction_stats *p = &patch[mode][k];
                p->p00 = values[0][mode];
                p->p11 = values[1][mode];
                p->p22 = values[2][mode];
                p->p01.r = values[3][mode];
                p->p01.i = values[4][mode];
                p->p02.r = values[5][mode];
                p->p02.i = values[6][mode];
                p->p12.r = values[7][mode];
                p->p12.i = values[8][mode];
            }
        }
    }
}
#undef PRO_AVX_INLINE
#endif

/* Search the four channel inverse-filter modes and a bounded set of noise
 * ratios. Compare the predictability of the original high bands with that of
 * the predicted spectral patches. The patch source is full-rate PCM analysis;
 * MP3 quantization and decoder limiter effects are not simulated here. */
static void tonal_plan(const struct mp3pro_encoder *enc,
                       struct tonal_state *state,
                       struct complex64 z[32][64], int lookahead, const int *level,
                       int *noise, int *invf) {
    const struct mp3pro_bands *h = &enc->bands;
    struct complex64 a[32] = { { 0, 0 } }, b[32] = { { 0, 0 } };
    struct prediction_stats original[64] = { 0 };
    double target[64] = { 0 }, target_root[64] = { 0 }, e[64] = { 0 }, weight[64] = { 0 };
    double band_weight[64] = { 0 }, anchor[64] = { 0 }, old_fraction[64] = { 0 };
    int quiet[64] = { 0 }, noise_range[64] = { 0 };
    double sparse = 0;
    double total = 0, best = HUGE_VAL, best_bw = 0, best_extra = 0;
    int best_mode = 2, best_noise[64] = { 0 };
    int k, t, j, mode, q, kx = h->hi[0], k2 = h->hi[h->nh];

    /* Fit over 24 slots. The streaming input supplies six future slots,
     * corresponding to the decoder's predictor window. */
    for (k = 0; k < kx; ++k) {
        struct prediction_stats p = { 0 };

        for (t = lookahead ? 8 : 2; t < (lookahead ? 32 : 26); ++t)
            accumulate(&p, z[t][k], z[t - 1][k], z[t - 2][k]);
        solve_prediction(&p, &a[k], &b[k]);
    }
    for (k = kx; k < k2; ++k) {
        for (t = 8; t < 26; ++t)
            accumulate(&original[k], z[t][k], z[t - 1][k], z[t - 2][k]);
        target[k] = predictability(original[k], 1, 0);
        target_root[k] = sqrt(target[k]);
        weight[k] = sqrt(original[k].p00 / 18.0);
        total += weight[k];
    }
    for (j = 0; j < h->nl; ++j)
        for (k = h->lo[j]; k < h->lo[j + 1]; ++k)
            e[k] = enc->envelope_energy[level[j]];

    /* Anchor the noise decision more strongly on spectrally concentrated or
     * transient frames. A noise signal cannot replace a missing harmonic. */
    for (j = 0; j < h->nq; ++j) {
        double sum = 0, tonal = 0, concentration = 0, temporal[18] = { 0 };
        double avg, logsum = 0, flatness, old = enc->noise_ratio[noise[j]];

        for (k = h->noise[j]; k < h->noise[j + 1]; ++k) {
            double power = original[k].p00;

            sum += power;
            tonal += power * target[k];
            band_weight[j] += weight[k];
            concentration += power * power;
            for (t = 0; t < 18; ++t)
                temporal[t] += norm(z[t + 8][k]);
        }
        avg = sum / 18;
        for (t = 0; t < 18; ++t)
            logsum += log((temporal[t] + 1) / (avg + 1));
        flatness = fmin(1.0, exp(logsum / 18));
        tonal /= sum + 1e-20;
        concentration = sum > 0 ? concentration / (sum * sum) : 0;
        anchor[j] = .08 + 4 * tonal * concentration + 4 * (1 - flatness) * (1 - flatness);
        old_fraction[j] = old / (1 + old);
        quiet[j] = sum <= 1e-20;
        /* Restrict noise changes to one quantization step on sufficiently
         * distributed, stationary spectra. Prefer the established medium
         * filter for sparse tonal spectra whose missing harmonics cannot
         * yet be represented by this encoder. */
        {
            double spread = concentration > 0 ? 1.0 / (concentration * (h->noise[j + 1] - h->noise[j])) : 0;
            double certainty = fmax(0.0, fmin(1.0, (spread - .25) / .45)) *
                               fmax(0.0, fmin(1.0, (flatness - .45) / .4)) *
                               fmax(0.0, fmin(1.0, (.8 - tonal) / .5));

            noise_range[j] = (int)floor(certainty + .5);
            sparse += band_weight[j] * fmax(0.0, tonal * concentration - .12);
        }
    }
#if PRO_X86
    struct prediction_stats patch4[4][64];
    double all_bw[4], all_extra[4];
    int const parallel = enc->simd.patch_stats != NULL;
    if (parallel) {
        memset(patch4, 0, sizeof(patch4));
        for (mode = 0; mode < 4; ++mode)
            all_bw[mode] = chirp_target(enc, state, mode, &all_extra[mode]);
        enc->simd.patch_stats(enc, state, z, a, b, all_bw, all_extra, patch4);
    }
#endif
    for (mode = 0; mode < 4; ++mode) {
        struct prediction_stats scalar_patch[64];
        struct prediction_stats *patch = scalar_patch;
        double extra, bw;
#if PRO_X86
        if (parallel) {
            patch = patch4[mode];
            bw = all_bw[mode];
            extra = all_extra[mode];
        } else
#endif
        {
            memset(scalar_patch, 0, sizeof(scalar_patch));
            bw = chirp_target(enc, state, mode, &extra);
            for (k = kx; k < k2; ++k) {
                struct complex64 gen[20];
                int src = enc->source[k];
                double chirp;
                struct complex64 aa, bb;

                if (src < 0)
                    continue;
                chirp = fmin(.99609375, bw + (enc->patch[k] && bw ? extra : 0));
                aa = scale(a[src], chirp);
                bb = scale(b[src], chirp * chirp);
                for (t = 0; t < 20; ++t) {
                    int p = t + 6;
                    double w = enc->fade[t];
                    struct complex64 ca = add(scale(state->a[k], 1 - w), scale(aa, w));
                    struct complex64 cb = add(scale(state->b[k], 1 - w), scale(bb, w));

                    gen[t] = add(z[p][src], add(multiply(ca, z[p - 1][src]), multiply(cb, z[p - 2][src])));
                }
                for (t = 2; t < 20; ++t)
                    accumulate(&patch[k], gen[t], gen[t - 1], gen[t - 2]);
            }
        }
        double cost = 0;
        int chosen[64] = { 0 };
        for (j = 0; j < h->nq; ++j) {
            double mincost = HUGE_VAL;
            int minq = 6;

            if (quiet[j]) {
                chosen[j] = 30;
                continue;
            }
            for (q = noise[j] - noise_range[j] > 0 ? noise[j] - noise_range[j] : 0;
                 q <= noise[j] + noise_range[j] && q <= 30; ++q) {
                double ratio = enc->noise_ratio[q], fraction = ratio / (1 + ratio);
                double err = 0;

                for (k = h->noise[j]; k < h->noise[j + 1]; ++k) {
                    double c = patch[k].p00 / 18.0;
                    double gain2 = e[k] / ((1 + c) * (1 + ratio));
                    double nt = 18 * e[k] * fraction;
                    double pred = predictability(patch[k], gain2, nt);
                    double d = sqrt(pred) - target_root[k];
                    double estimated = gain2 * c + e[k] * fraction;
                    double ref = original[k].p00 / 18;
                    double under = (estimated - ref) / (estimated + ref + 64.0);

                    err += weight[k] * (d * d + .06 * under * under + .12 * fraction * target[k]);
                }
                /* Soft hysteresis avoids rapid noise-floor changes. Do not
                 * carry the silence floor as a prior into a signal onset. */
                if (state->noise_valid[j])
                    err += band_weight[j] * .00015 * (q - state->noise[j]) * (q - state->noise[j]);
                err += band_weight[j] * anchor[j] * (fraction - old_fraction[j]) * (fraction - old_fraction[j]);
                if (err < mincost) {
                    mincost = err;
                    minq = q;
                }
            }
            chosen[j] = minq;
            cost += mincost;
        }
        cost += (total * .015 + sparse) * (mode - 2) * (mode - 2);
        if (state->valid)
            cost += total * .006 * (mode - state->mode) * (mode - state->mode);
        if (cost < best) {
            best = cost;
            best_mode = mode;
            best_bw = bw;
            best_extra = extra;
            memcpy(best_noise, chosen, sizeof(best_noise));
        }
    }
    /* A digital-silence frame must not inject the minimum envelope's full
     * noise energy. Keep the existing filter state, but use the quiet floor. */
    if (total <= 1e-10) {
        best_mode = 2;
        best_bw = chirp_target(enc, state, best_mode, &best_extra);
        for (j = 0; j < h->nq; ++j)
            best_noise[j] = 30;
    }
    for (k = kx; k < k2; ++k) {
        int src = enc->source[k];
        double chirp = fmin(.99609375, best_bw + (enc->patch[k] && best_bw ? best_extra : 0));

        if (src >= 0) {
            state->a[k] = scale(a[src], chirp);
            state->b[k] = scale(b[src], chirp * chirp);
        }
    }
    state->mode = best_mode;
    state->bw = best_bw;
    state->valid = 1;
    memcpy(state->noise, best_noise, sizeof(best_noise));
    for (j = 0; j < h->nq; ++j)
        state->noise_valid[j] = !quiet[j];
    memcpy(state->history, z + 18, sizeof(state->history));
    memcpy(noise, best_noise, h->nq * sizeof(int));
    *invf = best_mode;
}

static int clamp_int(int v, int lo, int hi) {
    return v < lo ? lo : v > hi ? hi : v;
}

/* Estimate low-resolution envelope energies and the coherence-based noise
 * prior from full-rate subband statistics. The patch model refines the prior. */
static void analyze_channel(const struct mp3pro_encoder *enc, double history[640],
                            const double *pcm, int level[64], int noise[64],
                            double power[18][64], struct complex64 slots[26][64], int ch, int reuse) {
    double energy[64] = { 0 }, corr_r[64] = { 0 }, corr_i[64] = { 0 };
    double energy_a[64] = { 0 }, energy_b[64] = { 0 };
    struct complex64 prev[64] = { { 0, 0 } };
    struct complex64 z[64];
    const struct mp3pro_bands *b = &enc->bands;
    int t, k, j;

    if (reuse)
        memcpy(history, enc->lookahead_history[ch], sizeof(enc->lookahead_history[ch]));
    for (t = 0; t < 18; ++t) {
        if (reuse && t < 6)
            memcpy(z, enc->lookahead_slots[ch][t], sizeof(z));
        else
            analysis_slot(enc, history, pcm + t * 64 * enc->channels, z);
        memcpy(slots[t + 8], z, sizeof(z));
        for (k = 0; k < 64; ++k) {
            double e = z[k].r * z[k].r + z[k].i * z[k].i;

            if (power)
                power[t][k] = e;
            energy[k] += e;
            if (t) {
                corr_r[k] += z[k].r * prev[k].r + z[k].i * prev[k].i;
                corr_i[k] += z[k].i * prev[k].r - z[k].r * prev[k].i;
                energy_a[k] += e;
                energy_b[k] += prev[k].r * prev[k].r + prev[k].i * prev[k].i;
            }
            prev[k] = z[k];
        }
    }
    for (j = 0; j < b->nl; ++j) {
        double e = 0;

        for (k = b->lo[j]; k < b->lo[j + 1]; ++k)
            e += energy[k];
        e /= 18.0 * (b->lo[j + 1] - b->lo[j]);
        level[j] = clamp_int((int)floor(log2(fmax(1.0, e / 64.0)) + .5), 0, 35);
    }
    for (j = 0; j < b->nq; ++j) {
        double coherence = 0, total = 0;
        double ratio;

        for (k = b->noise[j]; k < b->noise[j + 1]; ++k) {
            double norm = energy_a[k] * energy_b[k];
            double c = norm > 0 ? (corr_r[k] * corr_r[k] + corr_i[k] * corr_i[k]) / norm : 0;

            coherence += fmin(1.0, c) * energy[k];
            total += energy[k];
        }
        coherence = total > 0 ? coherence / total : 0;
        ratio = (1.0 - coherence + .0001) / (coherence + .0001);
        noise[j] = clamp_int((int)floor(6.0 - log2(ratio) + .5), 0, 30);
    }
}

/* Return the selected temporal boundary in QMF slots. */
static int border(const struct envelope_plan *plan, int e) {
    if (plan->split)
        return e == 0 ? 0 : e == 1 ? plan->split : 18;
    return grid_border[plan->grid][e];
}

/* Build a FIXFIX or nonoverlapping VARFIX envelope plan. Each grid unit
 * spans two QMF slots. The first envelope is always frequency coded. */
static void make_plan(const struct mp3pro_bands *b, struct envelope_plan *plan,
                      const double power[18][64], const int *noise, const struct complex64 slots[32][64],
                      int grid, int high, int split, int limiter,
                      const struct envelope_plan *noise_ref) {
    const int *bands = high ? b->hi : b->lo;
    int n = high ? b->nh : b->nl;
    int e, j, t, k;

    memset(plan, 0, sizeof(*plan));
    plan->grid = grid;
    plan->high = high;
    plan->split = split;
    plan->limiter = limiter;
    for (e = 0; e < (1 << grid); ++e) {
        int first = border(plan, e), last = border(plan, e + 1);

        for (j = 0; j < n; ++j) {
            double energy = 0;

            for (t = first; t < last; ++t)
                for (k = bands[j]; k < bands[j + 1]; ++k)
                    energy += power[t][k];
            energy /= (last - first) * (bands[j + 1] - bands[j]);
            /* Compensate measured broadband reconstruction loss by at most
             * 1.5 dB before quantization. Exclude weak and isolated tones. */
            if (energy > 4096) {
                double sum = 0, peak = 0;
                int k0 = bands[j] > b->hi[0] + 1 ? bands[j] - 2 : b->hi[0];
                int k1 = bands[j + 1] + 2 < b->hi[b->nh] ? bands[j + 1] + 2 : b->hi[b->nh];

                for (k = k0; k < k1; ++k) {
                    double v = 0;
                    for (t = first; t < last; ++t) v += power[t][k];
                    sum += v;
                    peak = fmax(peak, v);
                }
                if (peak < .55 * sum)
                    energy *= 1.4142135623730951;
            }
            plan->level[e][j] = clamp_int((int)floor(log2(fmax(1.0, energy / 64.0)) + .5), 0, 35);
        }
    }
    /* Noise decisions depend on the temporal midpoint, not on the
     * envelope frequency resolution. Reuse an earlier identical split. */
    if (noise_ref) {
        memcpy(plan->noise, noise_ref->noise, sizeof(plan->noise));
        return;
    }
    /* Start from the v3 noise decision; refine each split by at most one step. */
    memcpy(plan->noise[0], noise, b->nq * sizeof(int));
    memcpy(plan->noise[1], noise, b->nq * sizeof(int));
    if (grid) {
        int half, band;
        int mid = border(plan, (1 << grid) / 2);

        for (half = 0; half < 2; ++half) {
            int l = half ? mid : 0, u = half ? 18 : mid;
            for (band = 0; band < b->nq; ++band) {
                double sum = 0, coh = 0, peak = 0;
                for (k = b->noise[band]; k < b->noise[band + 1]; ++k) {
                    double e = 0, a = 0, c = 0;
                    struct complex64 cr = {0,0};
                    for (t = l; t < u; ++t) {
                        struct complex64 x = slots[t + 8][k];
                        e += norm(x);
                        if (t > l) {
                            struct complex64 prev = slots[t + 7][k];
                            a += norm(x);
                            c += norm(prev);
                            cr = add(cr, multiply(x, conjugate(prev)));
                        }
                    }
                    sum += e;
                    peak = fmax(peak, e);
                    coh += e * fmin(1.0, norm(cr) / fmax(1e-20, a * c));
                }
                if (sum < 1e-20)
                    plan->noise[half][band] = 30;
                else if (peak < .55 * sum) {
                    double v = coh / sum;
                    int q = clamp_int((int)floor(6 - log2((1 - v + .0001) / (v + .0001)) + .5), 0, 30);
                    plan->noise[half][band] = clamp_int(q, fmax(0, noise[band] - 1), fmin(30, noise[band] + 1));
                }
            }
        }
    }
}

/* Predict patch energy using the selected chirp and previous predictor.
 * The low-band source remains the original QMF analysis, not decoded MP3. */
static void patch_energy(const struct mp3pro_encoder *enc,
                         const struct tonal_state *old, const struct tonal_state *next,
                         struct complex64 z[32][64], double out[18][64]) {
    int t, k;

    memset(out, 0, 18 * 64 * sizeof(double));
    for (t = 0; t < 18; ++t) {
        double w = enc->fade[t + 2];

        for (k = enc->bands.hi[0]; k < enc->bands.hi[enc->bands.nh]; ++k) {
            int src = enc->source[k];
            struct complex64 a, b, x;

            if (src < 0)
                continue;
            a = add(scale(old->a[k], 1 - w), scale(next->a[k], w));
            b = add(scale(old->b[k], 1 - w), scale(next->b[k], w));
            x = add(z[t + 8][src], add(multiply(a, z[t + 7][src]), multiply(b, z[t + 6][src])));
            out[t][k] = norm(x);
        }
    }
}

/* Estimate gain-limited envelope energy and noise separately. Match the
 * decoder's grouping and limiter arithmetic, but not its random phase. */
/* For candidates sharing time borders, the source mean is independent of
 * envelope resolution, levels, noise and limiter. Preserve the original
 * sum order, including division after the final addition. */
static void prepare_patch_means(const struct mp3pro_encoder *enc, const struct envelope_plan *plan,
                                const double patch[18][64], double mean[4][64]) {
	for(int e = 0; e < (1 << plan->grid); ++e)
		enc->simd.patch_mean(patch, mean[e], enc->bands.hi[0],
		                     enc->bands.hi[enc->bands.nh], border(plan, e), border(plan, e + 1));
}

static void modeled_energy_with_means(const struct mp3pro_encoder *enc, const struct envelope_plan *plan,
                                      const double patch[18][64], double out[18][64],
                                      const double mean[4][64]) {
    const struct mp3pro_bands *h = &enc->bands;
    int kx = h->hi[0], k2 = h->hi[h->nh], e, j, k, t;
    int n = enc->limiter_groups;
    int nb = plan->high ? h->nh : h->nl;
    const int *tab = plan->high ? h->hi : h->lo;
    static const double caps[4] = { .7079457843841379, 1, 1.4125375446227544, 1e10 };

    memset(out, 0, 18 * 64 * sizeof(double));
    for (e = 0; e < (1 << plan->grid); ++e) {
        double E[64] = {0}, C[64] = {0}, Q[64] = {0}, G[64] = {0}, N[64];
        int l = border(plan, e), u = border(plan, e + 1), pos = 0;
        int ne = e >= ((1 << plan->grid) / 2) && plan->grid ? 1 : 0;

        for (j = 0; j < nb; ++j)
            for (k = tab[j]; k < tab[j + 1]; ++k)
                E[k] = enc->envelope_energy[plan->level[e][j]];
        for (j = 0; j < h->nq; ++j)
            for (k = h->noise[j]; k < h->noise[j + 1]; ++k)
                Q[k] = enc->noise_ratio[plan->noise[ne][j]];
        for (k = kx; k < k2; ++k) {
            if(mean)
                C[k] = mean[e][k];
            else {
                for(t = l; t < u; ++t)
                    C[k] += patch[t][k];
                C[k] /= u - l;
            }
            G[k] = E[k] / ((1 + C[k]) * (1 + Q[k]));
            N[k] = E[k] * Q[k] / (1 + Q[k]);
        }
        for (j = 0; j < n; ++j) {
            int end = pos + (h->nl - pos) / (n - j);
            double se = 0, sc = 0, lim;

            for (k = h->lo[pos]; k < h->lo[end]; ++k) {
                se += E[k];
                sc += C[k];
            }
            lim = fmin(1e10, caps[plan->limiter] * caps[plan->limiter] * (se + 1e-12) / (sc + 1e-12));
            for (k = h->lo[pos]; k < h->lo[end]; ++k)
                G[k] = fmin(G[k], lim);
            pos = end;
        }
        enc->simd.energy(patch, out, G, N, kx, k2, l, u);
    }
}

/* Standalone path for the fallback after budget reduction. */
static void modeled_energy(const struct mp3pro_encoder *enc, const struct envelope_plan *plan,
                           const double patch[18][64], double out[18][64]) {
    modeled_energy_with_means(enc, plan, patch, out, NULL);
}

/* Refine envelope quantization against predicted gain-limited reconstruction.
 * A one-step bound avoids chasing weak or inaccurately predicted core patches.
 * The original plan remains eligible under the same packet budget. */
static void refine_plan(const struct mp3pro_encoder *enc, struct envelope_plan *plan,
                        const double power[18][64], const double patch[18][64],
                        const double pred[18][64]) {
    const struct mp3pro_bands *h = &enc->bands;
    const int *tab = plan->high ? h->hi : h->lo;
    int nb = plan->high ? h->nh : h->nl;
    int e, j, t, k;
    for (e = 0; e < (1 << plan->grid); ++e) {
        int l = border(plan, e), u = border(plan, e + 1);

        for (j = 0; j < nb; ++j) {
            double a = 0, b = 0, cross = 0, src = 0, peak = 0;
            int v = plan->level[e][j];

            if(v == 0)
                continue;
            for (k = tab[j]; k < tab[j + 1]; ++k) {
                double sum = 0;

                for (t = l; t < u; ++t) {
                    double x = power[t][k], y = .8 * pred[t][k];

                    a += x;
                    b += y;
                    src += patch[t][k];
                    sum += x;
                }
                peak = fmax(peak, sum);
            }
            /* The ordered square-root sum cannot change the result when
             * any other gate fails. Preserve its order for eligible bands. */
            if (a < 4096.0 * (u - l) * (tab[j + 1] - tab[j]) || b < 1 ||
                !(src > .08 * a && b > .20 * a && (peak < .85 * a || src > .30 * a)))
                continue;
            for(k = tab[j]; k < tab[j + 1]; ++k)
                for(t = l; t < u; ++t)
                    cross += sqrt(power[t][k] * (.8 * pred[t][k]));
            if(cross > 1.16 * b)
                plan->level[e][j] = clamp_int(v + 1, 0, 35);

        }
    }
}

/* Original signal statistics are invariant across all envelope candidates.
 * Accumulate each value in the original order; no prefix-sum subtraction. */
static void prepare_model_input(const struct mp3pro_encoder *enc,
                                 const double power[18][64], struct model_input *m
                                 ) {
    const struct mp3pro_bands *h = &enc->bands;
    int t, j, k;
    double prev = 0;

    memset(m, 0, sizeof(*m));
    for (t = 0; t < 18; ++t) {
        double a = 0;

        for (k = h->hi[0]; k < h->hi[h->nh]; ++k) {
            a += power[t][k];
            m->image[enc->image_region[k]] += power[t][k];
        }
        m->attack[t] = t && (a > 4 * prev + 4096 || prev > 4 * a + 4096);
        if (m->attack[t])
            m->slot_root[t] = sqrt(a);
        prev = a;
    }
    for (t = 0; t < 18; t += 2) {
        double a = 0;

        for (j = 0; j < h->nh; ++j) {
            double x = 0;

            for (k = h->hi[j]; k < h->hi[j + 1]; ++k)
                x += power[t][k] + power[t + 1][k];
            m->pair_root[t / 2][j] = sqrt(x);
            a += x;
        }
        m->pair_total_root[t / 2] = sqrt(a);
        m->total += a;
    }
    for (k = h->hi[0]; k < h->hi[h->nh]; ++k) {
        for (t = 0; t < 18; ++t)
            m->band[k] += power[t][k];
        m->high_total += m->band[k];
    }
}

/* Compare energy in two-slot intervals, both per band and pooled over
 * frequency. The pooled term penalizes temporal smearing of attacks. */
static double model_error(const struct mp3pro_encoder *enc, struct envelope_plan *p,
                          const struct model_input *m, const double patch[18][64],
                          const double base[18][64]) {
    const struct mp3pro_bands *h = &enc->bands;
    double local[18][64], error = 0;
    const double (*pred)[64] = base;
    double image_pred[3] = {0, 0, 0};
    int t, j, k;

    memcpy(p->image_energy, m->image, sizeof(p->image_energy));
    if (!base) {
        modeled_energy(enc, p, patch, local);
        pred = local;
    } else if (p->wave.mode || p->wave2.mode) {
        memcpy(local, base, sizeof(local));
        pred = local;
    }
    for (int group = 0; group < 2; ++group) {
        const struct wave_plan *wave = group ? &p->wave2 : &p->wave;

        if (!wave->mode)
            continue;
        double lev = enc->wave_level[wave->bits - 3][wave->scale];

        k = wave->band;
        error += .10 * wave->projection_error;
        for (t = 0; t < 18; ++t) {
            double w = wave->amplitude[t];
            double v = w * lev * wave->sample[t];
            local[t][k] = (1 - w) * (1 - w) * local[t][k] + v * v;
        }
    }
    
     /* Accumulate contiguous image regions in the original sample order.
     * The pooled slot energy is needed only for attack/decay slots. */
    {
        int const kx = h->hi[0], k2 = h->hi[h->nh];
        int const bands = k2 - kx;
        int const end[3] = {kx + (bands + 2) / 3, kx + (2 * bands + 2) / 3, k2};

        for(t = 0; t < 18; ++t) {
            k = kx;
            if(m->attack[t]) {
                double b = 0;

                for(j = 0; j < 3; ++j) {
                    double v = image_pred[j];

                    for(; k < end[j]; ++k) {
                        double q = .8 * pred[t][k];

                        b += q;
                        v += q;
                    }
                    image_pred[j] = v;
                }
                {
                    double d = m->slot_root[t] - sqrt(b);

                    error += .25 * d * d;
                }
            } else {
                for(j = 0; j < 3; ++j) {
                    double v = image_pred[j];

                    for(; k < end[j]; ++k)
                        v += .8 * pred[t][k];
                    image_pred[j] = v;
                }
            }
        }
    }
    for (j = 0; j < 3; ++j)
        p->image_ratio[j] = fmin(4.0, sqrt((image_pred[j] + 1) / (p->image_energy[j] + 1)));

    for (t = 0; t < 18; t += 2) {
        double a = m->pair_total_root[t / 2], b = 0;

        for (j = 0; j < h->nh; ++j) {
            double x = m->pair_root[t / 2][j], y = 0, d;

            for (k = h->hi[j]; k < h->hi[j + 1]; ++k) {
                /* Empirical power recovery factor from decoded calibration
                 * signals. It is not a full quantized-core simulation. */
                y += .8 * (pred[t][k] + pred[t + 1][k]);
            }
            d = x - sqrt(y);
            error += d * d;
            b += y;
        }
        error += 1 * (a - sqrt(b)) * (a - sqrt(b));
    }
    return error + m->total * .003 * ((1 << p->grid) - 1) + m->total * .001 * p->high;
}

/* Joint plan ranking: preserve relative left/right high-band amplitude.
 * A low-energy or one-sided band must not dominate the ordinary error. */
static double stereo_image_error(const struct envelope_plan *a, const struct envelope_plan *b) {
    double error = 0;

    for (int j = 0; j < 3; ++j) {
        double d = a->image_ratio[j] - b->image_ratio[j];

        error += .10 * fmin(a->image_energy[j], b->image_energy[j]) * d * d;
    }
    return error;
}

/* Wave coding replaces a patch with real QMF samples on a fixed phase axis.
 * It is deliberately restricted to persistent, isolated, energetic bands
 * whose ordinary reconstruction lacks energy. The orthogonal component
 * cannot be transmitted by this syntax; do not treat it as arbitrary complex PCM. */
/** Return per-frame projection data for the requested band. */
static struct wave_band_cache *wave_band(const struct mp3pro_encoder *enc, struct wave_cache *cache,
                                        const double power[18][64], struct complex64 slots[32][64], int k, double energy) {
    struct wave_band_cache *v;
    struct complex64 axis = enc->wave_axis[k], corr = {0, 0};
    double projected = 0, a = 0, b = 0;

    if(cache->map[k] >= 0)
        return &cache->band[cache->map[k]];
    if(cache->count < 17) {
        cache->map[k] = cache->count;
        v = &cache->band[cache->count++];
    } else
        v = &cache->overflow;
    v->prepared = 0; v->count = 0;
    for(int t = 0; t < 18; ++t) {
        struct complex64 x = slots[t + 9][k];
        v->proj[t] = x.r * axis.r + x.i * axis.i;
        projected += v->proj[t] * v->proj[t];
        if(t) {
            struct complex64 y = slots[t + 8][k];
            corr = add(corr, multiply(x, conjugate(y)));
            a += norm(x);
            b += norm(y);
        }
    }
    v->valid = !(norm(corr) < .70 * a * b || projected < .36 * energy);
    if(v->valid)
        for(int t = 0; t < 18; ++t)
            v->root[t] = sqrt(power[t][k]);
    return v;
}

/** Retain eligible signed wave samples in the original mode/bits/scale
 * traversal order. The quantization error and early exit remain exact. */
static void wave_quantize(const struct mp3pro_encoder *enc, struct wave_band_cache *v) {
    if(v->prepared)
        return;
    v->prepared = 1;
    for(int mode = 1; mode <= 3; ++mode) {
        int l = mode & 2 ? 0 : 9, u = mode & 1 ? 18 : 9;
        double ref = 0;
        for(int t = l; t < u; ++t)
            ref += v->proj[t] * v->proj[t];
        if(!(ref > 0))
            continue;
        for(int bits = 3; bits <= 4; ++bits) {
            int max = (1 << bits) - 1;
            for(int sc = 0; sc <= 31; ++sc) {
                double lev = enc->wave_level[bits - 3][sc], err = 0;
                signed char samples[18] = {0};
                int t;
                for(t = l; t < u; ++t) {
                    int q = clamp_int(nearest(fabs(v->proj[t]) / lev), 0, max);
                    double z;
                    if(v->proj[t] < 0) q = -q;
                    samples[t] = (signed char)q;
                    z = q * lev;
                    err += (z - v->proj[t]) * (z - v->proj[t]);
                    if(err >= .20 * ref)
                        break;
                }
                if(t == u && err < .20 * ref) {
                    struct wave_quant *q = &v->quant[v->count++];
                    q->mode = (unsigned char)mode; q->bits = (unsigned char)bits; q->scale = (unsigned char)sc;
                    q->error = err;
                    memcpy(q->sample, samples, sizeof(samples));
                }
            }
        }
    }
}

/** Rank cached signed samples against the envelope reconstruction. */
static void make_wave(const struct mp3pro_encoder *enc,
                      const double power[18][64], const double pred[18][64],
                      const struct model_input *m, struct complex64 slots[32][64], int previous,
                      int extended, struct wave_plan *result, int excluded, struct wave_cache *cache) {
    const struct mp3pro_bands *h = &enc->bands;
    double total = m->high_total, best = 0;
    const double *energy = m->band;

    if(!enc->wave_enabled || total < 65536)
        return;
    for(int k = h->hi[0]; k < h->hi[h->nh]; ++k) {
        struct wave_band_cache *v;
        double predicted = 0, old_error[18], amplitude[2][18];
        int mode = 0, l = 0, u = 0, last_flag = 0, best_flag = -1;
        if(k == excluded || energy[k] < (extended ? (excluded >= 0 ? .10 : .18) : .45) * total)
            continue;
        v = wave_band(enc, cache, power, slots, k, energy[k]);
        if(!v->valid)
            continue;
        for(int t = 0; t < 18; ++t)
            predicted += .8 * pred[t][k];
        if(predicted > .75 * energy[k])
            continue;
        wave_quantize(enc, v);
        if(!v->count)
            continue;
        for(int t = 0; t < 18; ++t) {
            double old_delta = v->root[t] - sqrt(.8 * pred[t][k]);
            old_error[t] = old_delta * old_delta;
        }
        for(int candidate = 0; candidate < v->count; ++candidate) {
            const struct wave_quant *q = &v->quant[candidate];
            double lev = enc->wave_level[q->bits - 3][q->scale];
            if(mode != q->mode) {
                mode = q->mode;
                l = mode & 2 ? 0 : 9; u = mode & 1 ? 18 : 9;
                best_flag = -1;
                last_flag = extended && (previous || mode == 3);
                for(int flag = 0; flag <= last_flag; ++flag) {
                    double w = previous ? 1 : 0;
                    for(int t = l; t < u; ++t) {
                        w = fmax(0.0, fmin(1.0, w + (flag && t >= u - 9 ? -.1 : .1)));
                        amplitude[flag][t] = w;
                    }
                }
            }
            for(int flag = 0; flag <= last_flag; ++flag) {
                double improvement = 0, projection_error = 0;
                for(int t = l; t < u; ++t) {
                    double z = q->sample[t] * lev, w = amplitude[flag][t];
                    double est, new_delta;
                    projection_error += w * w * (z - v->proj[t]) * (z - v->proj[t]);
                    est = .8 * ((1 - w) * (1 - w) * pred[t][k] + w * w * z * z);
                    new_delta = v->root[t] - sqrt(est);
                    improvement += old_error[t] - new_delta * new_delta;
                }
                improvement -= .05 * q->error + .10 * projection_error + (excluded >= 0 ? .006 : .015) * total * (u - l) / 9;
                if(improvement > best || (improvement == best && best_flag == 1 && flag == 0)) {
                    memset(result, 0, sizeof(*result));
                    best = improvement; best_flag = flag;
                    result->band = k; result->mode = mode; result->flag = flag;
                    result->bits = q->bits; result->scale = q->scale;
                    result->projection_error = projection_error;
                    for(int t = l; t < u; ++t) {
                        result->sample[t] = q->sample[t];
                        result->amplitude[t] = amplitude[flag][t];
                    }
                }
            }
        }
    }
}

/** Append at most 16 bits, preserving MSB-first order and zero padding. */
static void put(struct writer *w, unsigned value, unsigned n) {
	unsigned offset, bits, used;
	uint8_t *dst;

	if(w->failed || n > 16 || w->pos + n > sizeof(w->bytes) * 8) {
		w->failed = 1;
		return;
	}
	if(w->count_only) {
		w->pos += n;
		return;
	}
	if(!n)
		return;
	offset = (unsigned)(w->pos & 7);
	dst = w->bytes + w->pos / 8;
	w->pos += n;
	if(!value)
		return;
	used = offset + n;
	bits = (value & ((1u << n) - 1u)) << (24 - used);
	dst[0] |= (uint8_t)(bits >> 16);
	if(used > 8)
		dst[1] |= (uint8_t)(bits >> 8);
	if(used > 16)
		dst[2] |= (uint8_t)bits;
}

/* Build bounded codeword lookup tables from the existing decode trees. */
static void build_codes(struct mp3pro_encoder *enc, int table,
                        const signed char (*tree)[2], int count,
                        int node, unsigned code, unsigned length) {
    int i;

    if (node < 0) {
        i = node + 64 + 31;
        if (i >= 0 && i < 63) {
            enc->code[table][i] = code;
            enc->length[table][i] = length;
        }
        return;
    }
    if (node >= count || length >= 24)
        return;
    for (i = 0; i < 2; ++i)
        build_codes(enc, table, tree, count, tree[node][i], (code << 1) | (unsigned)i, length + 1);
}

static unsigned value_cost(const struct mp3pro_encoder *enc, const int *v,
                           const int *previous, int n, int table, unsigned first_bits) {
    unsigned cost = previous ? 0 : first_bits;
    int i;

    for (i = previous ? 0 : 1; i < n; ++i) {
        int d = v[i] - (previous ? previous[i] : v[i - 1]) + 31;

        if (d < 0 || d >= 63 || !enc->length[table][d])
            return 100000;
        cost += enc->length[table][d];
    }
    return cost;
}

static void put_values(const struct mp3pro_encoder *enc, struct writer *w,
                       const int *v, const int *previous, int n, int table, unsigned first_bits) {
    int i;

    if(w->count_only) {
        unsigned cost = value_cost(enc, v, previous, n, table, first_bits);
        if(cost == 100000 || w->pos + cost > sizeof(w->bytes) * 8)
            w->failed = 1;
        else
            w->pos += cost;
        return;
    }
    if (!previous)
        put(w, (unsigned)v[0], first_bits);
    for (i = previous ? 0 : 1; i < n; ++i) {
        int d = v[i] - (previous ? previous[i] : v[i - 1]) + 31;
        unsigned code, length;

        if (d < 0 || d >= 63 || !enc->length[table][d]) {
            w->failed = 1;
            return;
        }
        code = enc->code[table][d];
        length = enc->length[table][d];
        if (length > 16) {
            put(w, code >> 16, length - 16);
            length = 16;
        }
        put(w, code, length);
    }
}

static void set_bits(uint8_t *p, size_t pos, unsigned value, unsigned n) {
    while (n--) {
        unsigned mask = 1u << (7 - pos % 8);

        if ((value >> n) & 1u)
            p[pos / 8] |= (uint8_t)mask;
        else
            p[pos / 8] &= (uint8_t)~mask;
        ++pos;
    }
}

static unsigned crc7(const uint8_t *p, size_t bytes, int channels) {
    unsigned crc = 255;
    size_t i, end = 20 + (channels == 1 ? 92 : 140);

    if (end > bytes * 8)
        end = bytes * 8;
    for (i = 20; i < end; ++i) {
        unsigned bit = (p[i / 8] >> (7 - i % 8)) & 1u;
        unsigned feedback = ((crc >> 7) ^ bit) & 1u;

        crc = ((crc << 1) & 255u) ^ (feedback ? 0x45u : 0);
    }
    return crc & 127u;
}

/* Self-contained headers and first envelopes, independent channel grids,
 * intra-frame time/frequency differentials and optional wave data. */
static int packet_write_mode(const struct mp3pro_encoder *enc, const struct envelope_plan *const plan[2],
                             uint8_t *packet, size_t capacity, int coupled, int lc_mode) {
    struct writer w = { { 0 }, 0, 0, packet == NULL };
    const struct mp3pro_bands *b = &enc->bands;
    size_t n;
    int ch, e, dt[2][4] = { {0} }, dtn[2][2] = { {0} };

    put(&w, 3, 2);
    put(&w, 1, 1); /* header update */
    put(&w, enc->channels == 1, 1);
    put(&w, 0, 8); /* byte count, filled below */
    put(&w, 1, 1);
    put(&w, 0, 7); /* CRC */
    put(&w, 0, 2); /* version */
    put(&w, 1, 1); /* 3 dB amplitude resolution */
    put(&w, (unsigned)b->start, 4);
    put(&w, (unsigned)b->stop, 4);
    put(&w, (unsigned)b->xover, 3);
    put(&w, 0, 2);
    put(&w, plan[0]->wave.mode || (enc->channels == 2 && plan[1]->wave.mode), 1); /* header wave flag */
    put(&w, 1, 1); /* frequency-table parameters follow */
    put(&w, plan[0]->limiter != 2, 1); /* explicit limiter only when nondefault */
    if (enc->channels == 1)
        put(&w, (unsigned)lc_mode, 2); /* LC-Stereo mode */
    put(&w, (unsigned)b->freq_scale, 2);
    put(&w, (unsigned)b->alter, 1);
    put(&w, (unsigned)b->noise_bands, 2);
    if (plan[0]->limiter != 2) {
        put(&w, 2, 2);
        put(&w, (unsigned)plan[0]->limiter, 2);
        put(&w, 1, 1); /* interpolate per subband */
        put(&w, 1, 1); /* no smoothing */
        put(&w, 0, 1);
    }
    put(&w, 1, 1); /* continuity */
    put(&w, (unsigned)(enc->channels == 1 ? lc_mode != 0 : coupled), 1);
    for (ch = 0; ch < (coupled ? 1 : enc->channels); ++ch) {
        if (plan[ch]->split) {
            put(&w, 2, 2); /* VARFIX, no overlap */
            put(&w, 0, 3); /* start at zero */
            put(&w, 1, 2); /* one relative border */
            put(&w, (unsigned)(plan[ch]->split / 4 - 1), 2);
            put(&w, 0, 2); /* no transient pointer */
            put(&w, (unsigned)plan[ch]->high, 1);
            put(&w, (unsigned)plan[ch]->high, 1);
        } else {
            put(&w, 0, 2); /* FIXFIX */
            put(&w, (unsigned)plan[ch]->grid, 2);
            put(&w, (unsigned)plan[ch]->high, 1);
        }
    }
    for (ch = 0; ch < enc->channels; ++ch) {
        int n = 1 << plan[ch]->grid;
        int nb = plan[ch]->high ? b->nh : b->nl;

        for (e = 0; e < n; ++e) {
            if (e && enc->adaptive && !(coupled && ch))
                dt[ch][e] = value_cost(enc, plan[ch]->level[e], plan[ch]->level[e - 1], nb, 1, 6) <
                            value_cost(enc, plan[ch]->level[e], NULL, nb, 0, 6);
            put(&w, (unsigned)dt[ch][e], 1);
        }
        for (e = 0; e < (n > 1 ? 2 : 1); ++e) {
            if (e && enc->adaptive && !(coupled && ch))
                dtn[ch][e] = value_cost(enc, plan[ch]->noise[e], plan[ch]->noise[e - 1], b->nq, 2, 5) <
                             value_cost(enc, plan[ch]->noise[e], NULL, b->nq, 0, 5);
            put(&w, (unsigned)dtn[ch][e], 1);
        }
    }
    for (ch = 0; ch < (coupled ? 1 : enc->channels); ++ch)
        put(&w, (unsigned)plan[ch]->invf, 2); /* channel inverse filtering */
    for (ch = 0; ch < (coupled ? 1 : enc->channels); ++ch)
        put(&w, 0, 2);
    if (plan[0]->wave.mode || (enc->channels == 2 && plan[1]->wave.mode))
        for (ch = 0; ch < enc->channels; ++ch)
            put(&w, 0, 3);
    if (coupled) {
        int nb = plan[0]->high ? b->nh : b->nl;
        int ne = 1 << plan[0]->grid;
        int nq = ne > 1 ? 2 : 1;
        int k;

        for (e = 0; e < ne; ++e)
            put_values(enc, &w, plan[0]->level[e], dt[0][e] ? plan[0]->level[e - 1] : NULL, nb, dt[0][e] ? 1 : 0, 6);
        for (e = 0; e < nq; ++e)
            put_values(enc, &w, plan[0]->noise[e], dtn[0][e] ? plan[0]->noise[e - 1] : NULL, b->nq, dtn[0][e] ? 2 : 0, 5);
        /* Center balance is 12 after the decoder's factor-of-two expansion.
         * All frequency deltas are zero (EnvBalance11F codeword 0). */
        for (e = 0; e < ne; ++e) {
            put(&w, 6, 5);
            for (k = 1; k < nb; ++k)
                put(&w, 0, 1);
        }
        for (e = 0; e < nq; ++e) {
            put(&w, 6, 5);
            for (k = 1; k < b->nq; ++k)
                put(&w, 0, 1);
        }
    } else {
        for (ch = 0; ch < enc->channels; ++ch)
            for (e = 0; e < (1 << plan[ch]->grid); ++e)
                put_values(enc, &w, plan[ch]->level[e], dt[ch][e] ? plan[ch]->level[e - 1] : NULL, plan[ch]->high ? b->nh : b->nl, dt[ch][e] ? 1 : 0, 6);
        for (ch = 0; ch < enc->channels; ++ch)
            for (e = 0; e < (plan[ch]->grid ? 2 : 1); ++e)
                put_values(enc, &w, plan[ch]->noise[e], dtn[ch][e] ? plan[ch]->noise[e - 1] : NULL, b->nq, dtn[ch][e] ? 2 : 0, 5);
    }
    for (ch = 0; ch < enc->channels; ++ch) {
        int count = plan[ch]->wave.mode ? (plan[ch]->wave2.mode ? 2 : 1) : 0;
        int group;

        put(&w, count != 0, 1);
        if (!count)
            continue;
        put(&w, (unsigned)(count - 1), 2);
        for (group = 0; group < count; ++group) {
            const struct wave_plan *v = group ? &plan[ch]->wave2 : &plan[ch]->wave;
            int t, l, u;

            put(&w, (unsigned)v->band, 6);
            put(&w, 0, 2); /* one band per group */
            put(&w, (unsigned)v->mode, 2);
            put(&w, (unsigned)v->flag, 1);
            put(&w, (unsigned)(v->bits - 3), 1);
            put(&w, (unsigned)v->scale, 5);
            l = v->mode & 2 ? 0 : 9;
            u = v->mode & 1 ? 18 : 9;
            for (t = l; t < u; ++t) {
                int value = v->sample[t];

                put(&w, (unsigned)abs(value), (unsigned)v->bits);
                if (value)
                    put(&w, value < 0, 1);
            }
        }
    }
    for (ch = 0; ch < (coupled ? 1 : enc->channels); ++ch)
        put(&w, 0, 1); /* no extensions */
    n = (w.pos + 7) / 8;
    if (w.failed || n < 4 || n > capacity || n - 2 >= 255)
        return -1;
    /* Candidate comparison needs only the validated byte length. */
    if(packet) {
        set_bits(w.bytes, 4, (unsigned)n - 2, 8);
        /* Finalize CRC only for the selected packet. */
        memcpy(packet, w.bytes, n);
    }
    return (int)n;
}

/** \internal Build a complete, independent silent LC-Stereo segment for the
 * leading VBRI info frame, without advancing encoder analysis state.
 * \param enc  Initialized mono-core LC-Stereo encoder.
 * \param packet  Output buffer.
 * \param capacity  Available bytes before VBRI.
 * \return Segment size, or -1 if it cannot be written.
 */
int mp3pro_encoder_lc_info_packet(const struct mp3pro_encoder *enc, uint8_t *packet, size_t capacity) {
    struct envelope_plan quiet = { 0 };
    const struct envelope_plan *plan[2] = { &quiet, NULL };
    int n;

    if(!enc || enc->channels != 1 || !packet)
        return -1;
    quiet.invf = 2;
    quiet.limiter = 2;
    for(int i = 0; i < enc->bands.nq; ++i)
        quiet.noise[0][i] = 30;

    /* LC mode 1, FIXFIX, one low-resolution frequency-coded envelope.
     * The same packet writer and CRC as the audio stream are used. */
    n = packet_write_mode(enc, plan, packet, capacity, 0, 1);
    if(n > 0)
        set_bits(packet, 13, crc7(packet, (size_t)n, 1), 7);
    return n;
}

/* Lossless parameter coupling only: choose a shorter packet when the
 * independent plans have exactly the same quantized energy/noise and grid.
 * This cannot change the modeled per-channel target or inverse filtering.
 * Wave-bearing plans remain independent. */
/** Check the original lossless coupling conditions. */
static int packet_can_couple(const struct mp3pro_encoder *enc, const struct envelope_plan *const plan[2]) {
    int e, nb, nq;
    const struct envelope_plan *a = plan[0], *b;
    if(enc->channels != 2)
        return 0;
    b = plan[1];
    if (a->wave.mode || b->wave.mode || a->grid != b->grid || a->high != b->high ||
        a->split != b->split || a->invf != b->invf || a->limiter != b->limiter)
        return 0;
    nb = a->high ? enc->bands.nh : enc->bands.nl;
    nq = a->grid ? 2 : 1;
    for (e = 0; e < (1 << a->grid); ++e)
        if (memcmp(a->level[e], b->level[e], nb * sizeof(int)))
            return 0;
    for (e = 0; e < nq; ++e)
        if (memcmp(a->noise[e], b->noise[e], enc->bands.nq * sizeof(int)))
            return 0;
    return 1;
}

static int packet_write(const struct mp3pro_encoder *enc, const struct envelope_plan *const plan[2],
                        uint8_t *packet, size_t capacity) {
    uint8_t trial[257];
    int n = packet_write_mode(enc, plan, packet, capacity, 0, enc->lc_mode);
    int m;

    if(!packet_can_couple(enc, plan))
        return n;
    m = packet_write_mode(enc, plan, packet ? trial : NULL, capacity, 1, enc->lc_mode);
    if (m >= 0 && (n < 0 || m < n)) {
        if(packet)
            memcpy(packet, trial, (size_t)m);
        return m;
    }
    return n;
}

/** Uncoupled channel bit cost (excluding the shared header and global
 * wave flag); exact codebook costs, including sign bits and extensions.
 * Kept separate from actual serialization: the winner is rechecked by
 * packet_write before committing history. */
static int channel_cost(const struct mp3pro_encoder *enc, const struct envelope_plan *p) {
    const struct mp3pro_bands *b = &enc->bands;
    int ne = 1 << p->grid, nq = ne > 1 ? 2 : 1, nb = p->high ? b->nh : b->nl;
    int cost = (p->split ? 13 : 5) + ne + nq + 2 + 2 + 1 + 1;
    for(int e = 0; e < ne; ++e) {
        unsigned c = value_cost(enc, p->level[e], NULL, nb, 0, 6);
        if(e && enc->adaptive) {
            unsigned d = value_cost(enc, p->level[e], p->level[e-1], nb, 1, 6);
            if(d < c) c = d;
        }
        if(c == 100000) return -1;
        cost += c;
    }
    for(int e = 0; e < nq; ++e) {
        unsigned c = value_cost(enc, p->noise[e], NULL, b->nq, 0, 5);
        if(e && enc->adaptive) {
            unsigned d = value_cost(enc, p->noise[e], p->noise[e-1], b->nq, 2, 5);
            if(d < c) c = d;
        }
        if(c == 100000) return -1;
        cost += c;
    }
    if(p->wave.mode) {
        int count = p->wave2.mode ? 2 : 1;
        cost += 2;
        for(int group = 0; group < count; ++group) {
            const struct wave_plan *v = group ? &p->wave2 : &p->wave;
            int l = v->mode & 2 ? 0 : 9, u = v->mode & 1 ? 18 : 9;
            cost += 17 + (u - l) * v->bits;
            for(int t = l; t < u; ++t)
                cost += v->sample[t] != 0;
        }
    }
    return cost;
}

/** Count an independent candidate pair using cached channel costs; use
 * the original writer for potentially shorter coupled syntax. */
static int candidate_size(const struct mp3pro_encoder *enc, const struct envelope_plan *const plan[2],
                          int a, int b, size_t capacity) {
    int n = -1;
    if(a >= 0 && (enc->channels == 1 || b >= 0)) {
        int bits = 46 + (enc->channels == 1 ? 2 : 0) + (plan[0]->limiter != 2 ? 7 : 0);
        bits += a + (enc->channels == 2 ? b : 0);
        if(plan[0]->wave.mode || (enc->channels == 2 && plan[1]->wave.mode))
            bits += 3 * enc->channels;
        n = (bits + 7) / 8;
        if(bits > 257 * 8 || n < 4 || (size_t)n > capacity || n - 2 >= 255)
            n = -1;
    }
    if(packet_can_couple(enc, plan)) {
        int m = packet_write_mode(enc, plan, NULL, capacity, 1, enc->lc_mode);
        if(m >= 0 && (n < 0 || m < n))
            return m;
    }
    return n;
}

static struct mp3pro_encoder *mp3pro_encoder_open_mode(int rate, int channels, int kbps, int lc) {
    struct mp3pro_encoder *enc;
    const double pi = 3.1415926535897932384626433832795;
    int i;

    if ((rate != 32000 && rate != 44100 && rate != 48000) || (channels != 1 && channels != 2))
        return NULL;
    /* Candidate banks follow the instance in the same allocation. Both
     * types have double alignment; sizeof(*enc) is alignment-rounded. */
    enc = (struct mp3pro_encoder *)calloc(1, sizeof(*enc) + (size_t)channels * sizeof(struct envelope_plan[PLAN_COUNT]));
    if (!enc)
        return NULL;
    enc->channels = channels;
    mp3pro_encoder_set_simd(enc, 0);
    for (i = 0; i < 20; ++i)
        enc->fade[i] = i < 2 ? 0 : i < 8 ? .5 - .5 * cos(3.14159265358979323846 * (i - 2 + .5) / 6) : 1;
    enc->kbps = kbps;
    build_codes(enc, 0, cb_EnvLevel11F, sizeof(cb_EnvLevel11F) / sizeof(cb_EnvLevel11F[0]), 0, 0, 0);
    build_codes(enc, 1, cb_EnvLevel11T, sizeof(cb_EnvLevel11T) / sizeof(cb_EnvLevel11T[0]), 0, 0, 0);
    build_codes(enc, 2, cb_NoiseLevel11T, sizeof(cb_NoiseLevel11T) / sizeof(cb_NoiseLevel11T[0]), 0, 0, 0);
    enc->adaptive = 1;
    enc->bands.rate = rate;
    enc->bands.start = 5;
    if (lc && rate >= 44100) {
        if (kbps >= 56)
            enc->bands.start = 10;
        else if (kbps >= 48)
            enc->bands.start = 8;
        else if (rate == 44100 && kbps >= 40)
            enc->bands.start = 7;
    }
    if (channels == 2 && kbps >= 64)
        enc->bands.start = kbps >= 80 ? 8 : 6;
    /* Wider native core and valid upper-band geometry at 64 kbps.
     * Keep all lower-rate and 32 kHz profiles at their existing crossover. */
    if (!lc && channels == 2 && kbps == 64 && rate >= 44100)
        ++enc->bands.start;
    enc->wave_enabled = 1;
    enc->bands.stop = 13;
    enc->bands.freq_scale = 2;
    enc->bands.alter = 1;
    enc->bands.noise_bands = 1;
    /* Keep the established crossover; choose the widest valid stop band
     * within the legacy decoder's master-table width limit. */
    {
        int limit = rate == 44100 ? 36 : rate == 48000 ? 33 : 48;

        while (enc->bands.stop > 0) {
            if (bands(&enc->bands) &&
                enc->bands.hi[enc->bands.nh] - enc->bands.hi[0] <= limit &&
                enc->bands.nh <= 48 && enc->bands.nl <= 32 && map_patches(enc))
                break;
            --enc->bands.stop;
        }
    }
    if (enc->bands.stop == 0) {
        free(enc);
        return NULL;
    }
    for (i = 0; i < 128; ++i) {
        enc->pre[i] = phasor(pi * i / 128);
        enc->twiddle[i] = phasor(2 * pi * i / 128);
    }
    for (int half = 1; half <= 64; half *= 2)
        for (i = 0; i < half; ++i)
            enc->fft_twiddle[half - 1 + i] = enc->twiddle[i * (64 / half)];
    for (i = 0; i < 64; ++i) {
        enc->post[i] = phasor(-pi * (i + .5) / 256);
        enc->wave_axis[i] = phasor((i + .5) * 63 * 3.14159265358979323846 / 128);
    }
    /* Encoder geometry and the legal envelope/noise/wave grids are fixed
     * for the instance. Use the same binary64 expressions once, rather
     * than recalculating them for each candidate and QMF slot. */
    for (i = 0; i < 36; ++i)
        enc->envelope_energy[i] = 64 * exp2(i);
    for (i = 0; i < 31; ++i)
        enc->noise_ratio[i] = exp2(6.0 - i);
    for (int bits = 3; bits <= 4; ++bits) {
        for (i = 0; i < 32; ++i) {
            double lev = exp2((i + 21.5) / 3.0) * exp2(4 - bits);

            if (i >= 29)
                lev *= 1 - .02 * (i - 28);
            enc->wave_level[bits - 3][i] = lev;
        }
    }
    {
        const struct mp3pro_bands *h = &enc->bands;
        int kx = h->hi[0], k2 = h->hi[h->nh];

        enc->limiter_groups = clamp_int(nearest(2 * log2((double)k2 / kx)), 1, h->nl);
        for (i = kx; i < k2; ++i)
            enc->image_region[i] = (i - kx) * 3 / (k2 - kx);
    }
    return enc;
}

struct mp3pro_encoder *mp3pro_encoder_open_bitrate(int rate, int channels, int kbps) {
    return mp3pro_encoder_open_mode(rate, channels, kbps, 0);
}

struct mp3pro_encoder *mp3pro_encoder_open_lc(int rate, int kbps) {
    return mp3pro_encoder_open_mode(rate, 1, kbps, 1);
}

struct mp3pro_encoder *mp3pro_encoder_open(int rate, int channels) {
    return mp3pro_encoder_open_bitrate(rate, channels, 0);
}

int mp3pro_encoder_set_lc_mode(struct mp3pro_encoder *enc, int mode) {
    if (!enc || enc->channels != 1 || mode < 0 || mode > 3)
        return -1;
    enc->lc_mode = mode;
    return 0;
}

/* Price ancillary bytes relative to the nominal core budget. */
void mp3pro_encoder_set_variable_quality(struct mp3pro_encoder *enc, int enabled) {
    if (enc)
        enc->variable_quality = enabled != 0;
}


void mp3pro_encoder_close(struct mp3pro_encoder *enc) {
    free(enc);
}

int mp3pro_encoder_enable_adaptive(struct mp3pro_encoder *enc, int enable) {
    if (!enc || (enable != 0 && enable != 1))
        return -1;
    enc->adaptive = enable;
    return 0;
}

int mp3pro_encoder_crossover(const struct mp3pro_encoder *enc) {
    return enc ? (enc->bands.lo[0] * enc->bands.rate) / 128 : 0;
}

int mp3pro_encoder_frame_lookahead(struct mp3pro_encoder *enc, const double *pcm,
                                   const double *future, uint8_t *packet, size_t capacity) {
    struct frame_scratch *scratch;
    double (*next)[640], (*power)[18][64], (*patched)[18][64];
    struct tonal_state *tonal;
    struct complex64 (*slots)[64], (*channel_slots)[32][64];
    struct envelope_plan (*plans)[PLAN_COUNT], *fallback;
    struct model_input *model;
    int level[2][64] = { { 0 } }, noise[2][64] = { { 0 } };
    const struct envelope_plan *selected[2] = { NULL, NULL };
    const struct envelope_plan *committed[2] = { NULL, NULL };
    uint8_t best[256];
    uint8_t duplicate[2][PLAN_COUNT] = { {0} };
    int cached_cost[2][PLAN_COUNT];
    double best_error = HUGE_VAL, byte_cost = 0;
    int i, ch, n, j, best_size = -1, limiter = 3;
    int weak_core[2] = {0, 0};
    int reuse;

    if (!enc || enc->channels < 1 || enc->channels > 2 || !pcm || !packet || capacity < 4)
        return -1;
    for (i = 0; i < (future ? 1536 : 1152) * enc->channels; ++i) {
        uint64_t bits;

        /* Bitwise check remains effective in LAME's fast-math builds. */
        memcpy(&bits, i < 1152 * enc->channels ? pcm + i : future + (i - 1152 * enc->channels), sizeof(bits));
        if ((bits & UINT64_C(0x7fffffffffffffff)) > UINT64_C(0x4020000000000000))
            return -1;
    }
    reuse = enc->lookahead_valid &&
            memcmp(pcm, enc->lookahead_pcm, (size_t)384 * enc->channels * sizeof(*pcm)) == 0;
    scratch = &enc->scratch;
    next = scratch->next;
    tonal = scratch->tonal;
    channel_slots = scratch->channel_slots;
    power = scratch->power;
    plans = (struct envelope_plan (*)[PLAN_COUNT])(enc + 1);
    fallback = scratch->fallback;
    patched = scratch->patched;
    model = scratch->model;
    memcpy(next, enc->history, sizeof(scratch->next));
    memcpy(tonal, enc->tonal, sizeof(scratch->tonal));
    for (ch = 0; ch < enc->channels; ++ch) {
        int invf = 2;
        slots = channel_slots[ch];
        memcpy(slots, tonal[ch].history, sizeof(tonal[ch].history));
        analyze_channel(enc, next[ch], pcm + ch, level[ch], noise[ch], enc->adaptive ? power[ch] : NULL, slots, ch, reuse);
        if (future) {
            double history[640];

            memcpy(history, next[ch], sizeof(history));
            for (i = 0; i < 6; ++i)
                analysis_slot(enc, history, future + ch + i * 64 * enc->channels, slots[26 + i]);
        }
        tonal_plan(enc, &tonal[ch], slots, future != NULL, level[ch], noise[ch], &invf);
        if (enc->adaptive) {
            patch_energy(enc, &enc->tonal[ch], &tonal[ch], slots, patched[ch]);
            prepare_model_input(enc, power[ch], &model[ch]
                                );
        }
        memset(&fallback[ch], 0, sizeof(fallback[ch]));
        fallback[ch].invf = invf;
        memcpy(fallback[ch].level[0], level[ch], sizeof(level[ch]));
        memcpy(fallback[ch].noise[0], noise[ch], sizeof(noise[ch]));
        selected[ch] = &fallback[ch];
        if (enc->adaptive) {
            /* Candidate zero is the original low-resolution fallback. */
            plans[ch][0] = fallback[ch];
            for (i = 1; i < BASE_PLAN_COUNT; ++i) {
                int grid = i < 6 ? i / 2 : 1;
                int split = i < 6 ? 0 : 4 * (1 + (i - 6) / 2);
                const struct envelope_plan *noise_ref = NULL;

                /* FIXFIX grids 1 and 2 have midpoint 10. Other split
                 * pairs differ only in envelope frequency resolution. */
                if (i >= 3 && i <= 5)
                    noise_ref = &plans[ch][2];
                else if (i >= 7 && (i & 1))
                    noise_ref = &plans[ch][i - 1];

                make_plan(&enc->bands, &plans[ch][i], power[ch], noise[ch], slots,
                          grid, i % 2, split, 2, noise_ref);
                plans[ch][i].invf = invf;
            }
        }
    }
    /* Both channels share the limiter header. Evaluate a relaxed cap only
     * if the patch source has adequate energy and no narrow-band dominance. */
    if (!enc->adaptive)
        limiter = 2;
    for (ch = 0; enc->adaptive && ch < enc->channels; ++ch) {
        double low = 0, high = 0, peak = 0, generated = 0, input_peak = 0;
        int k, t;

        for (k = 0; k < enc->bands.hi[enc->bands.nh]; ++k) {
            double e = 0;

            for (t = 0; t < 18; ++t) {
                e += power[ch][t][k];
                if (k >= enc->bands.hi[0])
                    generated += patched[ch][t][k];
            }
            if (k < enc->bands.hi[0])
                low += e;
            else {
                high += e;
                peak = fmax(peak, e);
            }
        }
        for (t = 0; t < 1152; ++t) {
            double const magnitude = fabs(pcm[t * enc->channels + ch]);
            if (magnitude > input_peak)
                input_peak = magnitude;
        }
        /* Near full-scale high-only sources can create concentrated gain
         * on tiny core transients. Restrict those frames to a conservative
         * envelope headroom target; never attenuate the core. */
        weak_core[ch] = input_peak > .60 && high > 4096 && low < .002 * high;
        /* A loud high-only signal has an unreliable MP3 patch source.
         * Reduce the relative gain cap rather than amplify core leakage.
         * Both channels share this header; never undo a stricter decision. */
        if (input_peak > .50 && high > 4096 &&
            ((low < .05 * high && generated < .04 * high) ||
             (peak > .45 * high && (low < .10 * high || generated < .04 * high))))
            limiter = 0;
        else if (limiter > 2 && (high < 4096 || low < .1 * high || generated < .04 * high ||
            (peak > .65 * high && (high > 2 * low || input_peak > .85))))
            limiter = 2;
    }
    for (ch = 0; ch < enc->channels; ++ch) {
        fallback[ch].limiter = limiter;
        if (weak_core[ch]) {
            for (j = 0; j < enc->bands.nl; ++j)
                fallback[ch].level[0][j] = clamp_int(fallback[ch].level[0][j] - 1, 0, 35);
            for (i = 0; i < BASE_PLAN_COUNT; ++i) {
                int nb = plans[ch][i].high ? enc->bands.nh : enc->bands.nl;
                int e;

                for (e = 0; e < (1 << plans[ch][i].grid); ++e)
                    for (j = 0; j < nb; ++j)
                        plans[ch][i].level[e][j] = clamp_int(plans[ch][i].level[e][j] - 1, 0, 35);
            }
        }
        if (enc->adaptive) {
            double mean[4][64];
            int mean_grid = -1, mean_split = -1;
            scratch->wave_cache.count = 0;
            for(int k = 0; k < 64; ++k)
                scratch->wave_cache.map[k] = -1;

            /* Score each base and its refinement together. The base prediction
             * is also the input to refinement; keep the indexed candidates
             * and the subsequent packet search order unchanged. */
            for(int base = 0; base < BASE_PLAN_COUNT; ++base) {
                int refined = base + BASE_PLAN_COUNT;

                plans[ch][base].limiter = limiter;
                plans[ch][refined] = plans[ch][base];
                if(plans[ch][base].grid != mean_grid || plans[ch][base].split != mean_split) {
                    prepare_patch_means(enc, &plans[ch][base], patched[ch], mean);
                    mean_grid = plans[ch][base].grid;
                    mean_split = plans[ch][base].split;
                }
                modeled_energy_with_means(enc, &plans[ch][base], patched[ch], scratch->prediction, mean);
                if(!weak_core[ch])
                    refine_plan(enc, &plans[ch][refined], power[ch], patched[ch], scratch->prediction);

                for(int pass = 0; pass < 2; ++pass) {
                    i = base + pass * BASE_PLAN_COUNT;
                    if(pass) {
                        if(!memcmp(plans[ch][i].level, plans[ch][base].level,
                                   sizeof(plans[ch][i].level))) {
                            duplicate[ch][i] = 1;
                            duplicate[ch][i + REFINED_PLAN_COUNT] = 1;
                            duplicate[ch][i + SINGLE_PLAN_COUNT] = 1;
                            continue;
                        }
                        modeled_energy_with_means(enc, &plans[ch][i], patched[ch], scratch->prediction, mean);
                    }
                    plans[ch][i].error = model_error(enc, &plans[ch][i], &model[ch], patched[ch], scratch->prediction);
                    /* Search into small local wave descriptors; copy a full
                     * envelope only when the variant is actually eligible. */
                    {
                        struct wave_plan wave = {0}, wave2 = {0};
                        int wi = i + REFINED_PLAN_COUNT, ei = i + SINGLE_PLAN_COUNT;

                        if(future)
                            make_wave(enc, power[ch], scratch->prediction, &model[ch], channel_slots[ch], enc->tonal[ch].wave, 0, &wave, -1, &scratch->wave_cache);
                        if(wave.mode) {
                            plans[ch][wi] = plans[ch][i];
                            plans[ch][wi].wave = wave;
                            plans[ch][wi].error = model_error(enc, &plans[ch][wi], &model[ch], patched[ch], scratch->prediction) + .025 * plans[ch][i].error;
                        } else
                            duplicate[ch][wi] = 1;

                        memset(&wave, 0, sizeof(wave));
                        if(future) {
                            make_wave(enc, power[ch], scratch->prediction, &model[ch], channel_slots[ch], enc->tonal[ch].wave, 1, &wave, -1, &scratch->wave_cache);
                            if(wave.mode)
                                make_wave(enc, power[ch], scratch->prediction, &model[ch], channel_slots[ch], enc->tonal[ch].wave, 1, &wave2, wave.band, &scratch->wave_cache);
                        }
                        if(wave.mode) {
                            plans[ch][ei] = plans[ch][i];
                            plans[ch][ei].wave = wave;
                            plans[ch][ei].wave2 = wave2;
                            plans[ch][ei].error = model_error(enc, &plans[ch][ei], &model[ch], patched[ch], scratch->prediction) + (wave2.mode ? .030 : .025) * plans[ch][i].error;
                        } else
                            duplicate[ch][ei] = 1;
                    }
                }
            }
        }
    }
    if (enc->adaptive && enc->channels == 2 && enc->kbps >= 48) {
        double low = 0, high = 0;
        int k, t;

        for (ch = 0; ch < enc->channels; ++ch)
            for (t = 0; t < 18; ++t) {
                for (k = 0; k < enc->bands.hi[0]; ++k)
                    low += power[ch][t][k];
                for (; k < enc->bands.hi[enc->bands.nh]; ++k)
                    high += power[ch][t][k];
            }
        /* A byte spent in SBR removes a byte from the core. Apply a soft
         * energy-dependent price above 28 bytes at conventional stereo
         * rates of at least 48 kbps; bound the price on bass-heavy inputs. */
        byte_cost = (enc->kbps < 80 ? .00020 : .00006) * fmin(low, 50 * high);
    }
    /* Keep an encodable low-resolution plan within the reserved bit budget. */
    for (i = 0; i < 36; ++i) {
        n = packet_write(enc, selected, NULL, capacity);
        if (n >= 0) {
            best_size = n;
            for (ch = 0; ch < enc->channels; ++ch)
                committed[ch] = &fallback[ch];
            if (enc->adaptive) {
                best_error = 0;
                for (ch = 0; ch < enc->channels; ++ch) {
                    /* The first fallback is the already scored base plan.
                     * After budget reduction, its levels may differ and
                     * must be modeled again. */
                    if (i == 0) {
                        fallback[ch].error = plans[ch][0].error;
                        memcpy(fallback[ch].image_energy, plans[ch][0].image_energy,
                               sizeof(fallback[ch].image_energy));
                        memcpy(fallback[ch].image_ratio, plans[ch][0].image_ratio,
                               sizeof(fallback[ch].image_ratio));
                        best_error += fallback[ch].error;
                    } else
                        best_error += model_error(enc, &fallback[ch], &model[ch], patched[ch], NULL);
                }
                if (enc->channels == 2)
                    best_error += stereo_image_error(&fallback[0], &fallback[1]);
                best_error += byte_cost * (n > 28 ? n - 28 : 0);
            }
            break;
        }
        {
            int changed = 0;

            for (ch = 0; ch < enc->channels; ++ch) {
                int k;

                for (k = 1; k < enc->bands.nl; ++k) {
                    if (fallback[ch].level[0][k] > fallback[ch].level[0][0]) {
                        --fallback[ch].level[0][k];
                        changed = 1;
                    } else if (fallback[ch].level[0][k] < fallback[ch].level[0][0]) {
                        ++fallback[ch].level[0][k];
                        changed = 1;
                    }
                }
                for (k = 1; k < enc->bands.nq; ++k) {
                    if (fallback[ch].noise[0][k] != fallback[ch].noise[0][0]) {
                        fallback[ch].noise[0][k] = fallback[ch].noise[0][0];
                        changed = 1;
                    }
                }
            }
            /* An unchanged fallback would fail with the same byte budget.
             * Still search all adaptive candidates below. */
            if (!changed)
                break;
        }
    }
    /* Choose independently for each channel within the shared byte budget.
     * Keep the simpler representation for equal model distortion. Skip invalid
     * candidates before evaluating the stereo term; its nonnegative error can
     * only increase the ordered sum. Strict comparisons preserve all ties. */
    for(ch = 0; ch < enc->channels; ++ch)
        for(i = 0; i < PLAN_COUNT; ++i)
            cached_cost[ch][i] = -2; /* not yet computed */
    
    
     /* Compact eligible plans once, preserving the original traversal and ties. */
    {
        int eligible[2][PLAN_COUNT], count[2] = {0, 0};

        if(enc->adaptive)
            for(ch = 0; ch < enc->channels; ++ch)
                for(i = 0; i < PLAN_COUNT; ++i)
                    if(!duplicate[ch][i] && (i < REFINED_PLAN_COUNT || plans[ch][i].wave.mode))
                        eligible[ch][count[ch]++] = i;

        for(int a = 0; a < count[0]; ++a) {
            i = eligible[0][a];
            selected[0] = &plans[0][i];
            for(int b = 0; b < (enc->channels == 2 ? count[1] : 1); ++b) {
                double error = plans[0][i].error;

                j = enc->channels == 2 ? eligible[1][b] : 0;
                if(enc->channels == 2) {
                    selected[1] = &plans[1][j];
                    error += plans[1][j].error;
                    if (best_size >= 0 && error > best_error)
                        continue;
                    error += stereo_image_error(&plans[0][i], &plans[1][j]);
                }
                if (best_size >= 0 && error > best_error)
                    continue;
                if(cached_cost[0][i] == -2)
                    cached_cost[0][i] = channel_cost(enc, selected[0]);
                if(enc->channels == 2 && cached_cost[1][j] == -2)
                    cached_cost[1][j] = channel_cost(enc, selected[1]);
                n = candidate_size(enc, selected, cached_cost[0][i],
                                   enc->channels == 2 ? cached_cost[1][j] : 0, capacity);
                if (n >= 0) {
                    error += byte_cost * (n > 28 ? n - 28 : 0);
                }
                if (n >= 0 && (best_size < 0 || error < best_error ||
                               (error == best_error && n < best_size))) {
                    best_size = n;
                    best_error = error;
                    for (ch = 0; ch < enc->channels; ++ch)
                        committed[ch] = selected[ch];
                }
            }
        }
    }
    /* All candidate costs used the actual coding rules in count-only
     * mode. Materialize exactly the winning packet, including coupling. */
    if(best_size < 0 || packet_write(enc, committed, best, capacity) != best_size)
        return -1;
    set_bits(best, 13, crc7(best, (size_t)best_size, enc->channels), 7);
    enc->lookahead_valid = future != NULL;
    if (future) {
        memcpy(enc->lookahead_pcm, future, (size_t)384 * enc->channels * sizeof(*future));
        for (ch = 0; ch < enc->channels; ++ch) {
            double *history = enc->lookahead_history[ch];
            memcpy(enc->lookahead_slots[ch], channel_slots[ch] + 26,
                   sizeof(enc->lookahead_slots[ch]));
            memcpy(history + 384, next[ch], (640 - 384) * sizeof(*history));
            for (i = 0; i < 384; ++i)
                history[i] = future[(383 - i) * enc->channels + ch] * 32768.0;
        }
    }
    memcpy(packet, best, (size_t)best_size);
    memcpy(enc->history, next, sizeof(scratch->next));
    /* Remember the transmitted noise values, including any budget fallback. */
    for (ch = 0; ch < enc->channels; ++ch) {
        memcpy(tonal[ch].noise, committed[ch]->noise[committed[ch]->grid ? 1 : 0], enc->bands.nq * sizeof(int));
        tonal[ch].wave = committed[ch]->wave.mode != 0;
    }
    memcpy(enc->tonal, tonal, sizeof(scratch->tonal));
    return best_size;
}

int mp3pro_encoder_frame(struct mp3pro_encoder *enc, const double *pcm,
                         uint8_t *packet, size_t capacity) {
    return mp3pro_encoder_frame_lookahead(enc, pcm, NULL, packet, capacity);
}

#endif /* LAME_ENABLE_MP3PRO */
