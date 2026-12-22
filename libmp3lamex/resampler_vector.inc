/* Four independent SIMD accumulators. */
#include <immintrin.h>
#if Q64_TIER == 1
#define SRC_FN lame_src_dot_sse2
#define SRC_STEREO_FN lame_src_dot_stereo_sse2
#define SRC_TARGET "sse2"
#if LAME_USE_FLOAT32
#define SRC_V __m128
#define SRC_LANES 4
#define SRC_LOAD _mm_loadu_ps
#define SRC_ZERO _mm_setzero_ps
#define SRC_ADD _mm_add_ps
#define SRC_MUL _mm_mul_ps
#define SRC_STORE _mm_storeu_ps
#else
#define SRC_V __m128d
#define SRC_LANES 2
#define SRC_LOAD _mm_loadu_pd
#define SRC_ZERO _mm_setzero_pd
#define SRC_ADD _mm_add_pd
#define SRC_MUL _mm_mul_pd
#define SRC_STORE _mm_storeu_pd
#endif
#else
#if Q64_TIER == 2
#define SRC_FN lame_src_dot_avx
#define SRC_STEREO_FN lame_src_dot_stereo_avx
#define SRC_TARGET "avx"
#else
#define SRC_FN lame_src_dot_avx2
#define SRC_STEREO_FN lame_src_dot_stereo_avx2
#define SRC_TARGET "avx2,fma"
#endif
#if LAME_USE_FLOAT32
#define SRC_V __m256
#define SRC_LANES 8
#define SRC_LOAD _mm256_loadu_ps
#define SRC_ZERO _mm256_setzero_ps
#define SRC_ADD _mm256_add_ps
#define SRC_MUL _mm256_mul_ps
#define SRC_STORE _mm256_storeu_ps
#define SRC_FMA _mm256_fmadd_ps
#else
#define SRC_V __m256d
#define SRC_LANES 4
#define SRC_LOAD _mm256_loadu_pd
#define SRC_ZERO _mm256_setzero_pd
#define SRC_ADD _mm256_add_pd
#define SRC_MUL _mm256_mul_pd
#define SRC_STORE _mm256_storeu_pd
#define SRC_FMA _mm256_fmadd_pd
#endif
#endif
#if Q64_TIER == 3
#define SRC_MAC(a,b,c) SRC_FMA(a,b,c)
#else
#define SRC_MAC(a,b,c) SRC_ADD(SRC_MUL(a,b),c)
#endif
#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((target(SRC_TARGET),noinline))
#endif
sample_t SRC_FN(const sample_t *x, const sample_t *h, int n)
{
	SRC_V a = SRC_ZERO(), b = SRC_ZERO(), c = SRC_ZERO(), d = SRC_ZERO();
	sample_t lanes[SRC_LANES];
	double sum = 0.0;
	int i = 0, j;
	for(; i+4*SRC_LANES <= n; i += 4*SRC_LANES) {
		a = SRC_MAC(SRC_LOAD(x+i), SRC_LOAD(h+i), a);
		b = SRC_MAC(SRC_LOAD(x+i+SRC_LANES), SRC_LOAD(h+i+SRC_LANES), b);
		c = SRC_MAC(SRC_LOAD(x+i+2*SRC_LANES), SRC_LOAD(h+i+2*SRC_LANES), c);
		d = SRC_MAC(SRC_LOAD(x+i+3*SRC_LANES), SRC_LOAD(h+i+3*SRC_LANES), d);
	}
	for(; i+SRC_LANES <= n; i += SRC_LANES) a = SRC_MAC(SRC_LOAD(x+i), SRC_LOAD(h+i), a);
	SRC_STORE(lanes, SRC_ADD(SRC_ADD(a,b),SRC_ADD(c,d)));
	for(j = 0; j < SRC_LANES; ++j) sum += lanes[j];
	for(; i < n; ++i) sum += (double)x[i]*h[i];
	return (sample_t)sum;
}
#if defined(_M_X64) || defined(__x86_64__)
#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((target(SRC_TARGET),noinline))
#endif
void SRC_STEREO_FN(const sample_t *left, const sample_t *right, const sample_t *h, int n,
		sample_t *yl, sample_t *yr)
{
	SRC_V la = SRC_ZERO(), lb = SRC_ZERO(), lc = SRC_ZERO(), ld = SRC_ZERO();
	SRC_V ra = SRC_ZERO(), rb = SRC_ZERO(), rc = SRC_ZERO(), rd = SRC_ZERO();
	sample_t l[SRC_LANES], r[SRC_LANES];
	double sl = 0.0, sr = 0.0;
	int i = 0, j;
	for(; i+4*SRC_LANES <= n; i += 4*SRC_LANES) {
		SRC_V c = SRC_LOAD(h+i);
		la = SRC_MAC(SRC_LOAD(left+i), c, la);
		ra = SRC_MAC(SRC_LOAD(right+i), c, ra);
		c = SRC_LOAD(h+i+SRC_LANES);
		lb = SRC_MAC(SRC_LOAD(left+i+SRC_LANES), c, lb);
		rb = SRC_MAC(SRC_LOAD(right+i+SRC_LANES), c, rb);
		c = SRC_LOAD(h+i+2*SRC_LANES);
		lc = SRC_MAC(SRC_LOAD(left+i+2*SRC_LANES), c, lc);
		rc = SRC_MAC(SRC_LOAD(right+i+2*SRC_LANES), c, rc);
		c = SRC_LOAD(h+i+3*SRC_LANES);
		ld = SRC_MAC(SRC_LOAD(left+i+3*SRC_LANES), c, ld);
		rd = SRC_MAC(SRC_LOAD(right+i+3*SRC_LANES), c, rd);
	}
	for(; i+SRC_LANES <= n; i += SRC_LANES) {
		SRC_V c = SRC_LOAD(h+i);
		la = SRC_MAC(SRC_LOAD(left+i), c, la);
		ra = SRC_MAC(SRC_LOAD(right+i), c, ra);
	}
	SRC_STORE(l, SRC_ADD(SRC_ADD(la,lb),SRC_ADD(lc,ld)));
	SRC_STORE(r, SRC_ADD(SRC_ADD(ra,rb),SRC_ADD(rc,rd)));
	for(j = 0; j < SRC_LANES; ++j) {
		sl += l[j];
		sr += r[j];
	}
	for(; i < n; ++i) {
		sl += (double)left[i]*h[i];
		sr += (double)right[i]*h[i];
	}
	*yl = (sample_t)sl;
	*yr = (sample_t)sr;
}
#endif
#undef SRC_STEREO_FN
#undef SRC_FN
#undef SRC_TARGET
#undef SRC_V
#undef SRC_LANES
#undef SRC_LOAD
#undef SRC_ZERO
#undef SRC_ADD
#undef SRC_MUL
#undef SRC_STORE
#undef SRC_FMA
#undef SRC_MAC
#if LAME_ENABLE_MP3PRO && Q64_TIER == 2
/*
 * Eight half-rate outputs retain independent binary64 accumulators. A pair
 * of taps consumes the even and odd lanes of the same contiguous input,
 * reducing load traffic without changing the order of either multiply/add.
 * The caller supplies 144 readable samples, including one unused lane.
 */
#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((target("avx"),noinline))
#endif
void pro_halfband8_avx(const sample_t *x, const double *h, sample_t *out)
{
    __m256d sum[2] = { _mm256_setzero_pd(), _mm256_setzero_pd() };
    int i, j;
    for (i = 0; i < 128; i += 2) {
        __m256d const even = _mm256_set1_pd(h[i]), odd = _mm256_set1_pd(h[i + 1]);
        for (j = 0; j < 2; ++j) {
#if LAME_USE_FLOAT32
            __m128 const a = _mm_loadu_ps(x + i + 8 * j);
            __m128 const b = _mm_loadu_ps(x + i + 8 * j + 4);
            __m256d const e = _mm256_cvtps_pd(_mm_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 2, 0)));
            __m256d const o = _mm256_cvtps_pd(_mm_shuffle_ps(a, b, _MM_SHUFFLE(3, 1, 3, 1)));
#else
            __m256d const a = _mm256_loadu_pd(x + i + 8 * j);
            __m256d const b = _mm256_loadu_pd(x + i + 8 * j + 4);
            __m256d const e = _mm256_unpacklo_pd(a, b), o = _mm256_unpackhi_pd(a, b);
#endif
            sum[j] = _mm256_add_pd(sum[j], _mm256_mul_pd(e, even));
            sum[j] = _mm256_add_pd(sum[j], _mm256_mul_pd(o, odd));
        }
    }
    for (j = 0; j < 2; ++j) {
        double v[4];
#if LAME_USE_FLOAT32
        __m128 const a = _mm_loadu_ps(x + 128 + 8 * j);
        __m128 const b = _mm_loadu_ps(x + 132 + 8 * j);
        __m256d const e = _mm256_cvtps_pd(_mm_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 2, 0)));
#else
        __m256d const e = _mm256_unpacklo_pd(_mm256_loadu_pd(x + 128 + 8 * j),
                                            _mm256_loadu_pd(x + 132 + 8 * j));
#endif
        sum[j] = _mm256_add_pd(sum[j], _mm256_mul_pd(e, _mm256_set1_pd(h[128])));
        _mm256_storeu_pd(v, sum[j]);
        out[4 * j] = (sample_t)v[0];
#if LAME_USE_FLOAT32
        out[4 * j + 1] = (sample_t)v[1];
        out[4 * j + 2] = (sample_t)v[2];
#else
        /* Unpack kept the independent lanes in the order 0,2,1,3. */
        out[4 * j + 1] = (sample_t)v[2];
        out[4 * j + 2] = (sample_t)v[1];
#endif
        out[4 * j + 3] = (sample_t)v[3];
    }
}
#endif
