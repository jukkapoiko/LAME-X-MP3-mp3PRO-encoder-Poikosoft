/* Included per tier. MSVC: dedicated translation unit and /arch setting.
 * GCC/Clang: per-function CPU target attributes. */
#include <immintrin.h>
#include "fft_pvt.h"
#if Q64_TIER == 1
#define Q64_NAME(x) q64_##x##_sse2
#define Q64_N 4
#define Q64_V __m128
#define Q64_LOAD _mm_loadu_ps
#define Q64_STORE _mm_storeu_ps
#define Q64_SET _mm_set1_ps
#define Q64_MUL _mm_mul_ps
#define Q64_SUB _mm_sub_ps
#define Q64_ADD _mm_add_ps
#define Q64_REVERSE(v) _mm_shuffle_ps(v,v,_MM_SHUFFLE(0,1,2,3))
#define Q64_SQRT _mm_sqrt_ps
#define Q64_ABS(v) _mm_andnot_ps(_mm_set1_ps(-0.0), v)
#define Q64_CMP(a,b) _mm_cmpge_ps(a,b)
#define Q64_MASK _mm_movemask_ps
#define Q64_TRUNC _mm_cvttps_epi32
#define Q64_ATTR_STRING "sse2"
#else
#if Q64_TIER == 2
#define Q64_NAME(x) q64_##x##_avx
#define Q64_ATTR_STRING "avx"
#else
#define Q64_NAME(x) q64_##x##_avx2
#define Q64_ATTR_STRING "avx2,fma"
#endif
#define Q64_N 8
#define Q64_V __m256
#define Q64_LOAD _mm256_loadu_ps
#define Q64_STORE _mm256_storeu_ps
#define Q64_SET _mm256_set1_ps
#define Q64_MUL _mm256_mul_ps
#define Q64_SUB _mm256_sub_ps
#define Q64_ADD _mm256_add_ps
#define Q64_REVERSE(v) _mm256_permute_ps(_mm256_permute2f128_ps(v,v,1),_MM_SHUFFLE(0,1,2,3))
#define Q64_SQRT _mm256_sqrt_ps
#define Q64_ABS(v) _mm256_andnot_ps(_mm256_set1_ps(-0.0), v)
#define Q64_CMP(a,b) _mm256_cmp_ps(a,b,_CMP_GE_OQ)
#define Q64_MASK _mm256_movemask_ps
#define Q64_TRUNC _mm256_cvttps_epi32
#endif
#if defined(_MSC_VER)
#define Q64_ATTR __declspec(noinline)
#else
#define Q64_ATTR __attribute__((target(Q64_ATTR_STRING),noinline))
#endif

/** Shared vector level selector; quantization and noise use the same grid. */
#if defined(_MSC_VER)
#define Q64_INLINE static __forceinline
#else
#define Q64_INLINE static inline __attribute__((target(Q64_ATTR_STRING),always_inline))
#endif
Q64_INLINE void
Q64_NAME(levelvec)(Q64_V x, int *q, const float *boundary)
{
#if (Q64_TIER == 1)
	__m128i qi = _mm_cvttps_epi32(x);
	int q0 = _mm_cvtsi128_si32(qi);
	int q1 = _mm_cvtsi128_si32(_mm_srli_si128(qi,4));
	int q2 = _mm_cvtsi128_si32(_mm_srli_si128(qi,8));
	int q3 = _mm_cvtsi128_si32(_mm_srli_si128(qi,12));
	__m128 bounds = _mm_set_ps(boundary[q3],boundary[q2],boundary[q1],boundary[q0]);
	qi = _mm_sub_epi32(qi,_mm_castps_si128(_mm_cmpge_ps(x,bounds)));
	_mm_storeu_si128((__m128i *)(void *)q,qi);
#else
#if Q64_TIER == 1
    _mm_storeu_si128((__m128i *)(void *)q,Q64_TRUNC(x));
#else
    _mm256_storeu_si256((__m256i *)(void *)q,Q64_TRUNC(x));
#endif
    float bounds[Q64_N];
    for(int j = 0; j < Q64_N; ++j) bounds[j] = boundary[q[j]];
    int mask = Q64_MASK(Q64_CMP(x,Q64_LOAD(bounds)));
    for(int j = 0; j < Q64_N; ++j) q[j] += (mask >> j) & 1;
#endif
}

#if Q64_TIER == 3
/* Eight table entries fit exactly in a YMM register. The original gather
 * remains authoritative if any index lies outside the first eight. */
Q64_INLINE __m256
Q64_NAME(table8)(const float *table, __m256i q)
{
	if(_mm256_testz_si256(q,_mm256_set1_epi32(~7)))
		return _mm256_permutevar8x32_ps(_mm256_loadu_ps(table),q);
	return _mm256_i32gather_ps(table,q,4);
}
/* Eight levels remain in registers across both table lookups. */
Q64_INLINE __m256i
Q64_NAME(levelreg)(__m256 x, const float *boundary)
{
	__m256i q = _mm256_cvttps_epi32(x);
	__m256 b = Q64_NAME(table8)(boundary,q);
	return _mm256_sub_epi32(q,_mm256_castps_si256(_mm256_cmp_ps(x,b,_CMP_GE_OQ)));
}
#endif

/** Select nearest reconstruction levels, using Float32 comparisons. */
Q64_ATTR void
Q64_NAME(quant)(unsigned int n, float step, const float *xr, int *ix, const float *boundary)
{
    unsigned int i = 0;
    Q64_V scale = Q64_SET(step);
    for (; i + Q64_N <= n; i += Q64_N) {
#if Q64_TIER == 3
        __m256i q = Q64_NAME(levelreg)(Q64_MUL(Q64_LOAD(xr+i),scale), boundary);
        _mm256_storeu_si256((__m256i *)(void *)(ix+i),q);
#else
        int q[Q64_N];
        Q64_NAME(levelvec)(Q64_MUL(Q64_LOAD(xr+i),scale),q, boundary);
        for (int j = 0; j < Q64_N; ++j) ix[i+j] = q[j];
#endif
    }
    for (; i < n; ++i) ix[i] = q64_level_table(xr[i] * step, boundary);
}

/** Calculate |MDCT|^(3/4) in SIMD; ordered scalar sum/max. */
Q64_ATTR void
Q64_NAME(power)(gr_info *gi, float *xrpow, int upper, float *sum)
{
    int i = 0;
    float total = 0.0, maxval = gi->quant.xrpow_max;
    for (; i + Q64_N <= upper + 1; i += Q64_N) {
        float mag[Q64_N];
        float p[Q64_N];
        Q64_V x = Q64_ABS(Q64_LOAD(gi->granule.xr+i));
        Q64_V y = Q64_SQRT(Q64_MUL(x,Q64_SQRT(x)));
        Q64_STORE(mag,x);
        Q64_STORE(p,y);
        Q64_STORE(xrpow+i,y);
        for (int j = 0; j < Q64_N; ++j) {
            total += mag[j];
            if (p[j] > maxval) maxval = p[j];
        }
    }
    for (; i <= upper; ++i) {
        float x = fabsf(gi->granule.xr[i]);
        total += x;
        xrpow[i] = sqrtf(x * sqrtf(x));
        if (xrpow[i] > maxval) maxval = xrpow[i];
    }
    *sum = total;
    gi->quant.xrpow_max = maxval;
}

/** Mid/Side transform, independent binary32 lanes. */
Q64_ATTR void
Q64_NAME(midside)(float *left, float *right, unsigned int n)
{
    unsigned int i = 0;
    Q64_V scale = Q64_SET(SQRT2 * 0.5);
    for (; i + Q64_N <= n; i += Q64_N) {
        Q64_V l = Q64_LOAD(left+i), r = Q64_LOAD(right+i);
#if Q64_TIER == 1
        Q64_V mid = _mm_add_ps(l,r);
#else
        Q64_V mid = _mm256_add_ps(l,r);
#endif
        Q64_STORE(left+i,Q64_MUL(mid,scale));
        Q64_STORE(right+i,Q64_MUL(Q64_SUB(l,r),scale));
    }
    for (; i < n; ++i) {
        float l = left[i], r = right[i];
        left[i] = (l + r) * (SQRT2 * 0.5);
        right[i] = (l - r) * (SQRT2 * 0.5);
    }
}

#if Q64_TIER == 3
/* 128-bit FMA reconstruction: two half groups, same group boundary,
 * ordered summation, and original unfused scalar tail as AVX2. */
Q64_INLINE void
Q64_NAME(noise_half)(const float *xr, const float *xr34, __m128 scale, __m128 scale34,
                     const float *boundary, const float *pow43, float *err)
{
	__m128 mag34 = _mm_mul_ps(_mm_loadu_ps(xr34),scale34);
	__m128i q = _mm_cvttps_epi32(mag34);
	int a = _mm_cvtsi128_si32(q), b = _mm_cvtsi128_si32(_mm_srli_si128(q,4));
	int c = _mm_cvtsi128_si32(_mm_srli_si128(q,8)), d = _mm_cvtsi128_si32(_mm_srli_si128(q,12));
	__m128 bounds = _mm_set_ps(boundary[d],boundary[c],boundary[b],boundary[a]);
	q = _mm_sub_epi32(q,_mm_castps_si128(_mm_cmpge_ps(mag34,bounds)));
	a = _mm_cvtsi128_si32(q); b = _mm_cvtsi128_si32(_mm_srli_si128(q,4));
	c = _mm_cvtsi128_si32(_mm_srli_si128(q,8)); d = _mm_cvtsi128_si32(_mm_srli_si128(q,12));
	__m128 p = _mm_set_ps(pow43[d],pow43[c],pow43[b],pow43[a]);
	__m128 x = _mm_andnot_ps(_mm_set1_ps(-0.0f),_mm_loadu_ps(xr));
	__m128 e = _mm_fnmadd_ps(p,scale,x);
	_mm_storeu_ps(err,_mm_mul_ps(e,e));
}
#endif

#if Q64_TIER == 3
Q64_ATTR float
Q64_NAME(noise_fma128)(const float *xr, const float *xr34, unsigned int n, float step, float step34, const float *boundary, const float *pow43, float limit)
{
	unsigned int i = 0;
	float sum = 0;
	__m128 scale = _mm_set1_ps(step), scale34 = _mm_set1_ps(step34);
	for(; i + 8 <= n; i += 8) {
		float err[8];
		Q64_NAME(noise_half)(xr+i,xr34+i,scale,scale34,boundary,pow43,err);
		Q64_NAME(noise_half)(xr+i+4,xr34+i+4,scale,scale34,boundary,pow43,err+4);
		for(int j = 0; j < 8; ++j)
			sum += err[j];
        if (sum > limit)
            return sum;
	}
	for(; i < n; ++i) {
		float e = fabsf(xr[i]) - step * pow43[q64_level_table(xr34[i] * step34, boundary)];
		sum += e * e;
	}
	return sum;
}
#endif

#if (Q64_TIER == 1)
/* Keep reconstructed levels in registers through the second lookup. */
Q64_INLINE __m128
Q64_NAME(reconstruct_fast)(Q64_V x, const float *boundary, const float *pow43)
{
	__m128i q = _mm_cvttps_epi32(x);
	int q0 = _mm_cvtsi128_si32(q);
	int q1 = _mm_cvtsi128_si32(_mm_srli_si128(q,4));
	int q2 = _mm_cvtsi128_si32(_mm_srli_si128(q,8));
	int q3 = _mm_cvtsi128_si32(_mm_srli_si128(q,12));
	__m128 b = _mm_set_ps(boundary[q3],boundary[q2],boundary[q1],boundary[q0]);
	q = _mm_sub_epi32(q,_mm_castps_si128(_mm_cmpge_ps(x,b)));
	q0 = _mm_cvtsi128_si32(q);
	q1 = _mm_cvtsi128_si32(_mm_srli_si128(q,4));
	q2 = _mm_cvtsi128_si32(_mm_srli_si128(q,8));
	q3 = _mm_cvtsi128_si32(_mm_srli_si128(q,12));
	return _mm_set_ps(pow43[q3],pow43[q2],pow43[q1],pow43[q0]);
}
#endif

#if (Q64_TIER == 1)
Q64_ATTR float
Q64_NAME(noise_fast)(const float *xr, const float *xr34, unsigned int n, float step, float step34, const float *boundary, const float *pow43, float limit)
{
	unsigned int i = 0;
	float sum = 0;
	Q64_V scale = Q64_SET(step), scale34 = Q64_SET(step34);

	for(; i + Q64_N <= n; i += Q64_N) {
		float err[Q64_N];
		Q64_V x = Q64_ABS(Q64_LOAD(xr+i));
		Q64_V p = Q64_NAME(reconstruct_fast)(Q64_MUL(Q64_LOAD(xr34+i),scale34),boundary,pow43);
		Q64_V e = Q64_SUB(x,Q64_MUL(p,scale));
		Q64_STORE(err,Q64_MUL(e,e));
		for(int j = 0; j < Q64_N; ++j)
			sum += err[j];
        if (sum > limit)
            return sum;
	}
	for(; i < n; ++i) {
		float e = fabsf(xr[i]) - step * pow43[q64_level_table(xr34[i] * step34, boundary)];
		sum += e * e;
	}
	return sum;
}
#endif

/** VBR noise calculation using the selected reconstruction levels.
 * AVX2/FMA3 explicitly fuses reconstruction multiply/subtract. */
Q64_INLINE float
Q64_NAME(noise_impl)(const float *xr, const float *xr34, unsigned int n, float step, float step34, const float *boundary, const float *pow43, float limit)
{
    unsigned int i = 0;
    float sum = 0;
    Q64_V scale = Q64_SET(step), scale34 = Q64_SET(step34);
    for (; i + Q64_N <= n; i += Q64_N) {
        float err[Q64_N];
        Q64_V p, x = Q64_ABS(Q64_LOAD(xr+i)), e;
#if Q64_TIER == 3
        __m256i levels = Q64_NAME(levelreg)(Q64_MUL(Q64_LOAD(xr34+i),scale34),boundary);
		p = Q64_NAME(table8)(pow43,levels);
        e = _mm256_fnmadd_ps(p,scale,x);
#else
        int levels[Q64_N];
        float values[Q64_N];
        Q64_NAME(levelvec)(Q64_MUL(Q64_LOAD(xr34+i),scale34),levels,boundary);
        for(int j = 0; j < Q64_N; ++j) values[j] = pow43[levels[j]];
        p = Q64_LOAD(values);
        e = Q64_SUB(x,Q64_MUL(p,scale));
#endif
        Q64_STORE(err,Q64_MUL(e,e));
        for (int j = 0; j < Q64_N; ++j) sum += err[j];
        if (sum > limit)
            return sum;
    }
    for (; i < n; ++i) {
        float e = fabsf(xr[i]) - step * pow43[q64_level_table(xr34[i] * step34, boundary)];
        sum += e * e;
    }
    return sum;
}


/** Complete reconstruction noise, with the original ordered reduction. */
Q64_ATTR float
Q64_NAME(noise)(const float *xr, const float *xr34, unsigned int n, float step, float step34, const float *boundary, const float *pow43, float limit)
{
	return Q64_NAME(noise_impl)(xr, xr34, n, step, step34, boundary, pow43, limit);
}

#if Q64_TIER == 2
/** Four independent interior tonality indices. The sums and denominator
 * are evaluated in the original sample precision; the division is binary64.
 * Return the first remaining partition for the scalar edge/tail code. */
Q64_ATTR int
Q64_NAME(mask_index)(const float *peak, const float *mean, const int *lines, unsigned char *idx, int n)
{
    int b = 1;
    for (; b + 4 < n; b += 4) {
        __m128i count = _mm_add_epi32(_mm_loadu_si128((const __m128i *)(const void *)(lines + b - 1)),
                                      _mm_loadu_si128((const __m128i *)(const void *)(lines + b)));
        count = _mm_add_epi32(count, _mm_loadu_si128((const __m128i *)(const void *)(lines + b + 1)));
        count = _mm_sub_epi32(count, _mm_set1_epi32(1));
        __m256d a, m, denominator;
        __m128 const af = _mm_add_ps(_mm_add_ps(_mm_loadu_ps(mean + b - 1), _mm_loadu_ps(mean + b)), _mm_loadu_ps(mean + b + 1));
        __m128 const mf = _mm_max_ps(_mm_max_ps(_mm_loadu_ps(peak + b - 1), _mm_loadu_ps(peak + b)), _mm_loadu_ps(peak + b + 1));
        a = _mm256_cvtps_pd(af);
        m = _mm256_cvtps_pd(mf);
        denominator = _mm256_cvtps_pd(_mm_mul_ps(af, _mm_cvtepi32_ps(count)));
        __m256d const positive = _mm256_cmp_pd(a, _mm256_setzero_pd(), _CMP_GT_OQ);
        __m256d const numerator = _mm256_mul_pd(_mm256_set1_pd(20.0),
                                    _mm256_sub_pd(_mm256_mul_pd(m, _mm256_set1_pd(3.0)), a));
        denominator = _mm256_blendv_pd(_mm256_set1_pd(1.0), denominator, positive);
        __m256d const result = _mm256_and_pd(_mm256_div_pd(numerator, denominator), positive);
        int q[4];
        _mm_storeu_si128((__m128i *)(void *)q, _mm_cvttps_epi32(_mm256_cvtpd_ps(result)));
        for (int j = 0; j < 4; ++j)
            idx[b + j] = (unsigned char)Min(q[j], 8);
    }
    return b;
}
#endif

/** Float32 radix-4 Hartley rotations, vectorized across adjacent offsets.
 * The trigonometric recurrence and arithmetic order match the scalar FHT.
 * The opposite half of each butterfly is loaded/stored in reverse order.
 */
Q64_ATTR void
Q64_NAME(fht)(float *fz, int n, const float rotation[4][FHT_ROTATIONS])
{
    int k4 = 4, offset = 0;
    float *fi, *gi;
    const float *fn = fz + (n << 1);
    n <<= 1;
    do {
        int i = 1, k1 = k4, k2 = k4 << 1, k3 = k2 + k1, kx = k1 >> 1;
        k4 = k2 << 1;
        fht_pass_head(fz, fn, k1, k2, k3, k4, kx);
        for (; i + Q64_N <= kx; i += Q64_N) {
            int const j = offset + i - 1;
            Q64_V vc1 = Q64_LOAD(rotation[0] + j), vs1 = Q64_LOAD(rotation[1] + j);
            Q64_V vc2 = Q64_LOAD(rotation[2] + j), vs2 = Q64_LOAD(rotation[3] + j);
            for (fi = fz + i, gi = fz + k1 - i - (Q64_N - 1);
                 fi < fn; fi += k4, gi += k4) {
                Q64_V a, b, f0, f1, f2, f3, g0, g1, g2, g3;
                Q64_V u = Q64_LOAD(fi+k1), v = Q64_REVERSE(Q64_LOAD(gi+k1));
                b = Q64_SUB(Q64_MUL(vs2,u),Q64_MUL(vc2,v));
                a = Q64_ADD(Q64_MUL(vc2,u),Q64_MUL(vs2,v));
                u = Q64_LOAD(fi); v = Q64_REVERSE(Q64_LOAD(gi));
                f1 = Q64_SUB(u,a); f0 = Q64_ADD(u,a);
                g1 = Q64_SUB(v,b); g0 = Q64_ADD(v,b);
                u = Q64_LOAD(fi+k3); v = Q64_REVERSE(Q64_LOAD(gi+k3));
                b = Q64_SUB(Q64_MUL(vs2,u),Q64_MUL(vc2,v));
                a = Q64_ADD(Q64_MUL(vc2,u),Q64_MUL(vs2,v));
                u = Q64_LOAD(fi+k2); v = Q64_REVERSE(Q64_LOAD(gi+k2));
                f3 = Q64_SUB(u,a); f2 = Q64_ADD(u,a);
                g3 = Q64_SUB(v,b); g2 = Q64_ADD(v,b);
                b = Q64_SUB(Q64_MUL(vs1,f2),Q64_MUL(vc1,g3));
                a = Q64_ADD(Q64_MUL(vc1,f2),Q64_MUL(vs1,g3));
                Q64_STORE(fi+k2,Q64_SUB(f0,a)); Q64_STORE(fi,Q64_ADD(f0,a));
                Q64_STORE(gi+k3,Q64_REVERSE(Q64_SUB(g1,b)));
                Q64_STORE(gi+k1,Q64_REVERSE(Q64_ADD(g1,b)));
                b = Q64_SUB(Q64_MUL(vc1,g2),Q64_MUL(vs1,f3));
                a = Q64_ADD(Q64_MUL(vs1,g2),Q64_MUL(vc1,f3));
                Q64_STORE(gi+k2,Q64_REVERSE(Q64_SUB(g0,a)));
                Q64_STORE(gi,Q64_REVERSE(Q64_ADD(g0,a)));
                Q64_STORE(fi+k3,Q64_SUB(f1,b)); Q64_STORE(fi+k1,Q64_ADD(f1,b));
            }
        }
        for (; i < kx; ++i) {
            int const j = offset + i - 1;
            float const c1 = rotation[0][j], s1 = rotation[1][j];
            float const c2 = rotation[2][j], s2 = rotation[3][j];
            fi = fz + i;
            gi = fz + k1 - i;
            do {
                LAME_FLOAT   a, b, g0, f0, f1, g1, f2, g2, f3, g3;
                b = s2 * fi[k1] - c2 * gi[k1];
                a = c2 * fi[k1] + s2 * gi[k1];
                f1 = fi[0] - a;
                f0 = fi[0] + a;
                g1 = gi[0] - b;
                g0 = gi[0] + b;
                b = s2 * fi[k3] - c2 * gi[k3];
                a = c2 * fi[k3] + s2 * gi[k3];
                f3 = fi[k2] - a;
                f2 = fi[k2] + a;
                g3 = gi[k2] - b;
                g2 = gi[k2] + b;
                b = s1 * f2 - c1 * g3;
                a = c1 * f2 + s1 * g3;
                fi[k2] = f0 - a;
                fi[0] = f0 + a;
                gi[k3] = g1 - b;
                gi[k1] = g1 + b;
                b = c1 * g2 - s1 * f3;
                a = s1 * g2 + c1 * f3;
                gi[k2] = g0 - a;
                gi[0] = g0 + a;
                fi[k3] = f1 - b;
                fi[k1] = f1 + b;
                gi += k4;
                fi += k4;
            } while (fi < fn);
        }
        offset += kx - 1;
    } while (k4 < n);
}


/** Eight independent alias-reduction butterflies between adjacent MDCT bands. */
Q64_ATTR void
Q64_NAME(alias)(float *mdct, const float *ca, const float *cs)
{
    for (int k = 0; k < 8; k += Q64_N) {
        float *prev = mdct - k - Q64_N;
        Q64_V x = Q64_LOAD(mdct+k), y = Q64_REVERSE(Q64_LOAD(prev));
        Q64_V a = Q64_LOAD(ca+k), s = Q64_LOAD(cs+k);
        Q64_V bu = Q64_ADD(Q64_MUL(x,a),Q64_MUL(y,s));
        Q64_V bd = Q64_SUB(Q64_MUL(x,s),Q64_MUL(y,a));
        Q64_STORE(prev,Q64_REVERSE(bu));
        Q64_STORE(mdct+k,bd);
    }
}

/** Polyphase analysis window, first 15 independent pairs. Vector lanes
 * correspond to neighboring offsets; ordered per-lane sums are unchanged.
 * The center pair and the dependent cosine butterflies stay scalar.
 */
#define LAME_WINDOW_KERNEL_NAME Q64_NAME(window)
#define LAME_WINDOW_KERNEL_PACKED 0
#include "polyphase_window_float32.inc"
#undef LAME_WINDOW_KERNEL_NAME
#undef LAME_WINDOW_KERNEL_PACKED
#define LAME_WINDOW_KERNEL_NAME Q64_NAME(window_packed)
#define LAME_WINDOW_KERNEL_PACKED 1
#include "polyphase_window_float32.inc"
#undef LAME_WINDOW_KERNEL_NAME
#undef LAME_WINDOW_KERNEL_PACKED



#if (Q64_TIER != 3)
Q64_ATTR void
Q64_NAME(attack)(const float *x, const float *coef, float *y)
{
	for(int i = 0; i < SAMPLES_PER_GRANULE; i += Q64_N) {
		Q64_V s1 = Q64_LOAD(x+i+10), s2 = Q64_SET(0);
		for(int j = 0; j < 9; j += 2) {
			s1 = Q64_ADD(s1,Q64_MUL(Q64_SET(coef[j]),Q64_ADD(Q64_LOAD(x+i+j),Q64_LOAD(x+i+21-j))));
			s2 = Q64_ADD(s2,Q64_MUL(Q64_SET(coef[j+1]),Q64_ADD(Q64_LOAD(x+i+j+1),Q64_LOAD(x+i+20-j))));
		}
		Q64_STORE(y+i,Q64_ADD(s1,s2));
	}
}
#endif

#undef Q64_INLINE
#undef Q64_NAME
#undef Q64_N
#undef Q64_V
#undef Q64_LOAD
#undef Q64_STORE
#undef Q64_SET
#undef Q64_MUL
#undef Q64_SUB
#undef Q64_ADD
#undef Q64_REVERSE
#undef Q64_SQRT
#undef Q64_ABS
#undef Q64_CMP
#undef Q64_MASK
#undef Q64_TRUNC
#undef Q64_ATTR
#undef Q64_ATTR_STRING
