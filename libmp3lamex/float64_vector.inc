/* Included per tier. MSVC: dedicated translation unit and /arch setting.
 * GCC/Clang: per-function CPU target attributes. */
#include <immintrin.h>
#include "fft_pvt.h"
#if Q64_TIER == 1
#define Q64_NAME(x) q64_##x##_sse2
#define Q64_N 2
#define Q64_V __m128d
#define Q64_LOAD _mm_loadu_pd
#define Q64_STORE _mm_storeu_pd
#define Q64_SET _mm_set1_pd
#define Q64_MUL _mm_mul_pd
#define Q64_SUB _mm_sub_pd
#define Q64_ADD _mm_add_pd
#define Q64_REVERSE(v) _mm_shuffle_pd(v,v,1)
#define Q64_SQRT _mm_sqrt_pd
#define Q64_ABS(v) _mm_andnot_pd(_mm_set1_pd(-0.0), v)
#define Q64_CMP(a,b) _mm_cmpge_pd(a,b)
#define Q64_MASK _mm_movemask_pd
#define Q64_TRUNC _mm_cvttpd_epi32
#define Q64_ATTR_STRING "sse2"
#else
#if Q64_TIER == 2
#define Q64_NAME(x) q64_##x##_avx
#define Q64_ATTR_STRING "avx"
#else
#define Q64_NAME(x) q64_##x##_avx2
#define Q64_ATTR_STRING "avx2,fma"
#endif
#define Q64_N 4
#define Q64_V __m256d
#define Q64_LOAD _mm256_loadu_pd
#define Q64_STORE _mm256_storeu_pd
#define Q64_SET _mm256_set1_pd
#define Q64_MUL _mm256_mul_pd
#define Q64_SUB _mm256_sub_pd
#define Q64_ADD _mm256_add_pd
#define Q64_REVERSE(v) _mm256_permute_pd(_mm256_permute2f128_pd(v,v,1),5)
#define Q64_SQRT _mm256_sqrt_pd
#define Q64_ABS(v) _mm256_andnot_pd(_mm256_set1_pd(-0.0), v)
#define Q64_CMP(a,b) _mm256_cmp_pd(a,b,_CMP_GE_OQ)
#define Q64_MASK _mm256_movemask_pd
#define Q64_TRUNC _mm256_cvttpd_epi32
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
Q64_NAME(levelvec)(Q64_V x, int *q, const double *boundary)
{
#if (Q64_TIER == 1)
	__m128i qi = _mm_cvttpd_epi32(x);
	int q0 = _mm_cvtsi128_si32(qi);
	int q1 = _mm_cvtsi128_si32(_mm_srli_si128(qi,4));
	__m128d bounds = _mm_set_pd(boundary[q1],boundary[q0]);
	__m128i cmp = _mm_castpd_si128(_mm_cmpge_pd(x,bounds));
	qi = _mm_sub_epi32(qi,_mm_shuffle_epi32(cmp,_MM_SHUFFLE(2,0,2,0)));
	_mm_storel_epi64((__m128i *)(void *)q,qi);
#else
    Q64_V b;
    int mask;
    _mm_storeu_si128((__m128i *)(void *)q,Q64_TRUNC(x));
#if Q64_TIER == 3
    b = _mm256_set_pd(boundary[q[3]], boundary[q[2]],
                      boundary[q[1]], boundary[q[0]]);
#else
    double bounds[Q64_N];
    for (int j = 0; j < Q64_N; ++j) bounds[j] = boundary[q[j]];
    b = Q64_LOAD(bounds);
#endif
    mask = Q64_MASK(Q64_CMP(x,b));
    for (int j = 0; j < Q64_N; ++j) q[j] += (mask >> j) & 1;
#endif
}

#if (Q64_TIER == 3)
/* Four table entries fit in one YMM register. Permute paired 32-bit
 * halves, preserving each binary64 value bit for bit. Other groups
 * use the same indexed scalar loads as the reference. */
Q64_INLINE __m256d
Q64_NAME(table4)(const double *table, __m128i q)
{
	if(_mm_testz_si128(q,_mm_set1_epi32(~3))) {
		__m256i idx = _mm256_castsi128_si256(_mm_unpacklo_epi32(q,q));
		idx = _mm256_inserti128_si256(idx,_mm_unpackhi_epi32(q,q),1);
		idx = _mm256_add_epi32(_mm256_slli_epi32(idx,1),_mm256_setr_epi32(0,1,0,1,0,1,0,1));
		return _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(_mm256_loadu_pd(table)),idx));
	}
	return _mm256_set_pd(table[_mm_extract_epi32(q,3)],table[_mm_extract_epi32(q,2)],
		table[_mm_extract_epi32(q,1)],table[_mm_cvtsi128_si32(q)]);
}
/** Keep four integer levels in a register from conversion through lookup and
 * rounding; use scalar indexed loads rather than a gather or temporary array. */
Q64_INLINE __m128i
Q64_NAME(levelreg)(__m256d x, const double *boundary)
{
    __m128i q = _mm256_cvttpd_epi32(x);
	__m256d b = Q64_NAME(table4)(boundary,q);
    __m256d c = _mm256_cmp_pd(x,b,_CMP_GE_OQ);
    __m128i lo = _mm_castpd_si128(_mm256_castpd256_pd128(c));
    __m128i hi = _mm_castpd_si128(_mm256_extractf128_pd(c,1));
    lo = _mm_shuffle_epi32(lo,_MM_SHUFFLE(2,0,2,0));
    hi = _mm_shuffle_epi32(hi,_MM_SHUFFLE(2,0,2,0));
    return _mm_sub_epi32(q,_mm_unpacklo_epi64(lo,hi));
}
#endif

/** Select nearest reconstruction levels, using Float64 comparisons. */
Q64_ATTR void
Q64_NAME(quant)(unsigned int n, double step, const double *xr, int *ix, const double *boundary)
{
    unsigned int i = 0;
    Q64_V scale = Q64_SET(step);
    for (; i + Q64_N <= n; i += Q64_N) {
#if (Q64_TIER == 3)
        __m128i q = Q64_NAME(levelreg)(Q64_MUL(Q64_LOAD(xr+i),scale), boundary);
        _mm_storeu_si128((__m128i *)(void *)(ix+i),q);
#else
        int q[4];
        Q64_NAME(levelvec)(Q64_MUL(Q64_LOAD(xr+i),scale),q, boundary);
        for (int j = 0; j < Q64_N; ++j) ix[i+j] = q[j];
#endif
    }
    for (; i < n; ++i) ix[i] = q64_level_table(xr[i] * step, boundary);
}

/** Calculate |MDCT|^(3/4) in SIMD; ordered scalar sum/max. */
Q64_ATTR void
Q64_NAME(power)(gr_info *gi, double *xrpow, int upper, double *sum)
{
    int i = 0;
    double total = 0.0, maxval = gi->quant.xrpow_max;
    for (; i + Q64_N <= upper + 1; i += Q64_N) {
        double mag[Q64_N];
        double p[Q64_N];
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
        double x = fabs(gi->granule.xr[i]);
        total += x;
        xrpow[i] = sqrt(x * sqrt(x));
        if (xrpow[i] > maxval) maxval = xrpow[i];
    }
    *sum = total;
    gi->quant.xrpow_max = maxval;
}

/** Mid/Side transform, independent binary64 lanes. */
Q64_ATTR void
Q64_NAME(midside)(double *left, double *right, unsigned int n)
{
    unsigned int i = 0;
    Q64_V scale = Q64_SET(SQRT2 * 0.5);
    for (; i + Q64_N <= n; i += Q64_N) {
        Q64_V l = Q64_LOAD(left+i), r = Q64_LOAD(right+i);
#if Q64_TIER == 1
        Q64_V mid = _mm_add_pd(l,r);
#else
        Q64_V mid = _mm256_add_pd(l,r);
#endif
        Q64_STORE(left+i,Q64_MUL(mid,scale));
        Q64_STORE(right+i,Q64_MUL(Q64_SUB(l,r),scale));
    }
    for (; i < n; ++i) {
        double l = left[i], r = right[i];
        left[i] = (l + r) * (SQRT2 * 0.5);
        right[i] = (l - r) * (SQRT2 * 0.5);
    }
}


/** VBR noise calculation using the selected reconstruction levels.
 * AVX2/FMA3 explicitly fuses reconstruction multiply/subtract. */
Q64_INLINE double
Q64_NAME(noise_impl)(const double *xr, const double *xr34, unsigned int n, double step, double step34, const double *boundary, const double *pow43, double limit)
{
    unsigned int i = 0;
    double sum = 0;
    Q64_V scale = Q64_SET(step), scale34 = Q64_SET(step34);
    for (; i + Q64_N <= n; i += Q64_N) {
        double err[Q64_N];
        Q64_V p, x = Q64_ABS(Q64_LOAD(xr+i)), e;
#if (Q64_TIER == 3)
        __m128i levels = Q64_NAME(levelreg)(Q64_MUL(Q64_LOAD(xr34+i),scale34), boundary);
		p = Q64_NAME(table4)(pow43,levels);
        e = _mm256_fnmadd_pd(p,scale,x);
#else
        int levels[4];
        Q64_NAME(levelvec)(Q64_MUL(Q64_LOAD(xr34+i),scale34),levels, boundary);
#if Q64_TIER == 3
        p = _mm256_set_pd(pow43[levels[3]], pow43[levels[2]],
                          pow43[levels[1]], pow43[levels[0]]);
        e = _mm256_fnmadd_pd(p,scale,x);
#else
        double values[Q64_N];
        for (int j = 0; j < Q64_N; ++j) values[j] = pow43[levels[j]];
        p = Q64_LOAD(values);
        e = Q64_SUB(x,Q64_MUL(p,scale));
#endif
#endif
        Q64_STORE(err,Q64_MUL(e,e));
        for (int j = 0; j < Q64_N; ++j) sum += err[j];
        if (sum > limit)
            return sum;
    }
    for (; i < n; ++i) {
        double e = fabs(xr[i]) - step * pow43[q64_level_table(xr34[i] * step34, boundary)];
        sum += e * e;
    }
    return sum;
}


/** Complete reconstruction noise, with the original ordered reduction. */
Q64_ATTR double
Q64_NAME(noise)(const double *xr, const double *xr34, unsigned int n, double step, double step34, const double *boundary, const double *pow43, double limit)
{
	return Q64_NAME(noise_impl)(xr, xr34, n, step, step34, boundary, pow43, limit);
}

#if Q64_TIER == 2
/** Four independent interior tonality indices. The sums and denominator
 * are evaluated in the original sample precision; the division is binary64.
 * Return the first remaining partition for the scalar edge/tail code. */
Q64_ATTR int
Q64_NAME(mask_index)(const double *peak, const double *mean, const int *lines, unsigned char *idx, int n)
{
    int b = 1;
    for (; b + 4 < n; b += 4) {
        __m128i count = _mm_add_epi32(_mm_loadu_si128((const __m128i *)(const void *)(lines + b - 1)),
                                      _mm_loadu_si128((const __m128i *)(const void *)(lines + b)));
        count = _mm_add_epi32(count, _mm_loadu_si128((const __m128i *)(const void *)(lines + b + 1)));
        count = _mm_sub_epi32(count, _mm_set1_epi32(1));
        __m256d a, m, denominator;
        a = _mm256_add_pd(_mm256_add_pd(_mm256_loadu_pd(mean + b - 1), _mm256_loadu_pd(mean + b)), _mm256_loadu_pd(mean + b + 1));
        m = _mm256_max_pd(_mm256_max_pd(_mm256_loadu_pd(peak + b - 1), _mm256_loadu_pd(peak + b)), _mm256_loadu_pd(peak + b + 1));
        denominator = _mm256_mul_pd(a, _mm256_cvtepi32_pd(count));
        __m256d const positive = _mm256_cmp_pd(a, _mm256_setzero_pd(), _CMP_GT_OQ);
        __m256d const numerator = _mm256_mul_pd(_mm256_set1_pd(20.0),
                                    _mm256_sub_pd(_mm256_mul_pd(m, _mm256_set1_pd(3.0)), a));
        denominator = _mm256_blendv_pd(_mm256_set1_pd(1.0), denominator, positive);
        __m256d const result = _mm256_and_pd(_mm256_div_pd(numerator, denominator), positive);
        int q[4];
        _mm_storeu_si128((__m128i *)(void *)q, _mm256_cvttpd_epi32(result));
        for (int j = 0; j < 4; ++j)
            idx[b + j] = (unsigned char)Min(q[j], 8);
    }
    return b;
}
#endif

/** Float64 radix-4 Hartley rotations, vectorized across adjacent offsets.
 * The trigonometric recurrence and arithmetic order match the scalar FHT.
 * The opposite half of each butterfly is loaded/stored in reverse order.
 */
Q64_ATTR void
Q64_NAME(fht)(double *fz, int n, const double rotation[4][FHT_ROTATIONS])
{
    int k4 = 4, offset = 0;
    double *fi, *gi;
    const double *fn = fz + (n << 1);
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
            double const c1 = rotation[0][j], s1 = rotation[1][j];
            double const c2 = rotation[2][j], s2 = rotation[3][j];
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
Q64_NAME(alias)(double *mdct, const double *ca, const double *cs)
{
    for (int k = 0; k < 8; k += Q64_N) {
        double *prev = mdct - k - Q64_N;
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
#include "polyphase_window_float64.inc"
#undef LAME_WINDOW_KERNEL_NAME
#undef LAME_WINDOW_KERNEL_PACKED
#define LAME_WINDOW_KERNEL_NAME Q64_NAME(window_packed)
#define LAME_WINDOW_KERNEL_PACKED 1
#include "polyphase_window_float64.inc"
#undef LAME_WINDOW_KERNEL_NAME
#undef LAME_WINDOW_KERNEL_PACKED



#if (Q64_TIER != 3)
Q64_ATTR void
Q64_NAME(attack)(const double *x, const double *coef, double *y)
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
