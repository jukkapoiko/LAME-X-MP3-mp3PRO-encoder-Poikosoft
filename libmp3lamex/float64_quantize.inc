/** Quantize a run, including odd-length VBR tails. */
void
q64_quantize_table(unsigned int n, LAME_FLOAT step, const LAME_FLOAT *xr, int *ix, vector_impl_t impl, const LAME_FLOAT *boundary)
{
#if defined(LAME_F64_X86)
    if (n >= 8 && impl == VECTOR_IMPL_AVX2) { q64_quant_avx2(n, step, xr, ix, boundary); return; }
	if(n >= 8 && impl == VECTOR_IMPL_AVX) { q64_quant_sse2(n, step, xr, ix, boundary); return; }
    if (n >= 4 && impl == VECTOR_IMPL_SSE2) { q64_quant_sse2(n, step, xr, ix, boundary); return; }
#else
    (void)impl;
#endif
    for (unsigned int i = 0; i < n; ++i) ix[i] = q64_level_table(xr[i] * step, boundary);
}

/* Dispatch uses the instance-selected kernel and size threshold. */
void
simd_quantize_table(unsigned int n, LAME_FLOAT step, const LAME_FLOAT *xr, int *ix, vector_impl_t impl, const quantizer_tables_t *tables)
{
	if(!tables->simd.initialized) {
		q64_quantize_table(n, step, xr, ix, impl, tables->q64_boundary);
		return;
	}
	if(tables->simd.quantize && n >= tables->simd.quantize_min) {
		tables->simd.quantize(n, step, xr, ix, tables->q64_boundary);
		return;
	}
	for(unsigned int i = 0; i < n; ++i)
		ix[i] = q64_level_table(xr[i] * step, tables->q64_boundary);
}

/** Evaluate the same quantizer used to write the bitstream. */
LAME_FLOAT
q64_noise_table(const LAME_FLOAT *xr, const LAME_FLOAT *xr34, unsigned int n, LAME_FLOAT step, LAME_FLOAT step34, vector_impl_t impl, const quantizer_tables_t *tables, LAME_FLOAT limit)
{
    LAME_FLOAT sum = 0.0;
#if defined(LAME_F64_X86)
    if(tables->simd.initialized && tables->simd.noise && n >= tables->simd.noise_min)
        return tables->simd.noise(xr, xr34, n, step, step34, tables->q64_boundary, tables->pow43, limit);
    if(tables->simd.initialized == 2) goto scalar_noise;
    if (n >= 8 && impl == VECTOR_IMPL_AVX2) return q64_noise_avx2(xr, xr34, n, step, step34, tables->q64_boundary, tables->pow43, limit);
	if(n >= 8 && impl == VECTOR_IMPL_AVX) return q64_noise_sse2(xr, xr34, n, step, step34, tables->q64_boundary, tables->pow43, limit);
    if (n >= 4 && impl == VECTOR_IMPL_SSE2) return q64_noise_sse2(xr, xr34, n, step, step34, tables->q64_boundary, tables->pow43, limit);
#else
    (void)impl;
#endif
#if defined(LAME_F64_X86)
scalar_noise:
#endif
    for (unsigned int i = 0; i < n; ++i) {
        LAME_FLOAT e = fabs(xr[i]) - step * tables->pow43[q64_level_table(xr34[i] * step34, tables->q64_boundary)];
        sum += e * e;
        if ((i & 7u) == 7u && sum > limit)
            return sum;
    }
    return sum;
}

#if defined(LAME_F64_X86) && !defined(_MSC_VER)
#define Q64_TIER 1
#if LAME_USE_FLOAT32
#include "float32_vector.inc"
#else
#include "float64_vector.inc"
#endif
#include "resampler_vector.inc"
#undef Q64_TIER
#define Q64_TIER 2
#if LAME_USE_FLOAT32
#include "float32_vector.inc"
#else
#include "float64_vector.inc"
#endif
#include "resampler_vector.inc"
#undef Q64_TIER
#define Q64_TIER 3
#if LAME_USE_FLOAT32
#include "float32_vector.inc"
#else
#include "float64_vector.inc"
#endif
#include "resampler_vector.inc"
#undef Q64_TIER
#endif
