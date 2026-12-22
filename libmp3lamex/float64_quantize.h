/* Float64 quantizer and dispatch, internal only. */
#ifndef LAME_FLOAT64_QUANTIZE_H
#define LAME_FLOAT64_QUANTIZE_H
static inline int q64_level_table(LAME_FLOAT x, const LAME_FLOAT *boundary)
{
    int q = (int)x;
    return q + (x >= boundary[q]);
}
void q64_quantize_table(unsigned int n, LAME_FLOAT step, const LAME_FLOAT *xr, int *ix,
                        vector_impl_t impl, const LAME_FLOAT *boundary);
void simd_quantize_table(unsigned int n, LAME_FLOAT step, const LAME_FLOAT *xr, int *ix,
                        vector_impl_t impl, const quantizer_tables_t *tables);
LAME_FLOAT q64_noise_table(const LAME_FLOAT *xr, const LAME_FLOAT *xr34, unsigned int n,
                       LAME_FLOAT step, LAME_FLOAT step34, vector_impl_t impl, const quantizer_tables_t *tables, LAME_FLOAT limit);
#if defined(LAME_F64_X86)
int q64_mask_index_avx(const LAME_FLOAT *, const LAME_FLOAT *, const int *, unsigned char *, int);
void q64_attack_sse2(const LAME_FLOAT *, const LAME_FLOAT *, LAME_FLOAT *);
void q64_attack_avx(const LAME_FLOAT *, const LAME_FLOAT *, LAME_FLOAT *);
#define Q64_DECLARE(name) \
void q64_quant_##name(unsigned int n, LAME_FLOAT step, const LAME_FLOAT *xr, int *ix, const LAME_FLOAT *boundary); \
LAME_FLOAT q64_noise_##name(const LAME_FLOAT *xr, const LAME_FLOAT *xr34, unsigned int n, LAME_FLOAT step, LAME_FLOAT step34, const LAME_FLOAT *boundary, const LAME_FLOAT *pow43, LAME_FLOAT limit); \
void q64_power_##name(gr_info *gi, LAME_FLOAT *xrpow, int upper, LAME_FLOAT *sum); \
void q64_midside_##name(LAME_FLOAT *left, LAME_FLOAT *right, unsigned int n); \
void q64_fht_##name(LAME_FLOAT *fz, int n, const LAME_FLOAT rotation[4][FHT_ROTATIONS]); \
void q64_alias_##name(LAME_FLOAT *mdct, const LAME_FLOAT *ca, const LAME_FLOAT *cs); \
void q64_window_packed_##name(const LAME_FLOAT *x1, const LAME_FLOAT *wp, LAME_FLOAT *a); \
void q64_window_##name(const LAME_FLOAT *x1, const LAME_FLOAT *wp, LAME_FLOAT *a)
Q64_DECLARE(sse2);
Q64_DECLARE(avx);
Q64_DECLARE(avx2);
#if LAME_USE_FLOAT32
LAME_FLOAT q64_noise_fast_sse2(const LAME_FLOAT *, const LAME_FLOAT *, unsigned int, LAME_FLOAT, LAME_FLOAT, const LAME_FLOAT *, const LAME_FLOAT *, LAME_FLOAT);
LAME_FLOAT q64_noise_fma128_avx2(const LAME_FLOAT *, const LAME_FLOAT *, unsigned int, LAME_FLOAT, LAME_FLOAT, const LAME_FLOAT *, const LAME_FLOAT *, LAME_FLOAT);
#endif
#undef Q64_DECLARE
#endif
#endif
