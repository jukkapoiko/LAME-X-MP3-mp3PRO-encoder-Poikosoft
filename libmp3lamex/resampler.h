/* Internal regular MP3 sample-rate converter. */
#ifndef LAMEX_RESAMPLER_H
#define LAMEX_RESAMPLER_H
typedef struct lame_src_state lame_src_state;
typedef sample_t (*lame_src_dot_t)(const sample_t *, const sample_t *, int);
typedef void (*lame_src_dot_stereo_t)(const sample_t *, const sample_t *, const sample_t *, int, sample_t *, sample_t *);
lame_src_state *lame_src_create(int, int, int, double, lame_src_dot_t);
void lame_src_destroy(lame_src_state *);
int lame_src_process(lame_src_state *, sample_t *const [2], const sample_t *const [2], int, int, int *);
int lame_src_pending(const lame_src_state *);
int lame_src_history(const lame_src_state *);
sample_t lame_src_dot_scalar(const sample_t *, const sample_t *, int);
#if LAME_ENABLE_MP3PRO
typedef void (*pro_halfband8_t)(const sample_t *, const double *, sample_t *);
#endif
#if defined(LAME_F64_X86)
sample_t lame_src_dot_sse2(const sample_t *, const sample_t *, int);
sample_t lame_src_dot_avx(const sample_t *, const sample_t *, int);
sample_t lame_src_dot_avx2(const sample_t *, const sample_t *, int);
#if LAME_ENABLE_MP3PRO
void pro_halfband8_avx(const sample_t *, const double *, sample_t *);
#endif
#if defined(_M_X64) || defined(__x86_64__)
void lame_src_dot_stereo_sse2(const sample_t *, const sample_t *, const sample_t *, int, sample_t *, sample_t *);
void lame_src_dot_stereo_avx(const sample_t *, const sample_t *, const sample_t *, int, sample_t *, sample_t *);
void lame_src_dot_stereo_avx2(const sample_t *, const sample_t *, const sample_t *, int, sample_t *, sample_t *);
#endif
#endif
#endif
