/* LAME-X: per-encoder SIMD policy. No mutable global state. */
#ifdef HAVE_CONFIG_H
#include <config.h>
#endif
#include "lame.h"
#include "machine.h"
#include "encoder.h"
#include "util.h"
#include "float64_quantize.h"
#include "vector/lame_intrin.h"

/* Regular MP3 kernel profiles: each row is one kernel family.
 * Columns represent the CPU/OS-validated available tier; individual cells
 * may select a narrower implementation. Selectors map to typed functions.
 * mp3PRO and nonstandard configurations use the fallback dispatch policy.
 */
#if defined(LAME_F64_X86)
#define LAME_TABLE_DISPATCH 1
#else
#define LAME_TABLE_DISPATCH 0
#endif

#if LAME_TABLE_DISPATCH
/* Function family selectors: ordinary names resolve to the matching
 * q64_<family>_<isa> function. FAST_SSE2 and FMA128 are noise-only.
 * SCALAR means the existing scalar implementation at the call site.
 * PACKED_* selects exact packed Huffman code-length counting. */
enum { K_SCALAR = VECTOR_IMPL_NONE, K_SSE2 = VECTOR_IMPL_SSE2,
       K_AVX = VECTOR_IMPL_AVX, K_AVX2 = VECTOR_IMPL_AVX2, K_FAST_SSE2, K_FMA128,
       K_PACKED_SCALAR, K_PACKED_SSE2, K_PACKED_AVX2 };
typedef struct {
    unsigned char src[4], fft[4], power[4], huffman[4], midside[4];
    unsigned char window[4], alias[4], attack[4];
    unsigned char quantize[4], noise[4], noise_mpeg2[4];
    unsigned char quant_min[4], noise_min[4];
    unsigned char packed_window[4];
} mp3_simd_profile;

#if LAME_USE_FLOAT32
/* Float32 CBR */
static const mp3_simd_profile f32_cbr = {
    /* Kernel family        Scalar             SSE2               AVX                AVX2/FMA3 */
    /* src             */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX2 },
    /* fft             */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX2 },
    /* power           */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX2 },
    /* huffman         */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_SSE2 },
    /* midside         */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX },
    /* window          */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_SSE2 },
    /* alias           */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX2 },
    /* attack          */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX },
    /* quantize        */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_AVX2 },
    /* noise           */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_AVX2 },
    /* noise_mpeg2     */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_AVX2 },
    /* quant_min       */ { 0,                 4,                 8,                 8 },
    /* noise_min       */ { 0,                 4,                 8,                 8 },
    /* packed_window   */ { 0,                 1,                 1,                 1 },
};

/* Float32 ABR */
static const mp3_simd_profile f32_abr = {
    /* Kernel family        Scalar             SSE2               AVX                AVX2/FMA3 */
    /* src             */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX2 },
    /* fft             */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX2 },
    /* power           */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX2 },
    /* huffman         */ { K_PACKED_SCALAR,   K_SSE2,            K_SSE2,            K_SSE2 },
    /* midside         */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX },
    /* window          */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_SSE2 },
    /* alias           */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX2 },
    /* attack          */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX },
    /* quantize        */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_AVX2 },
    /* noise           */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_AVX2 },
    /* noise_mpeg2     */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_AVX2 },
    /* quant_min       */ { 0,                 4,                 8,                 8 },
    /* noise_min       */ { 0,                 4,                 8,                 8 },
    /* packed_window   */ { 0,                 1,                 1,                 1 },
};

/* Float32 VBR */
static const mp3_simd_profile f32_vbr = {
    /* Kernel family        Scalar             SSE2               AVX                AVX2/FMA3 */
    /* src             */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX2 },
    /* fft             */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX2 },
    /* power           */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX2 },
    /* huffman         */ { K_PACKED_SCALAR,   K_PACKED_SSE2,     K_SSE2,            K_SSE2 },
    /* midside         */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX },
    /* window          */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_SSE2 },
    /* alias           */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX2 },
    /* attack          */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX },
    /* quantize        */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_SSE2 },
    /* noise           */ { K_SCALAR,          K_FAST_SSE2,       K_FAST_SSE2,       K_AVX2 },
    /* noise_mpeg2     */ { K_SCALAR,          K_FAST_SSE2,       K_FAST_SSE2,       K_FMA128 },
    /* quant_min       */ { 0,                 4,                 8,                 8 },
    /* noise_min       */ { 0,                 4,                 8,                 8 },
    /* packed_window   */ { 0,                 1,                 1,                 1 },
};

#else
/* Float64 CBR */
static const mp3_simd_profile f64_cbr = {
    /* Kernel family        Scalar             SSE2               AVX                AVX2/FMA3 */
    /* src             */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX2 },
    /* fft             */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX2 },
    /* power           */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX2 },
    /* huffman         */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_AVX2 },
    /* midside         */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX2 },
    /* window          */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_SSE2 },
    /* alias           */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_SSE2 },
    /* attack          */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX },
    /* quantize        */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_AVX2 },
    /* noise           */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_AVX2 },
    /* noise_mpeg2     */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_AVX2 },
    /* quant_min       */ { 0,                 4,                 8,                 8 },
    /* noise_min       */ { 0,                 4,                 8,                 8 },
    /* packed_window   */ { 0,                 1,                 1,                 1 },
};

/* Float64 ABR */
static const mp3_simd_profile f64_abr = {
    /* Kernel family        Scalar             SSE2               AVX                AVX2/FMA3 */
    /* src             */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX2 },
    /* fft             */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX2 },
    /* power           */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX2 },
    /* huffman         */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_AVX2 },
    /* midside         */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX2 },
    /* window          */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_SSE2 },
    /* alias           */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_SSE2 },
    /* attack          */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX },
    /* quantize        */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_AVX2 },
    /* noise           */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_AVX2 },
    /* noise_mpeg2     */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_AVX2 },
    /* quant_min       */ { 0,                 4,                 8,                 8 },
    /* noise_min       */ { 0,                 4,                 8,                 8 },
    /* packed_window   */ { 0,                 1,                 1,                 1 },
};

/* Float64 VBR */
static const mp3_simd_profile f64_vbr = {
    /* Kernel family        Scalar             SSE2               AVX                AVX2/FMA3 */
    /* src             */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX2 },
    /* fft             */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX2 },
    /* power           */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX2 },
    /* huffman         */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_PACKED_AVX2 },
    /* midside         */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX2 },
    /* window          */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_SSE2 },
    /* alias           */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_SSE2 },
    /* attack          */ { K_SCALAR,          K_SSE2,            K_AVX,             K_AVX },
    /* quantize        */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_AVX2 },
    /* noise           */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_AVX2 },
    /* noise_mpeg2     */ { K_SCALAR,          K_SSE2,            K_SSE2,            K_AVX2 },
    /* quant_min       */ { 0,                 4,                 8,                 8 },
    /* noise_min       */ { 0,                 4,                 8,                 8 },
    /* packed_window   */ { 0,                 1,                 1,                 1 },
};

#endif

/* Clamp a manually edited selector to the validated CPU tier. Invalid
 * selectors fall back to scalar rather than executing an unsupported ISA. */
static unsigned int profile_kernel(unsigned int k, unsigned int tier, int noise)
{
#if LAME_USE_FLOAT32
    if (noise && k == K_FAST_SSE2) return tier >= K_SSE2 ? k : K_SCALAR;
    if (noise && k == K_FMA128) return tier >= K_AVX2 ? k : K_SCALAR;
#else
    (void)noise;
#endif
    return k <= tier && k <= K_AVX2 ? k : K_SCALAR;
}

/* Resolve one immutable profile into the existing instance-local pointers. */
static void simd_dispatch_profile(lame_internal_flags *gfc, unsigned int tier)
{
    simd_dispatch_t *s = &gfc->simd;
    simd_quantizer_dispatch_t *q = &gfc->qtables.simd;
    const mp3_simd_profile *p;
    unsigned int k;
#if LAME_USE_FLOAT32
    p = gfc->cfg.vbr == vbr_abr ? &f32_abr : gfc->cfg.vbr == vbr_off ? &f32_cbr : &f32_vbr;
#else
    p = gfc->cfg.vbr == vbr_abr ? &f64_abr : gfc->cfg.vbr == vbr_off ? &f64_cbr : &f64_vbr;
#endif
    memset(s, 0, sizeof(*s));
    memset(q, 0, sizeof(*q));
    q->initialized = 2; /* profile controls the noise kernel and scalar cutoff */
    gfc->fft_fht = NULL;
    gfc->init_xrpow_core = NULL;
    gfc->choose_table = NULL;
    gfc->psy_hpf = NULL;
    gfc->psy_mask_index = NULL;
#define PICK(field) profile_kernel(p->field[tier], tier, 0)
#define BIND(target, choice, family) \
    switch (choice) { \
    case K_SSE2: target = q64_##family##_sse2; break; \
    case K_AVX: target = q64_##family##_avx; break; \
    case K_AVX2: target = q64_##family##_avx2; break; \
    default: break; }
    s->fft = (vector_impl_t)PICK(fft);
    s->spectral_power = (vector_impl_t)PICK(power);
    s->huffman = (vector_impl_t)PICK(huffman);
    s->mid_side = (vector_impl_t)PICK(midside);
    s->polyphase = (vector_impl_t)PICK(window);
    s->alias_reduction = (vector_impl_t)PICK(alias);
    s->transient_fir = (vector_impl_t)PICK(attack);
    s->packed_polyphase = p->packed_window[tier] != 0 && s->polyphase != VECTOR_IMPL_NONE;
    s->src_dot = lame_src_dot_scalar;
    switch (PICK(src)) {
    case K_SSE2: s->src_dot = lame_src_dot_sse2; break;
    case K_AVX: s->src_dot = lame_src_dot_avx; break;
    case K_AVX2: s->src_dot = lame_src_dot_avx2; break;
    default: break;
    }
    BIND(gfc->fft_fht, s->fft, fht)
    BIND(gfc->init_xrpow_core, s->spectral_power, power)
#if LAME_HUFFMAN_SSE2
    if (s->huffman >= VECTOR_IMPL_SSE2) gfc->choose_table = simd_huffman_sse2;
#endif
#if LAME_HUFFMAN_AVX2
    if (s->huffman >= VECTOR_IMPL_AVX2) gfc->choose_table = simd_huffman_avx2;
#endif
    /* Explicit packed Huffman variants still obey the validated CPU tier. */
    k = p->huffman[tier];
    if (k == K_PACKED_SCALAR) gfc->choose_table = simd_huffman_packed_scalar;
#if LAME_HUFFMAN_SSE2
    else if (k == K_PACKED_SSE2 && tier >= K_SSE2) {
        gfc->choose_table = simd_huffman_packed_sse2;
        s->huffman = VECTOR_IMPL_SSE2;
    }
#endif
#if LAME_HUFFMAN_AVX2
    else if (k == K_PACKED_AVX2 && tier >= K_AVX2) {
        gfc->choose_table = simd_huffman_packed_avx2;
        s->huffman = VECTOR_IMPL_AVX2;
    }
#endif
    if (s->transient_fir == VECTOR_IMPL_SSE2) gfc->psy_hpf = q64_attack_sse2;
    else if (s->transient_fir >= VECTOR_IMPL_AVX) gfc->psy_hpf = q64_attack_avx;
    if (tier >= VECTOR_IMPL_AVX)
        gfc->psy_mask_index = q64_mask_index_avx;
    if (s->packed_polyphase) { BIND(s->window_head, s->polyphase, window_packed) }
    else { BIND(s->window_head, s->polyphase, window) }
    BIND(s->alias, s->alias_reduction, alias)
    BIND(s->midside, s->mid_side, midside)
    BIND(q->quantize, PICK(quantize), quant)
    q->quantize_min = p->quant_min[tier];
    q->noise_min = p->noise_min[tier];
    k = profile_kernel((gfc->cfg.version == 1 ? p->noise : p->noise_mpeg2)[tier], tier, 1);
    BIND(q->noise, k, noise)
#if LAME_USE_FLOAT32
    if (k == K_FAST_SSE2) q->noise = q64_noise_fast_sse2;
    else if (k == K_FMA128) q->noise = q64_noise_fma128_avx2;
#endif
    /* An explicit scalar noise selection must not fall through to the
     * old tier-based vector path in q64_noise_table. */
    if (!q->noise) q->noise_min = 0;
#undef BIND
#undef PICK
}
#endif

static void
simd_dispatch_fallback(lame_internal_flags *gfc, int mp3pro)
{
    simd_dispatch_t *s = &gfc->simd;
    simd_quantizer_dispatch_t *q = &gfc->qtables.simd;
    vector_impl_t tier = vector_implementation(gfc);
    int vbr = gfc->cfg.vbr == vbr_mtrh || gfc->cfg.vbr == vbr_mt;
    memset(s, 0, sizeof(*s));
    memset(q, 0, sizeof(*q));
    q->initialized = 1;
    s->src_dot = lame_src_dot_scalar;
#if defined(LAME_F64_X86)
    if (!mp3pro) {
        switch (tier) {
        case VECTOR_IMPL_SSE2: s->src_dot = lame_src_dot_sse2; break;
        case VECTOR_IMPL_AVX: s->src_dot = lame_src_dot_avx; break;
        case VECTOR_IMPL_AVX2: s->src_dot = lame_src_dot_avx2; break;
        default: break;
        }
    }
#endif
#if LAME_ENABLE_MP3PRO && defined(LAME_F64_X86)
    if (mp3pro && tier >= VECTOR_IMPL_AVX)
        s->pro_halfband8 = pro_halfband8_avx;
#endif
    gfc->fft_fht = NULL;
    gfc->init_xrpow_core = NULL;
    gfc->choose_table = NULL;
    gfc->psy_hpf = NULL;
    gfc->psy_mask_index = NULL;
    s->fft = s->spectral_power = s->huffman = s->mid_side = s->polyphase = s->alias_reduction = tier;
    s->transient_fir = VECTOR_IMPL_NONE;
#if defined(LAME_TARGET_X86)
    /* Use packed windows for regular MP3; mp3PRO has its own policy. */
    if (!mp3pro && tier >= VECTOR_IMPL_SSE2) {
        s->packed_polyphase = 1;
        if (tier >= VECTOR_IMPL_AVX) s->polyphase = VECTOR_IMPL_SSE2;
#if LAME_USE_FLOAT32
        if (tier == VECTOR_IMPL_AVX2) {
            s->mid_side = VECTOR_IMPL_AVX;
            s->huffman = VECTOR_IMPL_SSE2;
        }
#else
        if (tier >= VECTOR_IMPL_AVX) s->alias_reduction = VECTOR_IMPL_SSE2;
#endif
        /* SIMD transient FIR for regular MP3. */
        s->transient_fir = tier;
    } else if (mp3pro && !LAME_USE_FLOAT32 && tier >= VECTOR_IMPL_AVX) {
        s->polyphase = VECTOR_IMPL_SSE2;
        s->alias_reduction = VECTOR_IMPL_SSE2;
    }
#if LAME_HUFFMAN_SSE2
    if (s->huffman >= VECTOR_IMPL_SSE2) gfc->choose_table = simd_huffman_sse2;
#endif
#if LAME_HUFFMAN_AVX2
    if (s->huffman >= VECTOR_IMPL_AVX2) gfc->choose_table = simd_huffman_avx2;
#endif
#if defined(LAME_F64_X86)
    switch (s->fft) {
    case VECTOR_IMPL_SSE2: gfc->fft_fht = q64_fht_sse2; break;
    case VECTOR_IMPL_AVX: gfc->fft_fht = q64_fht_avx; break;
    case VECTOR_IMPL_AVX2: gfc->fft_fht = q64_fht_avx2; break;
    default: break;
    }
    switch (s->spectral_power) {
    case VECTOR_IMPL_SSE2: gfc->init_xrpow_core = q64_power_sse2; break;
    case VECTOR_IMPL_AVX: gfc->init_xrpow_core = q64_power_avx; break;
    case VECTOR_IMPL_AVX2: gfc->init_xrpow_core = q64_power_avx2; break;
    default: break;
    }
    if (s->transient_fir == VECTOR_IMPL_SSE2) gfc->psy_hpf = q64_attack_sse2;
    else if (s->transient_fir >= VECTOR_IMPL_AVX) gfc->psy_hpf = q64_attack_avx;
    if (tier >= VECTOR_IMPL_AVX)
        gfc->psy_mask_index = q64_mask_index_avx;
#define SELECT_KERNEL(field,selected,kernel) \
    switch (selected) { \
    case VECTOR_IMPL_SSE2: s->field = q64_##kernel##_sse2; break; \
    case VECTOR_IMPL_AVX: s->field = q64_##kernel##_avx; break; \
    case VECTOR_IMPL_AVX2: s->field = q64_##kernel##_avx2; break; \
    default: break; }
    if (s->packed_polyphase) { SELECT_KERNEL(window_head,s->polyphase,window_packed) }
    else { SELECT_KERNEL(window_head,s->polyphase,window) }
    SELECT_KERNEL(alias,s->alias_reduction,alias)
    SELECT_KERNEL(midside,s->mid_side,midside)
#undef SELECT_KERNEL
    /* Preserve scalar cutoff and fused-vs-unfused arithmetic. */
    switch (tier) {
    case VECTOR_IMPL_SSE2:
        q->quantize = q64_quant_sse2; q->noise = q64_noise_sse2;
        q->quantize_min = q->noise_min = 4;
        break;
    case VECTOR_IMPL_AVX:
        q->quantize = q64_quant_sse2;
        q->noise = q64_noise_sse2;
        q->quantize_min = q->noise_min = 8;
        break;
    case VECTOR_IMPL_AVX2:
        q->quantize = q64_quant_avx2;
        q->noise = q64_noise_avx2;
        q->quantize_min = q->noise_min = 8;
#if LAME_USE_FLOAT32
        if (!mp3pro && vbr) {
            q->quantize = q64_quant_sse2;
            q->noise = q64_noise_fma128_avx2;
        }
#endif
        break;
    default: break;
    }
#if LAME_USE_FLOAT32
    /* Use the exact SSE2 VBR reconstruction kernel for regular Float32 MP3. */
    if (!mp3pro && vbr && (tier == VECTOR_IMPL_SSE2 || tier == VECTOR_IMPL_AVX) && q->noise == q64_noise_sse2)
        q->noise = q64_noise_fast_sse2;
#endif

#endif
#endif
    /* MPEG-1 Float32 VBR uses the fused AVX2 reconstruction with
     * eight-sample groups and ordered sums. */
#if LAME_USE_FLOAT32 && defined(LAME_F64_X86)
    if (!mp3pro && vbr && gfc->cfg.version == 1 && tier == VECTOR_IMPL_AVX2 &&
       q->noise == q64_noise_fma128_avx2)
        q->noise = q64_noise_avx2;
#endif
    (void)mp3pro;
    (void)vbr;
}

/* Automatic CPU/OS selection is still performed by vector_implementation. */
void
simd_dispatch_init(lame_internal_flags *gfc, int mp3pro)
{
#if LAME_TABLE_DISPATCH
    vector_impl_t tier = vector_implementation(gfc);
    if (!mp3pro && (unsigned int)tier <= VECTOR_IMPL_AVX2) {
        simd_dispatch_profile(gfc, (unsigned int)tier);
        return;
    }
#endif
    simd_dispatch_fallback(gfc, mp3pro);
}
