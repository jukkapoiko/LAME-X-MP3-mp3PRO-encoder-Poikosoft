/* Internal per-instance SIMD dispatch. Include after vector_impl_t. */
#ifndef LAME_SIMD_DISPATCH_H
#define LAME_SIMD_DISPATCH_H

typedef struct {
	vector_impl_t fft;
	vector_impl_t spectral_power;
	vector_impl_t huffman;
	vector_impl_t mid_side;
	vector_impl_t polyphase;
	vector_impl_t alias_reduction;
	vector_impl_t transient_fir;
	int packed_polyphase;
	lame_src_dot_t src_dot;
#if LAME_ENABLE_MP3PRO
	pro_halfband8_t pro_halfband8;
#endif
	void (*window_head)(const LAME_FLOAT *, const LAME_FLOAT *, LAME_FLOAT *);
	void (*alias)(LAME_FLOAT *, const LAME_FLOAT *, const LAME_FLOAT *);
	void (*midside)(LAME_FLOAT *, LAME_FLOAT *, unsigned int);
} simd_dispatch_t;

typedef struct {
	void (*quantize)(unsigned int, LAME_FLOAT, const LAME_FLOAT *, int *, const LAME_FLOAT *);
	LAME_FLOAT (*noise)(const LAME_FLOAT *, const LAME_FLOAT *, unsigned int, LAME_FLOAT, LAME_FLOAT, const LAME_FLOAT *, const LAME_FLOAT *, LAME_FLOAT);
	unsigned int quantize_min;
	unsigned int noise_min;
	int initialized;
} simd_quantizer_dispatch_t;

struct lame_internal_flags;
void simd_dispatch_init(struct lame_internal_flags *gfc, int mp3pro);
#endif
