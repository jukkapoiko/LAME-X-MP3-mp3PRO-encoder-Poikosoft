/*
 LAME-X | LAME extended MP3 encoder 
 Modified by Jukka Poikolainen / Poikosoft / https://www.poikosoft.com
 mp3PRO Copyright(c) Jukka Poikolainen & Poikosoft
*/
/* Native mp3PRO encoder development interface. LGPL-2.0-or-later.
 * Private static-library API; not part of the upstream LAME ABI. */
#ifndef LAME_MP3PRO_ENCODER_H
#define LAME_MP3PRO_ENCODER_H

#include <stddef.h>
#include <stdint.h>
#include "lame.h"

#ifdef __cplusplus
extern "C" {
#endif

/* One complete, byte-aligned SBR segment for the indicated audio frame.
 * Return its length (normal short segment, 4-256 bytes), or a negative
 * value on failure. The caller owns context. Failure is fatal to the session. */
typedef int (*lame_mp3pro_packet_provider)(void *context, int frame_number,
                                           uint8_t *packet, size_t capacity);

/* Attach after lame_init_params and before encoding. MPEG-2 Layer III,
 * no free format, full-rate input at twice the core rate.
 * reserve_bytes is included in the requested total MPEG bitrate.
 * External packet providers remain CBR-only, with no reservoir or tag.
 * Internal streams may use VBRI/VBRX metadata; variable-rate streams have
 * no inter-frame reservoir. No flush_nogap or init_bitstream
 * after attachment. */
int lame_mp3pro_attach(lame_t lame, int reserve_bytes,
                       lame_mp3pro_packet_provider provider, void *context);

struct mp3pro_encoder;

/* Scalar Float64 envelope and patch-aware tonal analyzer, mono or stereo.
 * Input sample rate is 32000, 44100 or 48000 Hz. All memory, including
 * frame scratch, is allocated here. Distinct instances may run concurrently;
 * calls on a single instance must be serialized by the caller. */
struct mp3pro_encoder *mp3pro_encoder_open(int rate, int channels);
/* Internal stream constructor selects a crossover preset by nominal bitrate. */
struct mp3pro_encoder *mp3pro_encoder_open_bitrate(int rate, int channels, int kbps);
struct mp3pro_encoder *mp3pro_encoder_open_lc(int rate, int kbps);
int mp3pro_encoder_set_lc_mode(struct mp3pro_encoder *enc, int mode);
/* Complete independent LC-Stereo packet for the silent VBRI info frame. */
int mp3pro_encoder_lc_info_packet(const struct mp3pro_encoder *enc, uint8_t *packet, size_t capacity);
/* Private dispatch; tier 0/1/2/3 = Scalar/SSE2/AVX/AVX2+FMA3.
 * Caller has already checked CPU and OS support. */
void mp3pro_encoder_set_simd(struct mp3pro_encoder *enc, int tier);
void mp3pro_encoder_close(struct mp3pro_encoder *enc);
void mp3pro_encoder_set_variable_quality(struct mp3pro_encoder *enc, int enabled);
int mp3pro_encoder_crossover(const struct mp3pro_encoder *enc);
/* Adaptive envelope search, enabled by default in v4. Disabling selects
 * the single-envelope analysis path, without changing the transport reservation.
 * Returns 0 on success, -1 for invalid arguments. */
int mp3pro_encoder_enable_adaptive(struct mp3pro_encoder *enc, int enable);

/* Analyze exactly 1152 interleaved, normalized Float64 samples per channel.
 * Output self-contained 1, 2 or 4-envelope FIXFIX or nonoverlapping VARFIX
 * grids with independent channel selection, intra-frame differentials and
 * optional native wave coding with lookahead.
 * Returns packet bytes or -1. Failed calls leave analysis history unchanged. */
/* The streaming path also supplies six following QMF slots (384 samples).
 * They are analyzed without advancing the committed analysis history. */
int mp3pro_encoder_frame_lookahead(struct mp3pro_encoder *enc, const double *pcm,
                                   const double *future, uint8_t *packet, size_t capacity);

int mp3pro_encoder_frame(struct mp3pro_encoder *enc, const double *pcm,
                         uint8_t *packet, size_t capacity);

#ifdef __cplusplus
}
#endif
#endif
