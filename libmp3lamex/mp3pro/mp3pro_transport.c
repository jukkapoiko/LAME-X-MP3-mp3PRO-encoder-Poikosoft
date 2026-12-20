/*
 LAME-X | LAME extended MP3 encoder 
 Modified by Jukka Poikolainen / Poikosoft / https://www.poikosoft.com
 mp3PRO Copyright(c) Jukka Poikolainen & Poikosoft
*/
/* Native mp3PRO encoder transport. LGPL-2.0-or-later. */
#ifdef HAVE_CONFIG_H
#include <config.h>
#endif
#include "lame.h"
#if LAME_ENABLE_MP3PRO
#include "../machine.h"
#include "../encoder.h"
#include "../util.h"
#include "../lame_global_flags.h"
#include "../bitstream.h"
#include "../tables.h"
#include "mp3pro_encoder.h"
#include <stdlib.h>


int lame_mp3pro_attach(lame_t lame, int reserve_bytes,
                       lame_mp3pro_packet_provider provider, void *context) {
    lame_internal_flags *gfc;
    int available;

    if (!lame || !is_lame_global_flags_valid(lame) || !provider)
        return -1;
    gfc = lame->internal_flags;
    if (!gfc || !is_lame_internal_flags_valid(gfc) || gfc->ov_enc.frame_number ||
        gfc->sv_enc.mf_size != ENCDELAY - MDCTDELAY ||
        gfc->sv_enc.mf_samples_to_encode != ENCDELAY + POSTDELAY ||
        gfc->mp3pro_provider || gfc->cfg.version != 0 || gfc->cfg.mode_gr != 1 ||
        (gfc->cfg.vbr != vbr_off && !gfc->mp3pro_stream) || (!gfc->cfg.disable_reservoir && !gfc->mp3pro_stream) || gfc->cfg.free_format ||
        gfc->cfg.samplerate_in != 2 * gfc->cfg.samplerate_out ||
        gfc->cfg.samplerate_out < 16000 || (gfc->cfg.channels_in != gfc->cfg.channels_out &&
         !(gfc->mp3pro_stream && lame->mp3pro_lc_stereo && gfc->cfg.channels_in == 2 && gfc->cfg.channels_out == 1)) ||
        (gfc->cfg.write_lame_tag && !gfc->mp3pro_stream) || reserve_bytes < 4 || reserve_bytes > 256)
        return -1;
    if(gfc->cfg.vbr == vbr_off)
        available = getframebits(gfc) / 8 - gfc->cfg.sideinfo_len - 1;
    else
        available = 72000 * lame_get_VBR_max_bitrate_kbps(lame) / gfc->cfg.samplerate_out - gfc->cfg.sideinfo_len - 1;
    /* Keep a nonzero budget for the Layer III core even in the shortest frame. */
    if (reserve_bytes > available - gfc->cfg.channels_out * 8)
        return -1;
    gfc->mp3pro_reserve_bytes = reserve_bytes;
    gfc->mp3pro_context = context;
    gfc->mp3pro_provider = provider;
    return 0;
}

/* Timeline calibrated against the locked v23 renderer:
 * core delay = 1105 core samples; reconstruction adds 962 full-rate samples.
 * The full-rate analysis/synthesis impulse peak is delayed by 577 samples.
 * LAME tag fields are in core samples and the decoder adds 529 before doubling. */
enum {
    PCM_HISTORY = 8192,
    FRAME_SAMPLES = 1152,
    RECONSTRUCTION_DELAY = 3172,
    QMF_PAIR_DELAY = 577,
    /* Envelope placement: one full-rate QMF slot later than the
     * impulse-peak mapping reduces measured pre-attack leakage. The
     * core/decoded PCM delay and gapless sample counts are unchanged. */
    ENVELOPE_OFFSET = 64,
    ANALYSIS_OFFSET = RECONSTRUCTION_DELAY - QMF_PAIR_DELAY + ENVELOPE_OFFSET,
    TAG_DELAY = RECONSTRUCTION_DELAY / 2 - 529
};

struct mp3pro_stream {
    struct mp3pro_encoder *encoder;
    int channels, lc_stereo, packet_frame, packet_size, max_reserve;
    int lc_rate;
    uint8_t packet[256];
    /* MPEG-2 mono side info ends at 15 with MPEG CRC, VBRI starts at 36. */
    uint8_t lc_info_packet[21];
    int lc_info_size;
    int64_t consumed, original_samples;
    /* Exact cumulative carrier bytes, including the leading tag frame.
     * Downsample group endpoints in-place as the stream grows. */
    uint64_t seek_total, seek_frames;
    uint64_t seek_end[64];
    unsigned seek_interval, seek_count;
    
     /* Max legal MPEG-2 mp3PRO metadata frame: 720 bytes (160 kbps, 16 kHz).
     * (720 - 62 - 56) / 4 = 150 exact entries. Record a parallel set of
     * 65535-frame endpoints to use only when the legacy TOC no longer fits. */
    uint64_t seek_long_end[150], seek_long_next;
    unsigned seek_long_count;
    double abr_debt, abr_pe;
    double pcm[PCM_HISTORY][2];
};

/* Offline-derived LC width proxy: model the decoder's decorrelation filter
 * on the original mid, not on reconstructed PCM. No persistent filter state,
 * no extra allocations and no changes to the transmitted LC mode syntax.
 * Steady-state candidate gains intentionally omit decoder gain smoothing. */
static int lc_reconstruction_mode(const struct mp3pro_stream *s, int64_t start, int fallback)
{
    const int rate = s->lc_rate;
    const double b = rate == 32000 ? .037804723 : rate == 44100 ? .027712941 : .025517702;
    const double a = rate == 32000 ? -.92439044 : rate == 44100 ? -.94457400 : -.94896460;
    const double g = rate == 32000 ? .41165161 : rate == 44100 ? .34075928 : .34472656;
    const double a1 = rate == 32000 ? -.57443237 : rate == 44100 ? -.60690308 : -.61126709;
    const double a2 = rate == 32000 ? -.050292969 : rate == 44100 ? -.079437256 : -.065307617;
    const unsigned delay = (unsigned)(.007 * rate + .5);
    const double gain[3] = { 0.0, .4480625, .70710677 };
    double history[512] = { 0 };
    double px = 0, py = 0, ds1 = 0, ds2 = 0, sx = 0, sy = 0;
    double ee = 0, se = 0, de = 0, le = 0, he = 0, lh = 0, best = 0;
    int mode = fallback;
    unsigned idx = 0;

    /* Warm up from retained input only. Never read unfilled ring slots. */
    for(int n = -1024; n < FRAME_SAMPLES; ++n) {
        int64_t pos = start + n;
        double x = 0, side = 0;
        if(pos >= 0 && pos >= s->consumed - PCM_HISTORY && pos < s->consumed) {
            int slot = (int)(pos % PCM_HISTORY);
            x = s->pcm[slot][0];
            side = s->pcm[slot][1];
        }
        double lo = b * (x + px) - a * py;
        double h = x - lo;
        double sl = b * (side + sx) - a * sy;
        px = x; py = lo; sx = side; sy = sl;
        history[idx] = h;
        double d = g * history[(idx - delay) & 511u] - a1 * ds1 - a2 * ds2;
        ds2 = ds1; ds1 = d;
        idx = (idx + 1) & 511u;
        if(n >= 0) {
            ee += x * x;
            se += (side - sl) * (side - sl);
            de += d * d;
            le += lo * lo;
            he += h * h;
            lh += lo * h;
        }
    }
    if(!(ee > 1e-20 && de > 1e-20) || !isfinite(se + ee + de))
        return fallback;


    for(int c = 0; c < 3; ++c) {
        double w = gain[c];
        double m = sqrt(1 - w * w);
        double mid = sqrt(fmax(0.0, le + m * m * he + 2 * m * lh));
        double em = mid - sqrt(ee);
        double es = w * sqrt(de) - sqrt(se);
        double score = es * es + em * em;
        if(c == 0 || score < best) {
            best = score;
            mode = c + 1;
        }
    }
    return mode;
}

static int stream_analyze(void *context, int frame, uint8_t *packet, size_t capacity)
{
    struct mp3pro_stream *s = (struct mp3pro_stream *)context;
    double pcm[(FRAME_SAMPLES + 384) * 2];
    int64_t start = (int64_t)frame * FRAME_SAMPLES - ANALYSIS_OFFSET;
    int i = 0;
    int count = FRAME_SAMPLES + 384;
    double mid_energy = 0, side_energy = 0;

    /* Validate the available interval once, then walk contiguous ring spans.
     * Negative positions are the zero-filled pre-roll. */
    if (start < 0) {
        if (start <= -count)
            i = count;
        else
            i = (int)-start;
    }
    if (i < count && (start + i < s->consumed - PCM_HISTORY ||
                      start + count > s->consumed))
        return -1;

    /* Only the prefix precedes the real input. Every remaining sample
     * is written by the validated ring spans below. */
    if(i)
        memset(pcm, 0, (size_t)i * s->channels * sizeof(pcm[0]));

    while (i < count) {
        int slot = (int)((start + i) % PCM_HISTORY);
        int span = PCM_HISTORY - slot;

        if (span > count - i)
            span = count - i;
        if (s->channels == 2) {
            memcpy(pcm + 2 * i, s->pcm + slot, (size_t)span * sizeof(s->pcm[0]));
            i += span;
        }
        else {
            int end = i + span;

            if(s->lc_stereo) {
                int energy_end = end < FRAME_SAMPLES ? end : FRAME_SAMPLES;

                for(; i < energy_end; ++i, ++slot) {
                    double mid = s->pcm[slot][0];
                    double side = s->pcm[slot][1];

                    pcm[i] = mid;
                    mid_energy += mid * mid;
                    side_energy += side * side;
                }
            }
            /* Plain mono and LC lookahead need only the mid samples.
             * Keep the original accumulation order in the LC frame. */
            for(; i < end; ++i, ++slot)
                pcm[i] = s->pcm[slot][0];
        }
    }
    if (s->lc_stereo) {
        /* Legacy LC-Stereo is a decorrelator, not full parametric stereo.
         * Select one of its three valid width modes from frame energy. */
        int mode = side_energy < .025 * mid_energy + 1e-20 ? 1 :
                   side_energy < .20 * mid_energy ? 2 : 3;

        mode = lc_reconstruction_mode(s, start, mode);
        if (mp3pro_encoder_set_lc_mode(s->encoder, mode) != 0)
            return -1;
    }
    return mp3pro_encoder_frame_lookahead(s->encoder, pcm, pcm + FRAME_SAMPLES * s->channels, packet, capacity);
}


/* Prepare the actual ancillary packet before the core bit allocator runs.
 * The bitstream callback only copies this already committed frame. */
int mp3pro_stream_prepare_frame(lame_internal_flags *gfc)
{
    struct mp3pro_stream *s = gfc->mp3pro_stream;
    int frame = gfc->ov_enc.frame_number;
    int n;
    n = stream_analyze(s, frame, s->packet, (size_t)s->max_reserve);

    if (n < 4 || n > s->max_reserve)
        return -1;
    s->packet_frame = frame;
    s->packet_size = n;
    gfc->mp3pro_reserve_bytes = n;
    return 0;
}

static int stream_packet(void *context, int frame, uint8_t *packet, size_t capacity)
{
    struct mp3pro_stream *s = (struct mp3pro_stream *)context;

    if (s->packet_frame != frame || s->packet_size < 4 || (size_t)s->packet_size > capacity)
        return -1;
    memcpy(packet, s->packet, (size_t)s->packet_size);
    return s->packet_size;
}

/* v23i: sparse public VBR profiles, nominal total carrier rates. */
static int mp3pro_variable_profile(const lame_global_flags *gfp, int channels, int lc)
{
    static const int rates[3][10] = {
        {48,40,32,24,16,0,0,0,0,0},
        {96,80,64,56,48,40,32,24,0,0},
        {56,48,40,32,24,0,0,0,0,0}
    };
    int profile = lc ? 2 : channels - 1;
    int kbps;
    if(gfp->VBR == vbr_abr) {
        kbps = gfp->VBR_mean_bitrate_kbps;
        if(kbps < (profile == 0 ? 16 : 24) || kbps > rates[profile][0] || kbps % 4)
            return -1;
        return kbps;
    }
    if(gfp->VBR == vbr_mtrh || gfp->VBR == vbr_rh || gfp->VBR == vbr_mt) {
        if(gfp->VBR_q < 0 || gfp->VBR_q > 9 || gfp->VBR_q_frac != 0.0)
            return -1;
        kbps = rates[profile][gfp->VBR_q];
        return kbps ? kbps : -1;
    }
    return -1;
}

/* Map a validated sparse public quality to the original core preset.
 * Do not change the public VBR quality, even for LC-Stereo. */
int mp3pro_vbr_core_quality(const lame_global_flags *gfp)
{
    static const int core_q[3][8] = {
        {0, 2, 4, 6, 8, 0, 0, 0},
        {0, 2, 4, 5, 6, 7, 8, 9},
        {0, 2, 4, 6, 8, 0, 0, 0}
    };
    int profile = gfp->mp3pro_lc_stereo ? 2 : gfp->num_channels - 1;
    int q = gfp->VBR_q;

    /* Automatically selected LC uses the equivalent nominal LC V2-V4
     * for the public stereo V5-V7; the public quality itself is unchanged. */
    if(profile == 2 && !gfp->mp3pro_lc_stereo_explicit && q >= 5 && q <= 7)
        q -= 3;
    if(!gfp->internal_flags->mp3pro_stream || gfp->internal_flags->cfg.vbr != vbr_mtrh ||
       profile < 0 || profile > 2 || q < 0 || q > (profile == 1 ? 7 : 4))
        return q;
    return core_q[profile][q];
}

int mp3pro_stream_prepare(lame_global_flags *gfp)
{
    lame_internal_flags *gfc = gfp->internal_flags;
    struct mp3pro_stream *s;
    int rate = gfp->samplerate_in;
    int channels = gfp->num_channels;
    int lc = gfp->mp3pro_lc_stereo;
    int kbps = gfp->brate;
    int variable = gfp->VBR != vbr_off;

    if ((rate != 32000 && rate != 44100 && rate != 48000) ||
        (channels != 1 && channels != 2) || (lc && (channels != 2 || gfp->force_ms)) ||
        gfp->free_format || (channels == 2 && gfp->mode == MONO) ||
        gfp->mode == DUAL_CHANNEL)
        return -1;
    if(variable) {
        kbps = mp3pro_variable_profile(gfp, channels, lc);
        if(kbps < 0) return -1;
    }
    else if(!kbps)
        kbps = channels == 1 ? 32 : lc ? 48 : 64;

    
    /* Choose LC below 48 kbps unless the caller explicitly selected a mode.
     * VBR uses the nominal stereo profile, not a measured/target bitrate.
     * Forced M/S is an explicit incompatible core-mode request. */
    if(!gfp->mp3pro_lc_stereo_explicit && channels == 2 && !gfp->force_ms && kbps < 48)
        lc = 1;

    /* Only the existing CBR profiles; never round an unsupported target. */
    if(!variable) switch(kbps) {
    case 16:
        if (channels != 1) return -1;
        break;
    case 24: case 32: case 40: case 48:
    case 56: case 64: case 80: case 96:
    case 112: case 128: case 160: case 192: case 224: case 256: case 320:
        break;
    default:
        return -1;
    }
    if (lc && (channels != 2 || kbps < 24 || kbps > 56))
        return -1;

    if (!variable && kbps >= (channels == 1 ? 56 : 112)) {
        /* Native MPEG-1 CBR: no SBR allocation, no reservoir or tag override. */
        if (gfp->samplerate_out && gfp->samplerate_out != rate)
            return -1;
        gfp->samplerate_out = rate;
        gfp->brate = kbps;
        gfc->mp3pro_native_profile = 1;
        gfp->mp3pro_enabled = 0;
        return 0;
    }

    if (gfp->samplerate_out && gfp->samplerate_out != rate / 2 &&
        gfp->samplerate_out != rate)
        return -1;
    s = (struct mp3pro_stream *)calloc(1, sizeof(*s));
    if (!s)
        return -1;
    s->encoder = lc ? mp3pro_encoder_open_lc(rate, kbps) : mp3pro_encoder_open_bitrate(rate, channels, kbps);
    if (!s->encoder) {
        free(s);
        return -1;
    }
    if(lc) {
        s->lc_info_size = mp3pro_encoder_lc_info_packet(s->encoder, s->lc_info_packet, sizeof(s->lc_info_packet));
        if(s->lc_info_size < 4 || (size_t)s->lc_info_size > sizeof(s->lc_info_packet)) {
            mp3pro_encoder_close(s->encoder);
            free(s);
            return -1;
        }
    }
    mp3pro_encoder_set_variable_quality(s->encoder, variable && gfp->VBR != vbr_abr);
    s->channels = lc ? 1 : channels;
    s->lc_stereo = lc;
    s->lc_rate = rate;
    gfp->mp3pro_lc_stereo = lc;
    if (lc)
        gfp->mode = MONO;
    s->packet_frame = -1;
    s->original_samples = -1;
    s->max_reserve = s->channels == 1 ? (kbps >= 40 ? 28 : 24) :
        (kbps >= 80 ? 56 : kbps >= 64 ? 48 : kbps == 24 ? 24 : 40);
    gfc->mp3pro_stream = s;
    gfp->samplerate_out = rate / 2;
    gfp->brate = kbps;
    gfp->compression_ratio = 0;
    if(variable) {
        /* First variable-rate transport: no inter-frame core reservoir.
         * This keeps physical SBR ownership unambiguous. */
        gfp->disable_reservoir = 1;
        gfp->VBR_mean_bitrate_kbps = kbps;
        gfp->VBR_min_bitrate_kbps = 8;
        if(gfp->VBR == vbr_abr)
            gfp->VBR_max_bitrate_kbps = 160;
        else {
            int index;
            /* VBR: one legal bitrate step above the nominal profile.
             * This is a research ceiling, not an average-rate lock. */
            for(index = 1; index < 14 && bitrate_table[0][index] <= kbps; ++index) {}
            gfp->VBR_max_bitrate_kbps = bitrate_table[0][index];
        }
        gfp->VBR_hard_min = 1;
    }
    /* Retain the caller setting for the bounded reservoir experiment. */
    /* Low-rate MP3 core: prefer the comparison that minimizes the number
     * of audible-noise bands, then excess and total masking noise. Preserve
     * explicitly configured application values. */
    /* Mode 6 first minimizes excess masking noise, then worst-band and
     * aggregate noise. Respect explicit API settings and high-rate profiles. */
    if (kbps < 96 && gfp->quant_comp < 0)
        gfp->quant_comp = 6;
    if (kbps >= 96 && gfp->quant_comp < 0)
        gfp->quant_comp = 0;
    if (kbps >= 96 && gfp->quant_comp_short < 0)
        gfp->quant_comp_short = 0;
    gfp->lowpassfreq = mp3pro_encoder_crossover(s->encoder);
    return 0;
}

int mp3pro_stream_attach(lame_global_flags *gfp)
{
    struct mp3pro_stream *s = gfp->internal_flags->mp3pro_stream;

    mp3pro_encoder_set_simd(s->encoder, (int)vector_implementation(gfp->internal_flags));
    if (gfp->write_lame_tag && !gfp->internal_flags->cfg.write_lame_tag)
        return -1;
    if (lame_mp3pro_attach(gfp, s->max_reserve, stream_packet, s) != 0)
        return -1;
    if(gfp->internal_flags->cfg.vbr != vbr_off && gfp->internal_flags->cfg.write_lame_tag) {
        s->seek_interval = 1;
        s->seek_long_next = 65535;
        mp3pro_stream_record_frame(gfp->internal_flags, gfp->internal_flags->VBR_seek_table.TotalFrameSize);
    }
    gfp->internal_flags->ov_enc.encoder_delay = TAG_DELAY;
    return 0;
}

/* Choose an actual legal carrier frame before the ISO core quantizer.
 * PE supplies feed-forward demand; cumulative bytes provide feedback.
 * The SBR packet is already generated, so even the smallest frame must
 * have enough room for both the packet and a nonzero core budget. */
int mp3pro_abr_select_frame(lame_internal_flags *gfc)
{
    const SessionConfig_t *cfg = &gfc->cfg;
    struct mp3pro_stream *s = gfc->mp3pro_stream;
    double nominal = 72000.0 * cfg->vbr_avg_bitrate_kbps / cfg->samplerate_out;
    double pe = gfc->sv_enc.pefirbuf[18] / cfg->channels_out;
    double wanted, complexity, best = 1e30;
    int i, pad, selected = 0, selected_pad = 0, selected_bytes = 0;
    int minimum = cfg->sideinfo_len + gfc->mp3pro_reserve_bytes + 8 * cfg->channels_out;

    if(!(pe >= 0.0 && pe < 1e9)) pe = 700.0;
    if(s->abr_pe == 0.0) s->abr_pe = pe > 1.0 ? pe : 1.0;
    complexity = (pe - s->abr_pe) / (s->abr_pe + 1.0);
    if(complexity < -0.75) complexity = -0.75;
    if(complexity > 1.0) complexity = 1.0;
    wanted = nominal * (1.0 + 0.35 * complexity) + s->abr_debt / 4.0;
    s->abr_pe = s->abr_pe * 0.95 + pe * 0.05;

    for(i = cfg->vbr_min_bitrate_index; i <= cfg->vbr_max_bitrate_index; ++i) {
        int base = 72000 * bitrate_table[0][i] / cfg->samplerate_out;
        for(pad = 0; pad <= 1; ++pad) {
            int bytes = base + pad;
            double distance = bytes > wanted ? bytes - wanted : wanted - bytes;
            if(bytes < minimum || distance >= best) continue;
            best = distance;
            selected = i;
            selected_pad = pad;
            selected_bytes = bytes;
        }
    }
    if(!selected) return -1;
    gfc->ov_enc.bitrate_index = selected;
    gfc->ov_enc.padding = selected_pad;
    s->abr_debt += nominal - selected_bytes;
    if(s->abr_debt > 16.0 * nominal) s->abr_debt = 16.0 * nominal;
    if(s->abr_debt < -16.0 * nominal) s->abr_debt = -16.0 * nominal;
    return 0;
}

void mp3pro_stream_record_frame(lame_internal_flags *gfc, unsigned bytes)
{
    struct mp3pro_stream *s = gfc->mp3pro_stream;
    unsigned i;
    if(!s || !s->seek_long_next) return;
    s->seek_total += bytes;
    ++s->seek_frames;
    if(s->seek_frames == s->seek_long_next) {
        if(s->seek_long_count == sizeof(s->seek_long_end) / sizeof(s->seek_long_end[0])) {
            s->seek_long_next = 0;
            s->seek_interval = 0;
            return;
        }
        s->seek_long_end[s->seek_long_count++] = s->seek_total;
        s->seek_long_next += 65535;
    }
    if(!s->seek_interval || s->seek_frames % s->seek_interval) return;
    if(s->seek_count == 64) {
        if(s->seek_interval >= 32768) {
            s->seek_interval = 0; /* switch to the exact long-stream TOC */
            return;
        }
        for(i = 0; i < 32; ++i) s->seek_end[i] = s->seek_end[2*i+1];
        s->seek_count = 32;
        s->seek_interval *= 2;
        if(s->seek_frames % s->seek_interval) return;
    }
    s->seek_end[s->seek_count++] = s->seek_total;
}

int mp3pro_stream_seek_info(const lame_internal_flags *gfc, uint64_t frames, uint64_t total, unsigned max_entries, unsigned *interval)
{
    const struct mp3pro_stream *s = gfc->mp3pro_stream;
    uint64_t count;
    if(!s || !frames || s->seek_frames != frames || s->seek_total != total)
        return -1;

    /* Preserve all previously representable VBRI/VBRX frames byte for byte. */
    if(s->seek_interval) {
        count = (frames + s->seek_interval - 1) / s->seek_interval;
        if(count <= max_entries && count <= (uint64_t)s->seek_count + 1) {
            *interval = s->seek_interval;
            return (int)count;
        }
    }

    /* The decoder requires scale=1, width=4 and exact total bytes.
     * A 65536-frame group would overflow the VBRI v1 interval field. */
    count = (frames + 65534) / 65535;
    if(!s->seek_long_next || count > max_entries ||
        count > sizeof(s->seek_long_end) / sizeof(s->seek_long_end[0]) ||
        frames / 65535 > s->seek_long_count)
        return -1;
    *interval = 65535;
    return (int)count;
}

uint64_t mp3pro_stream_seek_end(const lame_internal_flags *gfc, unsigned interval, unsigned index)
{
    const struct mp3pro_stream *s = gfc->mp3pro_stream;
    if(interval == 65535)
        return index < s->seek_long_count ? s->seek_long_end[index] : s->seek_total;
    return index < s->seek_count ? s->seek_end[index] : s->seek_total;
}

void mp3pro_stream_feed(lame_internal_flags *gfc, const double *left,
                        const double *right, int count)
{
    struct mp3pro_stream *s = gfc->mp3pro_stream;
    int i;

    for (i = 0; i < count; ++i) {
        int slot = (int)(s->consumed % PCM_HISTORY);

        s->pcm[slot][0] = left[i];
        if (s->channels == 2 || s->lc_stereo)
            s->pcm[slot][1] = right[i];
        ++s->consumed;
    }
}

/* Record the real input length before LAME feeds zero padding. Ensure all
 * reconstructed samples exist physically, including the QMF synthesis tail. */
int mp3pro_stream_flush_plan(lame_internal_flags *gfc, int frames_left)
{
    struct mp3pro_stream *s = gfc->mp3pro_stream;
    int64_t core_samples, target, remaining;

    s->original_samples = s->consumed;
    core_samples = s->original_samples / 2 + (s->original_samples & 1);
    target = (core_samples + RECONSTRUCTION_DELAY / 2 + 575) / 576;
    remaining = target - gfc->ov_enc.frame_number;
    if (remaining > frames_left) {
        if (remaining > 16)
            return -1;
        frames_left = (int)remaining;
    }
    return frames_left;
}

/* The v23 enhanced timeline uses a single pair of core-rate LAME fields.
 * An odd number of full-rate input samples necessarily rounds up by one.
 * Legacy MP3 players interpret the same fields on the core-only timeline. */
int mp3pro_stream_finish(lame_internal_flags *gfc)
{
    const struct mp3pro_stream *s = gfc->mp3pro_stream;
    int64_t n = s->original_samples / 2 + (s->original_samples & 1);
    int64_t padding = (int64_t)gfc->ov_enc.frame_number * 576 - TAG_DELAY - n;

    if (padding < 529 || padding > 4095)
        return -1;
    gfc->ov_enc.encoder_delay = TAG_DELAY;
    gfc->ov_enc.encoder_padding = (int)padding;
    return 0;
}

/** \internal Return the instance-local LC-Stereo info segment.
 * \param gfc  Encoder state.
 * \param size  Receives the number of segment bytes (zero for other modes).
 * \return Segment pointer, or NULL for non-LC streams.
 */
const uint8_t *mp3pro_stream_lc_info_packet(const lame_internal_flags *gfc, size_t *size) {
    const struct mp3pro_stream *s = gfc->mp3pro_stream;

    *size = s && s->lc_stereo ? (size_t)s->lc_info_size : 0;
    return *size ? s->lc_info_packet : NULL;
}

int64_t mp3pro_stream_original_samples(lame_internal_flags const *gfc)
{
    return gfc->mp3pro_stream->original_samples;
}

void mp3pro_stream_close(lame_internal_flags *gfc)
{
    struct mp3pro_stream *s = gfc->mp3pro_stream;

    gfc->mp3pro_native_profile = 0;
    if (s) {
        mp3pro_encoder_close(s->encoder);
        free(s);
        gfc->mp3pro_stream = NULL;
        gfc->mp3pro_provider = NULL;
        gfc->mp3pro_context = NULL;
        gfc->mp3pro_reserve_bytes = 0;
    }
}
#endif /* LAME_ENABLE_MP3PRO */
