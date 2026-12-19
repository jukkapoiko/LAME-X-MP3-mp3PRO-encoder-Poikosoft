#include <stddef.h>
/*
 *	MP3 quantization
 *
 *	Copyright (c) 1999-2000 Mark Taylor
 *	Copyright (c) 2000-2012 Robert Hegemann
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Library General Public
 * License as published by the Free Software Foundation; either
 * version 2 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.	 See the GNU
 * Library General Public License for more details.
 *
 * You should have received a copy of the GNU Library General Public
 * License along with this library; if not, write to the
 * Free Software Foundation, Inc., 59 Temple Place - Suite 330,
 * Boston, MA 02111-1307, USA.
 */
 
 /*
 LAME-X | LAME extended MP3 encoder 
 Modified by Jukka Poikolainen / Poikosoft / https://www.poikosoft.com
 Modifications Copyright(c) Jukka Poikolainen & Poikosoft
*/

/* $Id$ */

#ifdef HAVE_CONFIG_H
#  include <config.h>
#endif


#include "lame.h"
#include "machine.h"
#include "encoder.h"
#include "util.h"
#include "vbrquantize.h"
#include "quantize_pvt.h"
#include "float64_quantize.h"
#include "vector/lame_intrin.h"






struct algo_s;
typedef struct algo_s algo_t;

typedef void (*alloc_sf_f) (const algo_t *, const int *, const int *, int);

struct algo_s {
    alloc_sf_f alloc;
    const LAME_FLOAT *xr34orig;
    lame_internal_flags *gfc;
    gr_info *cod_info;
    int     mingain_l;
    int     mingain_s[3];
};




inline static  double
vec_max_c(const LAME_FLOAT * xr34, unsigned int bw)
{
    double   xfsf = 0;
    unsigned int i = bw >> 2u;
    unsigned int const remaining = (bw & 0x03u);

    while (i-- > 0) {
        if (xfsf < xr34[0]) {
            xfsf = xr34[0];
        }
        if (xfsf < xr34[1]) {
            xfsf = xr34[1];
        }
        if (xfsf < xr34[2]) {
            xfsf = xr34[2];
        }
        if (xfsf < xr34[3]) {
            xfsf = xr34[3];
        }
        xr34 += 4;
    }
    switch( remaining ) {
    case 3: if (xfsf < xr34[2]) xfsf = xr34[2]; /* fall through */
    case 2: if (xfsf < xr34[1]) xfsf = xr34[1]; /* fall through */
    case 1: if (xfsf < xr34[0]) xfsf = xr34[0];
    default: break;
    }
    return xfsf;
}


inline static  uint8_t
find_lowest_scalefac(const LAME_FLOAT xr34, const quantizer_tables_t *tables)
{
    uint8_t sf_ok = 255;
    uint8_t sf = 128, delsf = 64;
    uint8_t i;
    LAME_FLOAT const ixmax_val = IXMAX_VAL;
    for (i = 0; i < 8; ++i) {
        LAME_FLOAT const xfsf = tables->ipow20[sf] * xr34;
        if (xfsf <= ixmax_val) {
            sf_ok = sf;
            sf -= delsf;
        }
        else {
            sf += delsf;
        }
        delsf >>= 1;
    }
    return sf_ok;
}





/*  do call the calc_sfb_noise_* functions only with sf values
 *  for which holds: sfpow34*xr34 <= IXMAX_VAL
 */

static  LAME_FLOAT
calc_sfb_noise_x34(const LAME_FLOAT * xr, const LAME_FLOAT * xr34, unsigned int bw, uint8_t sf,
                   LAME_UNUSED vector_impl_t impl, const quantizer_tables_t *tables)
{
    const LAME_FLOAT sfpow = tables->pow20[sf + Q_MAX2]; /*pow(2.0,sf/4.0); */
    const LAME_FLOAT sfpow34 = tables->ipow20[sf]; /*pow(sfpow,-3.0/4.0); */

    return q64_noise_table(xr, xr34, bw, sfpow, sfpow34, impl, tables);
}



/* Only clear 32 bytes per band, not 256 padded cache records. Values are
 * read only after their corresponding validity bit was set. */
typedef struct {
    uint64_t valid[4];
    LAME_FLOAT value[256];
    int vs_active;
    LAME_FLOAT vs_max, vs_zero;
    int vs_zero_valid;
} calc_noise_cache_t;

static inline LAME_FLOAT
cached_sf_noise(const LAME_FLOAT *xr, const LAME_FLOAT *xr34, unsigned int bw,
                uint8_t sf, calc_noise_cache_t *cache, vector_impl_t impl,
                const quantizer_tables_t *tables)
{
    uint64_t const bit = (uint64_t)1 << (sf & 63);
    uint64_t *const word = &cache->valid[sf >> 6];
    if (!(*word & bit)) {
        if(cache->vs_active && cache->vs_max * tables->ipow20[sf] < tables->q64_boundary[0]) {
            if(!cache->vs_zero_valid) {
                cache->vs_zero = calc_sfb_noise_x34(xr,xr34,bw,sf,impl,tables);
                cache->vs_zero_valid = 1;
            }
            cache->value[sf] = cache->vs_zero;
            *word |= bit;
            return cache->vs_zero;
        }
        cache->value[sf] = calc_sfb_noise_x34(xr, xr34, bw, sf, impl, tables);
        *word |= bit;
    }
    return cache->value[sf];
}






static uint8_t
tri_calc_sfb_noise_x34(const LAME_FLOAT *xr, const LAME_FLOAT *xr34, LAME_FLOAT l3_xmin,
                       unsigned int bw, uint8_t sf, calc_noise_cache_t *cache,
                       vector_impl_t impl, const quantizer_tables_t *tables)
{
    if (l3_xmin < cached_sf_noise(xr, xr34, bw, sf, cache, impl, tables)) return 1;
    if (sf < 255 && l3_xmin < cached_sf_noise(xr, xr34, bw, sf + 1, cache, impl, tables)) return 1;
    if (sf > 0 && l3_xmin < cached_sf_noise(xr, xr34, bw, sf - 1, cache, impl, tables)) return 1;
    return 0;
}

/* the find_scalefac* routines calculate
 * a quantization step size which would
 * introduce as much noise as is allowed.
 * The larger the step size the more
 * quantization noise we'll get. The
 * scalefactors are there to lower the
 * global step size, allowing limited
 * differences in quantization step sizes
 * per band (shaping the noise).
 */

static  uint8_t
find_scalefac_x34(const LAME_FLOAT * xr, const LAME_FLOAT * xr34, LAME_FLOAT l3_xmin, unsigned int bw,
                  uint8_t sf_min, vector_impl_t impl, const quantizer_tables_t *tables
                  , calc_noise_cache_t *did_it
                  )
{
    memset(did_it->valid, 0, sizeof(did_it->valid));
    did_it->vs_zero_valid=0;
    uint8_t sf = 128, sf_ok = 255, delsf = 128, seen_good_one = 0, i;
    for (i = 0; i < 8; ++i) {
        delsf >>= 1;
        if (sf <= sf_min) {
            sf += delsf;
        }
        else {
            uint8_t const bad = tri_calc_sfb_noise_x34(xr, xr34, l3_xmin, bw, sf, did_it, impl, tables);
            if (bad) {  /* distortion.  try a smaller scalefactor */
                sf -= delsf;
            }
            else {
                sf_ok = sf;
                sf += delsf;
                seen_good_one = 1;
            }
        }
    }
    /*  returning a scalefac without distortion, if possible
     */
    if (seen_good_one > 0) {
        sf = sf_ok;
    }
    if (sf <= sf_min) {
        sf = sf_min;
    }
    return sf;
}



/***********************************************************************
 *
 *      calc_short_block_vbr_sf()
 *      calc_long_block_vbr_sf()
 *
 *  Mark Taylor 2000-??-??
 *  Robert Hegemann 2000-10-25 made functions of it
 *
 ***********************************************************************/

/* Refine the VBR search locally using exact reconstruction noise, not a
 * nominal bitrate. Only regular mono/stereo long blocks use this trial.
 * Do not change the psychoacoustic threshold, quantizer range or bit budget.
 * The existing frame allocation and out-of-bits path remain authoritative. */
static uint8_t
mp3pro_vbr_refine(const algo_t *that, const LAME_FLOAT *xr, const LAME_FLOAT *xr34,
                 unsigned int n, LAME_FLOAT allowed, uint8_t sf, uint8_t sf_min,
                 vector_impl_t impl
                 )
{
    const quantizer_tables_t *tables = &that->gfc->qtables;
    double energy = 0.0, peak = 0.0, concentration, noise, best;
    unsigned int j;
    int step, selected = sf;
    const int radius = 3;
    const double trigger = 0.10, reduction = 0.85;


    if(!(0
#if LAME_ENABLE_MP3PRO
         || that->gfc->mp3pro_stream
#endif
         || (that->gfc->cfg.version == 1 && !LAME_VR_NATIVE_VBR(that->gfc))
        ) || that->gfc->cfg.vbr != vbr_mtrh ||
       that->gfc->cfg.channels_in != that->gfc->cfg.channels_out ||
       that->cod_info->granule.block_type != NORM_TYPE || n < 3 ||
       sf <= (int)sf_min + 1 || sf == 255 || !(allowed > 0.0))
        return sf;

    for(j = 0; j < n; ++j) {
        double power = xr[j] * xr[j];
        energy += power;
        if(power > peak) peak = power;
    }
    if(!(energy > 1e-12)) return sf;
    concentration = (peak / energy - 1.0 / n) / (1.0 - 1.0 / n);
    if(!(concentration >= 0.15)) return sf;

/* For refinement every accepted candidate must also satisfy the same
 * allowed threshold. A cached partial sum above allowed is therefore
 * sufficient for rejection; accepted values are always complete. */
    noise = calc_sfb_noise_x34(xr, xr34, n, sf, impl, tables);
    if(!(noise > trigger * allowed) || !(noise <= allowed)) return sf;
    best = noise;

    for(step = 1; step <= radius && (int)sf - step > sf_min; ++step) {
        int candidate = (int)sf - step;
        double error = calc_sfb_noise_x34(xr, xr34, n, (uint8_t)candidate, impl, tables);
        if(error <= allowed && error < best * reduction) {
            best = error;
            selected = candidate;
        }
    }
    return (uint8_t)selected;
}

/* a variation for vbr-mtrh */
static int
block_sf(algo_t * that, const LAME_FLOAT l3_xmin[SFBMAX], int vbrsf[SFBMAX], int vbrsfmin[SFBMAX])
{
    LAME_FLOAT   max_xr34;
    const LAME_FLOAT *const xr = &that->cod_info->granule.xr[0];
    const LAME_FLOAT *const xr34_orig = &that->xr34orig[0];
    const int *const width = &that->cod_info->granule.width[0];
    vector_impl_t const impl = vector_implementation(that->gfc);
    const char *const energy_above_cutoff = &that->cod_info->granule.energy_above_cutoff[0];
    unsigned int const max_nonzero_coeff = (unsigned int) that->cod_info->granule.max_nonzero_coeff;
    uint8_t maxsf = 0;
    int     sfb = 0, m_o = -1;
    unsigned int j = 0, i = 0;
    int const psymax = that->cod_info->granule.psymax;

	calc_noise_cache_t cache;
    /* Modified by Jukka Poikolainen / Poikosoft | https://www.poikosoft.com */
    cache.vs_active = that->gfc->cfg.version == 1 && that->gfc->cfg.vbr == vbr_mtrh
#if LAME_ENABLE_MP3PRO
        && !that->gfc->mp3pro_stream && !that->gfc->mp3pro_provider && !that->gfc->mp3pro_native_profile
#endif
        ;

    assert(that->cod_info->granule.max_nonzero_coeff >= 0);

    that->mingain_l = 0;
    that->mingain_s[0] = 0;
    that->mingain_s[1] = 0;
    that->mingain_s[2] = 0;
    while (j <= max_nonzero_coeff) {
        unsigned int const w = (unsigned int) width[sfb];
        unsigned int const m = (unsigned int) (max_nonzero_coeff - j + 1);
        unsigned int l = w;
        uint8_t m1, m2;
        if (l > m) {
            l = m;
        }
        max_xr34 = vec_max_c(&xr34_orig[j], l);

        m1 = find_lowest_scalefac(max_xr34, &that->gfc->qtables);
        vbrsfmin[sfb] = m1;
        if (that->mingain_l < m1) {
            that->mingain_l = m1;
        }
        if (that->mingain_s[i] < m1) {
            that->mingain_s[i] = m1;
        }
        if (++i > 2) {
            i = 0;
        }
        if (sfb < psymax && w > 2) { /* mpeg2.5 at 8 kHz doesn't use all scalefactors, unused have width 2 */
            if (energy_above_cutoff[sfb]) {
                cache.vs_max=(LAME_FLOAT)max_xr34;
                m2 = find_scalefac_x34(&xr[j], &xr34_orig[j], l3_xmin[sfb], l, m1, impl, &that->gfc->qtables
                                      , &cache
                                      );
                m2 = mp3pro_vbr_refine(that, &xr[j], &xr34_orig[j], l,
                                      l3_xmin[sfb], m2, m1, impl
                                      );
                if (maxsf < m2) {
                    maxsf = m2;
                }
                if (m_o < m2 && m2 < 255) {
                    m_o = m2;
                }
            }
            else {
                m2 = 255;
                maxsf = 255;
            }
        }
        else {
            if (maxsf < m1) {
                maxsf = m1;
            }
            m2 = maxsf;
        }
        vbrsf[sfb] = m2;
        ++sfb;
        j += w;        
    }
    for (; sfb < SFBMAX; ++sfb) {
        vbrsf[sfb] = maxsf;
        vbrsfmin[sfb] = 0;
    }
    if (m_o > -1) {
        maxsf = m_o;
        for (sfb = 0; sfb < SFBMAX; ++sfb) {
            if (vbrsf[sfb] == 255) {
                vbrsf[sfb] = m_o;
            }
        }
    }
    return maxsf;
}



/***********************************************************************
 *
 *  quantize xr34 based on scalefactors
 *
 *  block_xr34
 *
 *  Mark Taylor 2000-??-??
 *  Robert Hegemann 2000-10-20 made functions of them
 *
 ***********************************************************************/

static void
quantize_x34(const algo_t * that)
{
    const quantizer_tables_t *tables = &that->gfc->qtables;
    const LAME_FLOAT *xr34_orig = that->xr34orig;
    gr_info *const cod_info = that->cod_info;
    int    *l3 = cod_info->quant.l3_enc;
    unsigned int j = 0, sfb = 0;
    unsigned int const max_nonzero_coeff = (unsigned int) cod_info->granule.max_nonzero_coeff;

    assert(cod_info->granule.max_nonzero_coeff >= 0);
    assert(cod_info->granule.max_nonzero_coeff < SAMPLES_PER_GRANULE);

    while (j <= max_nonzero_coeff) {
        int const step = sfb_quant_step(cod_info, sfb);
        uint8_t const sfac = (uint8_t) step;
        LAME_FLOAT const sfpow34 = tables->ipow20[sfac];
        unsigned int const w = (unsigned int) cod_info->granule.width[sfb];
        unsigned int const m = (unsigned int) (max_nonzero_coeff - j + 1);
        unsigned int i;

        assert(step >= 0);
        assert(cod_info->granule.width[sfb] >= 0);
        j += w;
        ++sfb;
        
        i = (w <= m) ? w : m;
        simd_quantize_table(i, sfpow34, xr34_orig, l3, vector_implementation(that->gfc), tables);
        l3 += i;
        xr34_orig += i;
        continue;
    }
}



static const uint8_t max_range_short[SBMAX_s * 3] = {
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    0, 0, 0
};

static const uint8_t max_range_long[SBMAX_l] = {
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 0
};

static const uint8_t max_range_long_lsf_pretab[SBMAX_l] = {
    7, 7, 7, 7, 7, 7, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
};



/*
    sfb=0..5  scalefac < 16
    sfb>5     scalefac < 8

    ifqstep = ( cod_info->scalefac_scale == 0 ) ? 2 : 4;
    ol_sf =  (cod_info->global_gain-210.0);
    ol_sf -= 8*cod_info->subblock_gain[i];
    ol_sf -= ifqstep*scalefac[gr][ch].s[sfb][i];
*/

static void
set_subblock_gain(gr_info * cod_info, const int mingain_s[3], int sf[])
{
    const int maxrange1 = 15, maxrange2 = 7;
    const int ifqstepShift = (cod_info->quant.scalefac_scale == 0) ? 1 : 2;
    int    *const sbg = cod_info->quant.subblock_gain;
    unsigned int const psymax = (unsigned int) cod_info->granule.psymax;
    unsigned int psydiv = 18;
    int     sbg0, sbg1, sbg2;
    unsigned int sfb, i;
    int     min_sbg = 7;

    if (psydiv > psymax) {
        psydiv = psymax;
    }
    for (i = 0; i < 3; ++i) {
        int     maxsf1 = 0, maxsf2 = 0, minsf = 1000;
        /* see if we should use subblock gain */
        for (sfb = i; sfb < psydiv; sfb += 3) { /* part 1 */
            int const v = -sf[sfb];
            if (maxsf1 < v) {
                maxsf1 = v;
            }
            if (minsf > v) {
                minsf = v;
            }
        }
        for (; sfb < SFBMAX; sfb += 3) { /* part 2 */
            int const v = -sf[sfb];
            if (maxsf2 < v) {
                maxsf2 = v;
            }
            if (minsf > v) {
                minsf = v;
            }
        }

        /* boost subblock gain as little as possible so we can
         * reach maxsf1 with scalefactors
         * 8*sbg >= maxsf1
         */
        {
            int const m1 = maxsf1 - (maxrange1 << ifqstepShift);
            int const m2 = maxsf2 - (maxrange2 << ifqstepShift);

            maxsf1 = Max(m1, m2);
        }
        if (minsf > 0) {
            sbg[i] = minsf >> 3;
        }
        else {
            sbg[i] = 0;
        }
        if (maxsf1 > 0) {
            int const m1 = sbg[i];
            int const m2 = (maxsf1 + 7) >> 3;
            sbg[i] = Max(m1, m2);
        }
        if (sbg[i] > 0 && mingain_s[i] > (cod_info->quant.global_gain - sbg[i] * 8)) {
            sbg[i] = (cod_info->quant.global_gain - mingain_s[i]) >> 3;
        }
        if (sbg[i] > 7) {
            sbg[i] = 7;
        }
        if (min_sbg > sbg[i]) {
            min_sbg = sbg[i];
        }
    }
    sbg0 = sbg[0] * 8;
    sbg1 = sbg[1] * 8;
    sbg2 = sbg[2] * 8;
    for (sfb = 0; sfb < SFBMAX; sfb += 3) {
        sf[sfb + 0] += sbg0;
        sf[sfb + 1] += sbg1;
        sf[sfb + 2] += sbg2;
    }
    if (min_sbg > 0) {
        for (i = 0; i < 3; ++i) {
            sbg[i] -= min_sbg;
        }
        cod_info->quant.global_gain -= min_sbg * 8;
    }
}



/*
	  ifqstep = ( cod_info->scalefac_scale == 0 ) ? 2 : 4;
	  ol_sf =  (cod_info->global_gain-210.0);
	  ol_sf -= ifqstep*scalefac[gr][ch].l[sfb];
	  if (cod_info->preflag && sfb>=11)
	  ol_sf -= ifqstep*pretab[sfb];
*/
static void
set_scalefacs(gr_info * cod_info, const int *vbrsfmin, int sf[], const uint8_t * max_range)
{
    const int ifqstep = (cod_info->quant.scalefac_scale == 0) ? 2 : 4;
    const int ifqstepShift = (cod_info->quant.scalefac_scale == 0) ? 1 : 2;
    int    *const scalefac = cod_info->quant.scalefac;
    int const sfbmax = cod_info->granule.sfbmax;
    int     sfb;
    int const *const sbg = cod_info->quant.subblock_gain;
    int const *const window = cod_info->granule.window;
    int const preflag = cod_info->quant.preflag;

    if (preflag) {
        for (sfb = 11; sfb < sfbmax; ++sfb) {
            sf[sfb] += pretab[sfb] * ifqstep;
        }
    }
    for (sfb = 0; sfb < sfbmax; ++sfb) {
        int const gain = cod_info->quant.global_gain - (sbg[window[sfb]] * 8)
            - ((preflag ? pretab[sfb] : 0) * ifqstep);

        if (sf[sfb] < 0) {
            int const m = gain - vbrsfmin[sfb];
            /* ifqstep*scalefac >= -sf[sfb], so round UP */
            scalefac[sfb] = (ifqstep - 1 - sf[sfb]) >> ifqstepShift;

            if (scalefac[sfb] > max_range[sfb]) {
                scalefac[sfb] = max_range[sfb];
            }
            if (scalefac[sfb] > 0 && (scalefac[sfb] << ifqstepShift) > m) {
                scalefac[sfb] = m >> ifqstepShift;
            }
        }
        else {
            scalefac[sfb] = 0;
        }
    }
    for (; sfb < SFBMAX; ++sfb) {
        scalefac[sfb] = 0; /* sfb21 */
    }
}


#ifndef NDEBUG
static int
checkScalefactor(const gr_info * cod_info, const int vbrsfmin[SFBMAX])
{
    int     sfb;
    for (sfb = 0; sfb < cod_info->granule.psymax; ++sfb) {
        if (sfb_quant_step(cod_info, sfb) < vbrsfmin[sfb]) {
            return 0;
        }
    }
    return 1;
}
#endif


/******************************************************************
 *
 *  short block scalefacs
 *
 ******************************************************************/

static void
short_block_constrain(const algo_t * that, const int vbrsf[SFBMAX],
                      const int vbrsfmin[SFBMAX], int vbrmax)
{
    gr_info *const cod_info = that->cod_info;
    lame_internal_flags const *const gfc = that->gfc;
    SessionConfig_t const *const cfg = &gfc->cfg;
    int const maxminsfb = that->mingain_l;
    int     mover, maxover0 = 0, maxover1 = 0, delta = 0;
    int     v, v0, v1;
    int     sfb;
    int const psymax = cod_info->granule.psymax;

    for (sfb = 0; sfb < psymax; ++sfb) {
        assert(vbrsf[sfb] >= vbrsfmin[sfb]);
        v = vbrmax - vbrsf[sfb];
        if (delta < v) {
            delta = v;
        }
        v0 = v - (4 * 14 + 2 * max_range_short[sfb]);
        v1 = v - (4 * 14 + 4 * max_range_short[sfb]);
        if (maxover0 < v0) {
            maxover0 = v0;
        }
        if (maxover1 < v1) {
            maxover1 = v1;
        }
    }
    if (cfg->noise_shaping == 2) {
        /* allow scalefac_scale=1 */
        mover = Min(maxover0, maxover1);
    }
    else {
        mover = maxover0;
    }
    if (delta > mover) {
        delta = mover;
    }
    vbrmax -= delta;
    maxover0 -= mover;
    maxover1 -= mover;

    if (maxover0 == 0) {
        cod_info->quant.scalefac_scale = 0;
    }
    else if (maxover1 == 0) {
        cod_info->quant.scalefac_scale = 1;
    }
    if (vbrmax < maxminsfb) {
        vbrmax = maxminsfb;
    }
    cod_info->quant.global_gain = vbrmax;

    if (cod_info->quant.global_gain < 0) {
        cod_info->quant.global_gain = 0;
    }
    else if (cod_info->quant.global_gain > GLOBAL_GAIN_MAX) {
        cod_info->quant.global_gain = GLOBAL_GAIN_MAX;
    }
    {
        int     sf_temp[SFBMAX];
        for (sfb = 0; sfb < SFBMAX; ++sfb) {
            sf_temp[sfb] = vbrsf[sfb] - vbrmax;
        }
        set_subblock_gain(cod_info, &that->mingain_s[0], sf_temp);
        set_scalefacs(cod_info, vbrsfmin, sf_temp, max_range_short);
    }
    assert(checkScalefactor(cod_info, vbrsfmin));
}



/******************************************************************
 *
 *  long block scalefacs
 *
 ******************************************************************/

static void
long_block_constrain(const algo_t * that, const int vbrsf[SFBMAX], const int vbrsfmin[SFBMAX],
                     int vbrmax)
{
    gr_info *const cod_info = that->cod_info;
    lame_internal_flags const *const gfc = that->gfc;
    SessionConfig_t const *const cfg = &gfc->cfg;
    uint8_t const *max_rangep;
    int const maxminsfb = that->mingain_l;
    int     sfb;
    int     maxover0, maxover1, maxover0p, maxover1p, mover, delta = 0;
    int     v, v0, v1, v0p, v1p, vm0p = 1, vm1p = 1;
    int const psymax = cod_info->granule.psymax;

    max_rangep = cfg->mode_gr == 2 ? max_range_long : max_range_long_lsf_pretab;

    maxover0 = 0;
    maxover1 = 0;
    maxover0p = 0;      /* pretab */
    maxover1p = 0;      /* pretab */

    for (sfb = 0; sfb < psymax; ++sfb) {
        assert(vbrsf[sfb] >= vbrsfmin[sfb]);
        v = vbrmax - vbrsf[sfb];
        if (delta < v) {
            delta = v;
        }
        v0 = v - 2 * max_range_long[sfb];
        v1 = v - 4 * max_range_long[sfb];
        v0p = v - 2 * (max_rangep[sfb] + pretab[sfb]);
        v1p = v - 4 * (max_rangep[sfb] + pretab[sfb]);
        if (maxover0 < v0) {
            maxover0 = v0;
        }
        if (maxover1 < v1) {
            maxover1 = v1;
        }
        if (maxover0p < v0p) {
            maxover0p = v0p;
        }
        if (maxover1p < v1p) {
            maxover1p = v1p;
        }
    }
    if (vm0p == 1) {
        int     gain = vbrmax - maxover0p;
        if (gain < maxminsfb) {
            gain = maxminsfb;
        }
        for (sfb = 0; sfb < psymax; ++sfb) {
            int const a = (gain - vbrsfmin[sfb]) - 2 * pretab[sfb];
            if (a <= 0) {
                vm0p = 0;
                vm1p = 0;
                break;
            }
        }
    }
    if (vm1p == 1) {
        int     gain = vbrmax - maxover1p;
        if (gain < maxminsfb) {
            gain = maxminsfb;
        }
        for (sfb = 0; sfb < psymax; ++sfb) {
            int const b = (gain - vbrsfmin[sfb]) - 4 * pretab[sfb];
            if (b <= 0) {
                vm1p = 0;
                break;
            }
        }
    }
    if (vm0p == 0) {
        maxover0p = maxover0;
    }
    if (vm1p == 0) {
        maxover1p = maxover1;
    }
    if (cfg->noise_shaping != 2) {
        maxover1 = maxover0;
        maxover1p = maxover0p;
    }
    mover = Min(maxover0, maxover0p);
    mover = Min(mover, maxover1);
    mover = Min(mover, maxover1p);

    if (delta > mover) {
        delta = mover;
    }
    vbrmax -= delta;
    if (vbrmax < maxminsfb) {
        vbrmax = maxminsfb;
    }
    maxover0 -= mover;
    maxover0p -= mover;
    maxover1 -= mover;
    maxover1p -= mover;

    if (maxover0 == 0) {
        cod_info->quant.scalefac_scale = 0;
        cod_info->quant.preflag = 0;
        max_rangep = max_range_long;
    }
    else if (maxover0p == 0) {
        cod_info->quant.scalefac_scale = 0;
        cod_info->quant.preflag = 1;
    }
    else if (maxover1 == 0) {
        cod_info->quant.scalefac_scale = 1;
        cod_info->quant.preflag = 0;
        max_rangep = max_range_long;
    }
    else if (maxover1p == 0) {
        cod_info->quant.scalefac_scale = 1;
        cod_info->quant.preflag = 1;
    }
    cod_info->quant.global_gain = vbrmax;
    if (cod_info->quant.global_gain < 0) {
        cod_info->quant.global_gain = 0;
    }
    else if (cod_info->quant.global_gain > GLOBAL_GAIN_MAX) {
        cod_info->quant.global_gain = GLOBAL_GAIN_MAX;
    }
    {
        int     sf_temp[SFBMAX];
        for (sfb = 0; sfb < SFBMAX; ++sfb) {
            sf_temp[sfb] = vbrsf[sfb] - vbrmax;
        }
        set_scalefacs(cod_info, vbrsfmin, sf_temp, max_rangep);
    }
    assert(checkScalefactor(cod_info, vbrsfmin));
}


/* Test the two neighbouring gain lattices once, before the normal frame
 * allocator. Keep the existing scalefac_scale/preflag, range and overflow
 * bounds. Never relax a requested step beyond the baseline representation.
 * The width-weighted excess refinement is a heuristic, not a bit count. */
static void
core_vbr_grid_v50(const algo_t *that, const int target[SFBMAX],
                  const int minimum[SFBMAX], const LAME_FLOAT allowed[SFBMAX])
{
    gr_info *const gi = that->cod_info;
    int const gain0 = gi->quant.global_gain;
    int const psymax = gi->granule.psymax;
    int sf0[SFBMAX], best_sf[SFBMAX], step0[SFBMAX];
    int best_gain = gain0, best_cost = 0;
    int b, offset, d;
    const uint8_t *range = max_range_long;

    if(LAME_VR_NATIVE_VBR(that->gfc) || that->gfc->cfg.version != 1 || that->gfc->cfg.vbr != vbr_mtrh ||
       gi->granule.block_type != NORM_TYPE || gain0 <= 0 || gain0 >= 255)
        return;

    memcpy(sf0, gi->quant.scalefac, sizeof(sf0));
    memcpy(best_sf, sf0, sizeof(sf0));
    for(b = 0; b < psymax; ++b) {
        step0[b] = sfb_quant_step(gi, b);
        if(gi->granule.energy_above_cutoff[b])
            best_cost += gi->granule.width[b] * abs(target[b] - step0[b]);
    }
    if(best_cost == 0) return;

    for(d = -1; d <= 1; d += 2) {
        int sf_temp[SFBMAX], cost = 0, valid = 1;
        int gain = gain0 + d;
        if(gain < that->mingain_l || gain > GLOBAL_GAIN_MAX) continue;
        gi->quant.global_gain = gain;
        for(b = 0; b < SFBMAX; ++b) sf_temp[b] = target[b] - gain;
        set_scalefacs(gi, minimum, sf_temp, range);
        for(b = 0; b < gi->granule.sfbmax; ++b) {
            if(gi->quant.scalefac[b] < 0 || gi->quant.scalefac[b] > range[b]) {
                valid = 0;
                break;
            }
        }
        if(!valid) continue;
        for(b = 0; b < psymax; ++b) {
            int step = sfb_quant_step(gi, b);
            if(step < minimum[b] || step < 0 || step > 255) { valid = 0; break; }
            if(!gi->granule.energy_above_cutoff[b]) continue;
            if(step > Max(target[b], step0[b])) { valid = 0; break; }
            cost += gi->granule.width[b] * abs(target[b] - step);
        }
        /* Unmodelled high band: do not change its gain if it is coded. */
        offset = 0;
        for(b = 0; b < psymax; ++b) offset += gi->granule.width[b];
        if(offset <= gi->granule.max_nonzero_coeff) valid = 0;
        if(!valid || cost >= best_cost) continue;
        {
            const quantizer_tables_t *tables = &that->gfc->qtables;
            vector_impl_t impl = vector_implementation(that->gfc);
            double sum0 = 0.0, sum1 = 0.0;
            offset = 0;
            for(b = 0; b < psymax && offset <= gi->granule.max_nonzero_coeff; ++b) {
                int width = gi->granule.width[b];
                int n = Min(width, gi->granule.max_nonzero_coeff - offset + 1);
                int step = sfb_quant_step(gi, b);
                if(step != step0[b] && gi->granule.energy_above_cutoff[b] && allowed[b] > 0.0 && n > 0) {
                    double old = calc_sfb_noise_x34(gi->granule.xr + offset, that->xr34orig + offset, n, (uint8_t)step0[b], impl, tables);
                    double now = calc_sfb_noise_x34(gi->granule.xr + offset, that->xr34orig + offset, n, (uint8_t)step, impl, tables);
                    if(now > Max(old, allowed[b])) { valid = 0; break; }
                    sum0 += old / allowed[b];
                    sum1 += now / allowed[b];
                }
                offset += width;
            }
            if(!valid || sum1 > sum0 * 1.05) continue;
        }
        best_gain = gain;
        best_cost = cost;
        memcpy(best_sf, gi->quant.scalefac, sizeof(best_sf));
    }
    gi->quant.global_gain = best_gain;
    memcpy(gi->quant.scalefac, best_sf, sizeof(best_sf));
    (void)allowed;
    assert(checkScalefactor(gi, minimum));
}



static void
bitcount(const algo_t * that)
{
    int     rc = scale_bitcount(that->gfc, that->cod_info);

    if (rc == 0) {
        return;
    }
    /*  this should not happen due to the way the scalefactors are selected  */
    ERRORF(that->gfc, "INTERNAL ERROR IN VBR NEW CODE (986), please send bug report\n");
    that->gfc->sv_enc.internal_error = 1;
}



static int
quantizeAndCountBits(const algo_t * that)
{
    quantize_x34(that);
    that->cod_info->huffman.part2_3_length = noquant_count_bits(that->gfc, that->cod_info, 0);
    return that->cod_info->huffman.part2_3_length;
}





static int
tryThatOne(algo_t const* that, const int sftemp[SFBMAX], const int vbrsfmin[SFBMAX], int vbrmax)
{
    LAME_FLOAT const xrpow_max = that->cod_info->quant.xrpow_max;
    int     nbits = LARGE_BITS;
    that->alloc(that, sftemp, vbrsfmin, vbrmax);
    bitcount(that);
    nbits = quantizeAndCountBits(that);
    nbits += that->cod_info->quant.part2_length;
    that->cod_info->quant.xrpow_max = xrpow_max;
    return nbits;
}


static int
tryGlobalStepsize(const algo_t * that, const int sfwork[SFBMAX],
                  const int vbrsfmin[SFBMAX], int delta)
{
    int     sftemp[SFBMAX], i;
    int     gain, vbrmax = 0;
    for (i = 0; i < SFBMAX; ++i) {
        gain = sfwork[i] + delta;
        if (gain < vbrsfmin[i]) {
            gain = vbrsfmin[i];
        }
        if (gain > GLOBAL_GAIN_MAX) {
            gain = GLOBAL_GAIN_MAX;
        }
        if (vbrmax < gain) {
            vbrmax = gain;
        }
        sftemp[i] = gain;
    }
    return tryThatOne(that, sftemp, vbrsfmin, vbrmax) - that->cod_info->quant.part2_length;
}



static void
searchGlobalStepsizeMax(const algo_t * that, const int sfwork[SFBMAX],
                        const int vbrsfmin[SFBMAX], int target)
{
    gr_info const *const cod_info = that->cod_info;
    const int gain = cod_info->quant.global_gain;
    int     curr = gain;
    int     gain_ok = 1024;
    int     nbits = LARGE_BITS;
    int     l = gain, r = 512;

    assert(gain >= 0);
    while (l <= r) {
        curr = (l + r) >> 1;
        nbits = tryGlobalStepsize(that, sfwork, vbrsfmin, curr - gain);
        if (nbits == 0 || (nbits + cod_info->quant.part2_length) < target) {
            r = curr - 1;
            gain_ok = curr;
        }
        else {
            l = curr + 1;
            if (gain_ok == 1024) {
                gain_ok = curr;
            }
        }
    }
    if (gain_ok != curr) {
        curr = gain_ok;
        nbits = tryGlobalStepsize(that, sfwork, vbrsfmin, curr - gain);
    }
}



static int
sfDepth(const int sfwork[SFBMAX])
{
    int     m = 0;
    unsigned int i, j;
    for (j = SFBMAX, i = 0; j > 0; --j, ++i) {
        int const di = GLOBAL_GAIN_MAX - sfwork[i];
        if (m < di) {
            m = di;
        }
        assert(sfwork[i] >= 0);
        assert(sfwork[i] <= GLOBAL_GAIN_MAX);
    }
    assert(m >= 0);
    assert(m <= GLOBAL_GAIN_MAX);
    return m;
}


static void
cutDistribution(const int sfwork[SFBMAX], int sf_out[SFBMAX], int cut)
{
    unsigned int i, j;
    for (j = SFBMAX, i = 0; j > 0; --j, ++i) {
        int const x = sfwork[i];
        sf_out[i] = x < cut ? x : cut;
    }
}


static int
flattenDistribution(const int sfwork[SFBMAX], const int vbrsfmin[SFBMAX],
                    int sf_out[SFBMAX], int dm, int k, int p)
{
    unsigned int i, j;
    int     x, sfmax = 0;
    if (dm > 0) {
        for (j = SFBMAX, i = 0; j > 0; --j, ++i) {
            int const di = p - sfwork[i];
            x = sfwork[i] + (k * di) / dm;
            /* the scalefactor may not drop below the band's minimum, or the
               allocator cannot represent it; same floor as tryGlobalStepsize */
            if (x < vbrsfmin[i]) {
                x = vbrsfmin[i];
            }
            else {
                if (x > GLOBAL_GAIN_MAX) {
                    x = GLOBAL_GAIN_MAX;
                }
            }
            sf_out[i] = x;
            if (sfmax < x) {
                sfmax = x;
            }
        }
    }
    else {
        for (j = SFBMAX, i = 0; j > 0u; --j, ++i) {
            x = sfwork[i];
            sf_out[i] = x;
            if (sfmax < x) {
                sfmax = x;
            }
        }
    }
    return sfmax;
}


/** \internal \brief The argument of flattenDistribution() that bisect_flatten() varies. */
typedef enum {
    FLATTEN_DEPTH,              /**< the cut depth k, at the global gain of the granule */
    FLATTEN_GAIN                /**< the global gain p, at the full depth */
} flatten_arg_t;

/**
 * \internal
 * \brief Finds by bisection the smallest value of one argument of
 *        flattenDistribution() whose result fits the target, and leaves the
 *        granule quantized with it.
 * \param that      the quantizer state.
 * \param sfwork    the scalefactors.
 * \param vbrsfmin  the smallest scalefactor of each band.
 * \param wrk       work space for the flattened scalefactors.
 * \param dm        the depth of the distribution.
 * \param p         the global gain of the granule.
 * \param arg       the argument that the search varies.
 * \param lo        the smallest value to try.
 * \param hi        the largest value to try.
 * \param target    the number of bits that the granule may use.
 * \return 1 if a value fits, 0 if none does.
 */
static int
bisect_flatten(algo_t const *that, const int sfwork[SFBMAX], const int vbrsfmin[SFBMAX],
               int wrk[SFBMAX], int dm, int p, flatten_arg_t arg, int lo, int hi, int target)
{
    int     bi = (lo + hi) / 2;
    int     bi_ok = -1;
    int     bu = lo;
    int     bo = hi;

    for (;;) {
        int const sfmax = arg == FLATTEN_DEPTH
            ? flattenDistribution(sfwork, vbrsfmin, wrk, dm, bi, p)
            : flattenDistribution(sfwork, vbrsfmin, wrk, dm, dm, bi);
        int const nbits = tryThatOne(that, wrk, vbrsfmin, sfmax);

        if (nbits <= target) {
            bi_ok = bi;
            bo = bi - 1;
        }
        else {
            bu = bi + 1;
        }
        if (bu <= bo) {
            bi = (bu + bo) / 2;
        }
        else {
            break;
        }
    }
    if (bi_ok < 0) {
        return 0;
    }
    if (bi != bi_ok) {
        int const sfmax = arg == FLATTEN_DEPTH
            ? flattenDistribution(sfwork, vbrsfmin, wrk, dm, bi_ok, p)
            : flattenDistribution(sfwork, vbrsfmin, wrk, dm, dm, bi_ok);
        (void) tryThatOne(that, wrk, vbrsfmin, sfmax);
    }
    return 1;
}


static void
outOfBitsStrategy(algo_t const* that, const int sfwork[SFBMAX], const int vbrsfmin[SFBMAX], int target)
{
    int     wrk[SFBMAX];
    int const dm = sfDepth(sfwork);
    int const p = that->cod_info->quant.global_gain;

    /* First flatten the distribution, then raise the global gain. */
    if (bisect_flatten(that, sfwork, vbrsfmin, wrk, dm, p, FLATTEN_DEPTH, 0, dm, target)) {
        return;
    }
    if (bisect_flatten(that, sfwork, vbrsfmin, wrk, dm, p, FLATTEN_GAIN, p, GLOBAL_GAIN_MAX, target)) {
        return;
    }

    /* fall back to old code, likely to be never called */
    searchGlobalStepsizeMax(that, wrk, vbrsfmin, target);
}


/**
 * \internal
 * \brief Splits a bit budget in proportion to weights.
 * \param out    receives the share of each part.
 * \param f      the weight of each part.
 * \param s      the sum of the weights. All shares are 0 when it is not above 0.
 * \param n      the number of parts, 1 or 2.
 * \param total  the budget.
 */
static void
split_in_proportion(int out[2], double const f[2], double s, int n, int total)
{
    int     i;

    for (i = 0; i < n; ++i) {
        if (s > 0) {
            out[i] = total * f[i] / s;
        }
        else {
            out[i] = 0;
        }
    }
}

/**
 * \internal
 * \brief Gives a part's budget above its use plus a slack to the other part.
 *
 * The first part gives first; then the second gives to the first.
 *
 * \param m      the budgets of the two parts.
 * \param use    the bits that each part uses.
 * \param slack  the bits that a part keeps above its use.
 */
static void
rebalance_pair(int m[2], int const use[2], int slack)
{
    if (m[0] > use[0] + slack) {
        m[1] += m[0];
        m[1] -= use[0] + slack;
        m[0] = use[0] + slack;
    }
    if (m[1] > use[1] + slack) {
        m[0] += m[1];
        m[0] -= use[1] + slack;
        m[1] = use[1] + slack;
    }
}



/* Selected VR26 short-block scalefactor search. Historical trials are
 * retained in their original research archives, not in this source. */

typedef struct {
    gr_quant quant;
    gr_huffman huff;
    double error[SFBMAX];
    double sum, peak;
    int bits;
    int valid;
} vq_state;
typedef struct {
    int off[SFBMAX], n[SFBMAX];
} vq_context;

static void
vq_quantize_band(const algo_t * that, unsigned int sfb, unsigned int j)
{
    const quantizer_tables_t *tables = &that->gfc->qtables;
    const LAME_FLOAT *xr34_orig = that->xr34orig;
    gr_info *const cod_info = that->cod_info;
    int    *l3 = cod_info->quant.l3_enc + j;
    unsigned int const max_nonzero_coeff = (unsigned int) cod_info->granule.max_nonzero_coeff;

    xr34_orig += j;
    assert(cod_info->granule.max_nonzero_coeff >= 0);
    assert(cod_info->granule.max_nonzero_coeff < SAMPLES_PER_GRANULE);

    {
        int const step = sfb_quant_step(cod_info, sfb);
        uint8_t const sfac = (uint8_t) step;
        LAME_FLOAT const sfpow34 = tables->ipow20[sfac];
        unsigned int const w = (unsigned int) cod_info->granule.width[sfb];
        unsigned int const m = (unsigned int) (max_nonzero_coeff - j + 1);
        unsigned int i;

        assert(step >= 0);
        assert(cod_info->granule.width[sfb] >= 0);

        
        i = (w <= m) ? w : m;
        simd_quantize_table(i, sfpow34, xr34_orig, l3, vector_implementation(that->gfc), tables);
        l3 += i;
        xr34_orig += i;
        return;
    }
}


static int vq_eligible(const algo_t *a)
{
    const lame_internal_flags *g = a->gfc;
    return g->cfg.version == 1 && g->cfg.vbr == vbr_mtrh &&
#if LAME_ENABLE_MP3PRO
        !g->mp3pro_stream && !g->mp3pro_provider && !g->mp3pro_native_profile &&
#endif
        a->cod_info->granule.block_type == SHORT_TYPE && !a->cod_info->granule.mixed_block_flag;
}

/* Short-block band geometry and candidate state are stack-local. */

static int vq_context_init(const algo_t *a, vq_context *c)
{
    const gr_info *gi = a->cod_info;
    int b, off = 0;
    for(b=0;b<SFBMAX;++b) {
        c->off[b] = off;
        c->n[b] = off <= gi->granule.max_nonzero_coeff ? Min(gi->granule.width[b],gi->granule.max_nonzero_coeff-off+1) : 0;
        if(c->n[b]<0 || off<0 || off>576 || gi->granule.width[b]<0 || gi->granule.width[b]>576-off) return 0;
        off+=gi->granule.width[b];
    }
    return 1;
}

static void vq_error(const algo_t *a, vq_state *s)
{
    const gr_info *gi = a->cod_info;
    int b, j, off = 0;
    s->sum = 0.;
    memset(s->error,0,sizeof(s->error));
    for(b = 0; b < SFBMAX && off <= gi->granule.max_nonzero_coeff; ++b) {
        double step = POW20(a->gfc,sfb_quant_step(gi,b));
        int n = Min(gi->granule.width[b],gi->granule.max_nonzero_coeff-off+1);
        for(j = 0; j < n; ++j) {
            double e = fabs(gi->granule.xr[off+j]) - step*a->gfc->qtables.pow43[gi->quant.l3_enc[off+j]];
            s->error[b] += e*e;
        }
        s->sum += s->error[b];
        off += gi->granule.width[b];
    }
}

static void vq_save(const algo_t *a, const vq_context *c, vq_state *s)
{
    s->quant = a->cod_info->quant;
    s->huff = a->cod_info->huffman;
    s->bits = s->quant.part2_length + s->huff.part2_3_length;
    vq_error(a,s);
    s->peak = 0.;
}

static void vq_restore(const algo_t *a, const vq_state *s)
{
    a->cod_info->quant = s->quant;
    a->cod_info->huffman = s->huff;
}

static int vq_valid(const algo_t *a, const int minimum[SFBMAX])
{
    const gr_info *gi = a->cod_info;
    int b, off = 0;
    if(gi->quant.global_gain < 0 || gi->quant.global_gain > 255) return 0;
    for(b = 0; b < SFBMAX && off <= gi->granule.max_nonzero_coeff; ++b) {
        int step = sfb_quant_step(gi,b);
        if(step < 0 || step > 255 || step < minimum[b]) return 0;
        off += gi->granule.width[b];
    }
    return 1;
}

static void vq_try(const algo_t *a, const LAME_FLOAT allowed[SFBMAX], const int minimum[SFBMAX],
                   const vq_context *c, const vq_state *initial, vq_state *best, int requant, int peak_objective, int band)
{
    gr_info *gi = a->cod_info;
    vq_state trial;
    int b;
    int peak_ready = 0;
    /* The local objective requires a strict improvement, so a change in an
     * inactive band cannot win. For short blocks scale_bitcount changes only
     * packing metadata; defer that and the Huffman scan until after metrics. */
    if(band>=0 && c->n[band]==0) goto reject;
    if(band>=0 && best->valid) {
        int step=sfb_quant_step(gi,band);
        if(step<0 || step>255 || step<minimum[band]) {
            gi->quant.scalefac[band]=best->quant.scalefac[band]; return;
        }
    } else
    if(!vq_valid(a,minimum) || (band<0 && scale_bitcount(a->gfc,gi))) goto reject;
    if(requant) {
        if(band>=0) { if(c->n[band]>0) vq_quantize_band(a,band,c->off[band]); }
        else
        quantize_x34(a);
    }
    if(band>=0) {
        int j,off=c->off[band];
        trial.error[band]=best->error[band];
        if(c->n[band]>0) {
            double step=POW20(a->gfc,sfb_quant_step(gi,band));
            trial.error[band]=0.;
            for(j=0;j<c->n[band];++j) {
                double e=fabs(gi->granule.xr[off+j])-step*a->gfc->qtables.pow43[gi->quant.l3_enc[off+j]];
                trial.error[band]+=e*e;
            }
        }
        if(!(trial.error[band] < best->error[band])) {
            gi->quant.scalefac[band]=best->quant.scalefac[band];
            memcpy(gi->quant.l3_enc+off,best->quant.l3_enc+off,c->n[band]*sizeof(int));
            return;
        }
        trial.sum=0.;
        for(b=0;b<SFBMAX && c->off[b]<=gi->granule.max_nonzero_coeff;++b) trial.sum+=(b==band?trial.error[b]:best->error[b]);
    } else
    vq_error(a,&trial);
    for(b = band>=0?band:0; b < (band>=0?band+1:SFBMAX); ++b) {
        double limit = b < gi->granule.psymax ? (double)allowed[b] : initial->error[b];
        if(trial.error[b] > Max(initial->error[b],limit) + 1e-30) goto reject;
    }
    if(peak_objective==1) {
        if(trial.sum>initial->sum*1.001+1e-30) goto reject;
    } else if(!(trial.sum<best->sum-1e-30)) goto reject;
    if(band<0) {
    gi->huffman.part2_3_length = noquant_count_bits(a->gfc,gi,0);
    if(gi->huffman.part2_3_length + gi->quant.part2_length > initial->bits) goto reject;
    }
    if(peak_objective == 1) {
        goto reject;
    } else {
        if(!(trial.sum < best->sum - 1e-30)) goto reject;
    }
    if(band>=0) {
        if(scale_bitcount(a->gfc,gi)) goto reject;
        if(a->gfc->cfg.use_best_huffman != 2 &&
           memcmp(gi->quant.l3_enc+c->off[band],best->quant.l3_enc+c->off[band],c->n[band]*sizeof(int))==0)
            gi->huffman=best->huff;
        else
            gi->huffman.part2_3_length=noquant_count_bits(a->gfc,gi,0);
        if(gi->huffman.part2_3_length+gi->quant.part2_length>initial->bits) goto reject;
    }
    if(!peak_ready) {
        trial.peak=0.;
    }
    best->sum=trial.sum; best->peak=trial.peak;
    if(band>=0) best->error[band]=trial.error[band];
    else memcpy(best->error,trial.error,sizeof(best->error));
    if(band>=0) {
        memcpy(&best->quant,&gi->quant,offsetof(gr_quant,l3_enc));
        if(c->n[band]>0) memcpy(best->quant.l3_enc+c->off[band],gi->quant.l3_enc+c->off[band],c->n[band]*sizeof(int));
    } else
    best->quant=gi->quant;
    best->huff=gi->huffman;
    best->bits=gi->quant.part2_length+gi->huffman.part2_3_length;
    best->valid=1;
    return;
reject:
    if(band>=0) {
        memcpy(&gi->quant,&best->quant,offsetof(gr_quant,l3_enc));
        if(c->n[band]>0) memcpy(gi->quant.l3_enc+c->off[band],best->quant.l3_enc+c->off[band],c->n[band]*sizeof(int));
        gi->huffman=best->huff;
        return;
    }
    vq_restore(a,best);
}

static void vq_search(const algo_t *a, const LAME_FLOAT allowed[SFBMAX], const int minimum[SFBMAX])
{
    gr_info *gi = a->cod_info;
    vq_state initial, best;
    vq_context context;
    int b, delta, w, off = 0, pass;
    if(!vq_eligible(a)) return;
    if(!vq_context_init(a,&context)) return;
    vq_save(a,&context,&initial);
    initial.valid=vq_valid(a,minimum);
    best = initial;
    {
        int objective = 0;
        for(b = 0; b < gi->granule.sfbmax; ++b) for(delta = -1; delta <= 1; delta += 2) {
            int sf;
            if(context.n[b] == 0 || best.error[b] == 0.) continue;
            sf = gi->quant.scalefac[b] + delta;
            if(sf < 0 || sf > max_range_short[b]) continue;
            gi->quant.scalefac[b] = sf;
            vq_try(a,allowed,minimum,&context,&initial,&best,1,objective,b);
        }
    }
    (void)b; (void)delta; (void)w; (void)off; (void)pass;
}

static int
reduce_bit_usage(lame_internal_flags * gfc, int gr, int ch)
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    gr_info *const cod_info = &gfc->l3_side.tt[gr][ch];
    /*  try some better scalefac storage
     */
    best_scalefac_store(gfc, gr, ch, &gfc->l3_side);

    /*  best huffman_divide may save some bits too
     */
    if (cfg->use_best_huffman == 1)
        best_huffman_divide(gfc, cod_info);
    return cod_info->huffman.part2_3_length + cod_info->quant.part2_length;
}




/**
 * \internal
 * \brief The bit budgets of one frame of the VBR new encoder, and the bits used.
 */
typedef struct {
    int     max_ch[2][2]; /**< the most bits per granule and channel */
    int     max_gr[2];    /**< the most bits per granule */
    int     max_fr;       /**< the most bits of the frame */
    int     use_ch[2][2]; /**< the bits used per granule and channel */
    int     use_gr[2];    /**< the bits used per granule */
    int     use_fr;       /**< the bits the frame uses */
} vbr_budget_t;


/**
 * \internal
 * \brief Sets up the search of each granule and channel, and the budgets.
 *
 * \param gfc       the encoder.
 * \param that_     receives the search set-up per granule and channel.
 * \param xr34orig  the spectrum, raised to the power 3/4.
 * \param max_bits  the most bits per granule and channel.
 * \param bud       receives the budgets.
 */
static void
setup_granules(lame_internal_flags * gfc, algo_t that_[2][2], const LAME_FLOAT xr34orig[2][2][SAMPLES_PER_GRANULE],
               const int max_bits[2][2], vbr_budget_t * bud)
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    int const ngr = cfg->mode_gr;
    int const nch = cfg->channels_out;
    int     gr, ch;

    /* set up some encoding parameters
     */
    for (gr = 0; gr < ngr; ++gr) {
        bud->max_gr[gr] = 0;
        for (ch = 0; ch < nch; ++ch) {
            bud->max_ch[gr][ch] = max_bits[gr][ch];
            bud->use_ch[gr][ch] = 0;
            bud->max_gr[gr] += max_bits[gr][ch];
            bud->max_fr += max_bits[gr][ch];
            that_[gr][ch].gfc = gfc;
            that_[gr][ch].cod_info = &gfc->l3_side.tt[gr][ch];
            that_[gr][ch].xr34orig = xr34orig[gr][ch];
            if (that_[gr][ch].cod_info->granule.block_type == SHORT_TYPE) {
                that_[gr][ch].alloc = short_block_constrain;
            }
            else {
                that_[gr][ch].alloc = long_block_constrain;
            }
        }               /* for ch */
    }
}


/**
 * \internal
 * \brief Finds the scalefactors of each granule and channel that has bits.
 *
 * \param that_      the search set-up per granule and channel.
 * \param l3_xmin    the allowed distortion per band.
 * \param max_bits   the most bits per granule and channel.
 * \param sfwork_    receives the scalefactors.
 * \param vbrsfmin_  receives the smallest scalefactors.
 * \param ngr        the granules of the frame.
 * \param nch        the channels.
 */
static void
search_scalefactors(algo_t that_[2][2], const LAME_FLOAT l3_xmin[2][2][SFBMAX], const int max_bits[2][2],
                    int sfwork_[2][2][SFBMAX], int vbrsfmin_[2][2][SFBMAX], int ngr, int nch)
{
    int     gr, ch;

    /* searches scalefactors
     */
    for (gr = 0; gr < ngr; ++gr) {
        for (ch = 0; ch < nch; ++ch) {
            if (max_bits[gr][ch] > 0) {
                algo_t *that = &that_[gr][ch];
                int    *sfwork = sfwork_[gr][ch];
                int    *vbrsfmin = vbrsfmin_[gr][ch];
                int     vbrmax;

                vbrmax = block_sf(that, l3_xmin[gr][ch], sfwork, vbrsfmin);
                that->alloc(that, sfwork, vbrsfmin, vbrmax);
                core_vbr_grid_v50(that, sfwork, vbrsfmin, l3_xmin[gr][ch]);
                bitcount(that);
            }
            else {
                /*  xr contains no energy 
                 *  l3_enc, our encoding data, will be quantized to zero
                 *  continue with next channel
                 */
            }
        }               /* for ch */
    }
}


/**
 * \internal
 * \brief Quantizes the frame with the scalefactors found, and counts the bits.
 *
 * \param gfc       the encoder.
 * \param that_     the search set-up per granule and channel.
 * \param max_bits  the most bits per granule and channel.
 * \param bud       receives the bits used.
 */
static void
quantize_as_is(lame_internal_flags * gfc, algo_t that_[2][2], const int max_bits[2][2],
               vbr_budget_t * bud, const LAME_FLOAT allowed[2][2][SFBMAX], int minimum[2][2][SFBMAX])
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    int const ngr = cfg->mode_gr;
    int const nch = cfg->channels_out;
    int     gr, ch;

    (void)allowed; (void)minimum;
    /* encode 'as is'
     */
    bud->use_fr = 0;
    for (gr = 0; gr < ngr; ++gr) {
        bud->use_gr[gr] = 0;
        for (ch = 0; ch < nch; ++ch) {
            algo_t const *that = &that_[gr][ch];
            if (max_bits[gr][ch] > 0) {
                memset(&that->cod_info->quant.l3_enc[0], 0,
                       sizeof(that->cod_info->quant.l3_enc));
                (void) quantizeAndCountBits(that);
                vq_search(that, allowed[gr][ch], minimum[gr][ch]);
            }
            else {
                /*  xr contains no energy 
                 *  l3_enc, our encoding data, will be quantized to zero
                 *  continue with next channel
                 */
            }
            bud->use_ch[gr][ch] = reduce_bit_usage(gfc, gr, ch);
            bud->use_gr[gr] += bud->use_ch[gr][ch];
        }               /* for ch */
        bud->use_fr += bud->use_gr[gr];
    }
}


/**
 * \internal
 * \brief Tells whether every granule and channel keeps to its limit.
 *
 * No granule may use more than MAX_BITS_PER_GRANULE bits and no channel more
 * than MAX_BITS_PER_CHANNEL.
 *
 * \param bud  the bits used.
 * \param ngr  the granules of the frame.
 * \param nch  the channels.
 * \return 1 if they do, else 0.
 */
static int
fits_limits(vbr_budget_t const *bud, int ngr, int nch)
{
    int     gr, ch;
    int     ok = 1;

    for (gr = 0; gr < ngr; ++gr) {
        if (bud->use_gr[gr] > MAX_BITS_PER_GRANULE) {
            ok = 0;
        }
        for (ch = 0; ch < nch; ++ch) {
            if (bud->use_ch[gr][ch] > MAX_BITS_PER_CHANNEL) {
                /* part2_3_length has 12 bits, so at most 4095 */
                ok = 0;
            }
        }
    }
    return ok;
}


/**
 * \internal
 * \brief Shares the bits out again when the frame broke a limit.
 *
 * Each granule is capped at MAX_BITS_PER_GRANULE, and the frame at its
 * budget, in proportion to the bits each part used.
 *
 * \param bud  the budgets and the bits used; the budgets change.
 * \param ngr  the granules of the frame.
 * \param nch  the channels.
 */
static void
plan_budgets(vbr_budget_t * bud, int ngr, int nch)
{
    int     gr, ch;
    int     sum_fr;

    sum_fr = 0;

    for (gr = 0; gr < ngr; ++gr) {
        bud->max_gr[gr] = 0;
        for (ch = 0; ch < nch; ++ch) {
            if (bud->use_ch[gr][ch] > MAX_BITS_PER_CHANNEL) {
                bud->max_ch[gr][ch] = MAX_BITS_PER_CHANNEL;
            }
            else {
                bud->max_ch[gr][ch] = bud->use_ch[gr][ch];
            }
            bud->max_gr[gr] += bud->max_ch[gr][ch];
        }
        if (bud->max_gr[gr] > MAX_BITS_PER_GRANULE) {
            double   f[2] = {0.0, 0.0}, s = 0.0;
            for (ch = 0; ch < nch; ++ch) {
                if (bud->max_ch[gr][ch] > 0) {
                    f[ch] = sqrt(sqrt(bud->max_ch[gr][ch]));
                    s += f[ch];
                }
                else {
                    f[ch] = 0;
                }
            }
            split_in_proportion(bud->max_ch[gr], f, s, nch, MAX_BITS_PER_GRANULE);
            if (nch > 1) {
                rebalance_pair(bud->max_ch[gr], bud->use_ch[gr], 32);
                if (bud->max_ch[gr][0] > MAX_BITS_PER_CHANNEL) {
                    bud->max_ch[gr][0] = MAX_BITS_PER_CHANNEL;
                }
                if (bud->max_ch[gr][1] > MAX_BITS_PER_CHANNEL) {
                    bud->max_ch[gr][1] = MAX_BITS_PER_CHANNEL;
                }
            }
            bud->max_gr[gr] = 0;
            for (ch = 0; ch < nch; ++ch) {
                bud->max_gr[gr] += bud->max_ch[gr][ch];
            }
        }
        sum_fr += bud->max_gr[gr];
    }
    if (sum_fr > bud->max_fr) {
        {
            double   f[2] = {0.0, 0.0}, s = 0.0;
            for (gr = 0; gr < ngr; ++gr) {
                if (bud->max_gr[gr] > 0) {
                    f[gr] = sqrt(bud->max_gr[gr]);
                    s += f[gr];
                }
                else {
                    f[gr] = 0;
                }
            }
            split_in_proportion(bud->max_gr, f, s, ngr, bud->max_fr);
        }
        if (ngr > 1) {
            rebalance_pair(bud->max_gr, bud->use_gr, 125);
            for (gr = 0; gr < ngr; ++gr) {
                if (bud->max_gr[gr] > MAX_BITS_PER_GRANULE) {
                    bud->max_gr[gr] = MAX_BITS_PER_GRANULE;
                }
            }
        }
        for (gr = 0; gr < ngr; ++gr) {
            double   f[2] = {0.0, 0.0}, s = 0.0;
            for (ch = 0; ch < nch; ++ch) {
                if (bud->max_ch[gr][ch] > 0) {
                    f[ch] = sqrt(bud->max_ch[gr][ch]);
                    s += f[ch];
                }
                else {
                    f[ch] = 0;
                }
            }
            split_in_proportion(bud->max_ch[gr], f, s, nch, bud->max_gr[gr]);
            if (nch > 1) {
                rebalance_pair(bud->max_ch[gr], bud->use_ch[gr], 32);
                for (ch = 0; ch < nch; ++ch) {
                    if (bud->max_ch[gr][ch] > MAX_BITS_PER_CHANNEL) {
                        bud->max_ch[gr][ch] = MAX_BITS_PER_CHANNEL;
                    }
                }
            }
        }
    }
}


/**
 * \internal
 * \brief Tells whether the budgets keep to every limit.
 *
 * \param bud  the budgets.
 * \param ngr  the granules of the frame.
 * \param nch  the channels.
 * \return 1 if they do, else 0.
 */
static int
budgets_are_valid(vbr_budget_t const *bud, int ngr, int nch)
{
    int     gr, ch;
    int     ok = 1;
    int     sum_fr;

    /* sanity check */
    sum_fr = 0;
    for (gr = 0; gr < ngr; ++gr) {
        int     sum_gr = 0;
        for (ch = 0; ch < nch; ++ch) {
            sum_gr += bud->max_ch[gr][ch];
            if (bud->max_ch[gr][ch] > MAX_BITS_PER_CHANNEL) {
                ok = 0;
            }
        }
        sum_fr += sum_gr;
        if (sum_gr > MAX_BITS_PER_GRANULE) {
            ok = 0;
        }
    }
    if (sum_fr > bud->max_fr) {
        ok = 0;
    }
    return ok;
}


/**
 * \internal
 * \brief Clears what the first scalefactor storage set, before it runs again.
 *
 * \param l3_side  the side information of the frame.
 * \param ngr      the granules of the frame.
 * \param nch      the channels.
 */
static void
reset_scalefac_storage(III_side_info_t * l3_side, int ngr, int nch)
{
    int     gr, ch;

    /* we already called the 'best_scalefac_store' function, so we need to reset some
     * variables before we can do it again.
     */
    for (ch = 0; ch < nch; ++ch) {
        l3_side->scfsi[ch][0] = 0;
        l3_side->scfsi[ch][1] = 0;
        l3_side->scfsi[ch][2] = 0;
        l3_side->scfsi[ch][3] = 0;
    }
    for (gr = 0; gr < ngr; ++gr) {
        for (ch = 0; ch < nch; ++ch) {
            l3_side->tt[gr][ch].quant.scalefac_compress = 0;
        }
    }
}


/**
 * \internal
 * \brief Quantizes the frame again to fit the budgets, and counts the bits.
 *
 * \param gfc        the encoder.
 * \param that_      the search set-up per granule and channel.
 * \param sfwork_    the scalefactors; they are cut to fit.
 * \param vbrsfmin_  the smallest scalefactors.
 * \param max_bits   the most bits per granule and channel.
 * \param bud        the budgets; receives the bits used.
 */
static void
requantize_to_budget(lame_internal_flags * gfc, algo_t that_[2][2], int sfwork_[2][2][SFBMAX],
                     int vbrsfmin_[2][2][SFBMAX], const int max_bits[2][2], vbr_budget_t * bud)
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    int const ngr = cfg->mode_gr;
    int const nch = cfg->channels_out;
    int     gr, ch;

    /* alter our encoded data, until it fits into the target bitrate
     */
    bud->use_fr = 0;
    for (gr = 0; gr < ngr; ++gr) {
        bud->use_gr[gr] = 0;
        for (ch = 0; ch < nch; ++ch) {
            algo_t const *that = &that_[gr][ch];
            bud->use_ch[gr][ch] = 0;
            if (max_bits[gr][ch] > 0) {
                int    *sfwork = sfwork_[gr][ch];
                int const *vbrsfmin = vbrsfmin_[gr][ch];
                cutDistribution(sfwork, sfwork,
                                that->cod_info->quant.global_gain);
                outOfBitsStrategy(that, sfwork, vbrsfmin, bud->max_ch[gr][ch]);
            }
            bud->use_ch[gr][ch] = reduce_bit_usage(gfc, gr, ch);
            assert(bud->use_ch[gr][ch] <= bud->max_ch[gr][ch]);
            bud->use_gr[gr] += bud->use_ch[gr][ch];
        }               /* for ch */
        bud->use_fr += bud->use_gr[gr];
    }
}


int
VBR_encode_frame(lame_internal_flags * gfc, const LAME_FLOAT xr34orig[2][2][SAMPLES_PER_GRANULE],
                 const LAME_FLOAT l3_xmin[2][2][SFBMAX], const int max_bits[2][2])
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    int     sfwork_[2][2][SFBMAX];
    int     vbrsfmin_[2][2][SFBMAX];
    algo_t  that_[2][2];
    int const ngr = cfg->mode_gr;
    int const nch = cfg->channels_out;
    vbr_budget_t bud = {
        {{0, 0}, {0, 0}}, {0, 0}, 0,
        {{MAX_BITS_PER_CHANNEL + 1, MAX_BITS_PER_CHANNEL + 1},
         {MAX_BITS_PER_CHANNEL + 1, MAX_BITS_PER_CHANNEL + 1}},
        {MAX_BITS_PER_GRANULE + 1, MAX_BITS_PER_GRANULE + 1},
        MAX_BITS_PER_GRANULE + MAX_BITS_PER_GRANULE
    };
    int     gr, ch;

    setup_granules(gfc, that_, xr34orig, max_bits, &bud);
    search_scalefactors(that_, l3_xmin, max_bits, sfwork_, vbrsfmin_, ngr, nch);
    quantize_as_is(gfc, that_, max_bits, &bud, l3_xmin, vbrsfmin_);

    if (bud.use_fr <= bud.max_fr && fits_limits(&bud, ngr, nch)) {
        return bud.use_fr;
    }

    /* OK, we are in trouble and have to define how many bits are
     * to be used for each granule
     */
    plan_budgets(&bud, ngr, nch);
    if (!budgets_are_valid(&bud, ngr, nch)) {
        /* we must have done something wrong, fallback to 'on_pe' based constrain */
        for (gr = 0; gr < ngr; ++gr) {
            for (ch = 0; ch < nch; ++ch) {
                bud.max_ch[gr][ch] = max_bits[gr][ch];
            }
        }
    }

    reset_scalefac_storage(&gfc->l3_side, ngr, nch);
    requantize_to_budget(gfc, that_, sfwork_, vbrsfmin_, max_bits, &bud);

    /* check bit constrains, but it should always be ok, iff there are no bugs ;-)
     */
    if (bud.use_fr <= bud.max_fr) {
        return bud.use_fr;
    }

    ERRORF(gfc, "INTERNAL ERROR IN VBR NEW CODE (1313), please send bug report\n"
           "maxbits=%d usedbits=%d\n", bud.max_fr, bud.use_fr);
    gfc->sv_enc.internal_error = 1;
    return bud.use_fr;
}
