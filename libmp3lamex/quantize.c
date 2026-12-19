/*
 * MP3 quantization
 *
 *      Copyright (c) 1999-2000 Mark Taylor
 *      Copyright (c) 1999-2003 Takehiro Tominaga
 *      Copyright (c) 2000-2019 Robert Hegemann
 *      Copyright (c) 2001-2005 Gabriel Bouvigne
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Library General Public
 * License as published by the Free Software Foundation; either
 * version 2 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.     See the GNU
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
# include <config.h>
#endif

#include "lame.h"
#include "machine.h"
#include "encoder.h"
#include "util.h"
#include "quantize_pvt.h"
#include "float64_quantize.h"
#include "reservoir.h"
#include "bitstream.h"
#include "vbrquantize.h"
#include "quantize.h"




/* convert from L/R <-> Mid/Side */
static void
ms_convert(lame_internal_flags *gfc, int gr)
{
    III_side_info_t *l3_side = &gfc->l3_side;
#if defined(LAME_F64_X86)
    LAME_FLOAT *l = l3_side->tt[gr][0].granule.xr;
    LAME_FLOAT *r = l3_side->tt[gr][1].granule.xr;
    if(gfc->simd.midside) {
        gfc->simd.midside(l, r, SAMPLES_PER_GRANULE);
        return;
    }
#endif
    int     i;
    for (i = 0; i < SAMPLES_PER_GRANULE; ++i) {
        LAME_FLOAT   l, r;
        l = l3_side->tt[gr][0].granule.xr[i];
        r = l3_side->tt[gr][1].granule.xr[i];
        l3_side->tt[gr][0].granule.xr[i] = (l + r) * (LAME_FLOAT) (SQRT2 * 0.5);
        l3_side->tt[gr][1].granule.xr[i] = (l - r) * (LAME_FLOAT) (SQRT2 * 0.5);
    }
}

/************************************************************************
 *
 *      init_outer_loop()
 *  mt 6/99
 *
 *  initializes cod_info, scalefac and xrpow
 *
 *  returns 0 if all energies in xr are zero, else 1
 *
 ************************************************************************/

static void
init_xrpow_core_c(gr_info * const cod_info, LAME_FLOAT xrpow[SAMPLES_PER_GRANULE], int upper, LAME_FLOAT * sum)
{
    int     i;
    LAME_FLOAT   tmp;
    *sum = 0;
    for (i = 0; i <= upper; ++i) {
        tmp = fabs(cod_info->granule.xr[i]);
        *sum += tmp;
        xrpow[i] = sqrt(tmp * sqrt(tmp));

        if (xrpow[i] > cod_info->quant.xrpow_max)
            cod_info->quant.xrpow_max = xrpow[i];
    }
}





void
init_xrpow_core_init(lame_internal_flags * const gfc)
{
    if(!gfc->init_xrpow_core)
        gfc->init_xrpow_core = init_xrpow_core_c;

}



static int
init_xrpow(lame_internal_flags * gfc, gr_info * const cod_info, LAME_FLOAT xrpow[SAMPLES_PER_GRANULE])
{
    LAME_FLOAT   sum = 0;
    int     i;
    int const upper = cod_info->granule.max_nonzero_coeff;

    assert(xrpow != NULL);
    cod_info->quant.xrpow_max = 0;

    /*  check if there is some energy we have to quantize
     *  and calculate xrpow matching our fresh scalefactors
     */
    assert(0 <= upper && upper <= 575);
    memset(&(xrpow[upper]), 0, (SAMPLES_PER_GRANULE - upper) * sizeof(xrpow[0]));


    gfc->init_xrpow_core(cod_info, xrpow, upper, &sum);

    /*  return 1 if we have something to quantize, else 0
     */
    if (sum > (LAME_FLOAT) 1E-20) {
        int     j = 0;
        if (gfc->sv_qnt.substep_shaping & SUBSTEP_HALF_STEP)
            j = 1;

        for (i = 0; i < cod_info->granule.psymax; i++)
            gfc->sv_qnt.pseudohalf[i] = j;

        return 1;
    }

    memset(cod_info->quant.l3_enc, 0, sizeof(cod_info->quant.l3_enc));
    return 0;
}





static void
init_outer_loop(lame_internal_flags const *gfc, gr_info * const cod_info)
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    int     sfb, j;
    /*  initialize fresh cod_info
     */
    cod_info->huffman.part2_3_length = 0;
    cod_info->huffman.big_values = 0;
    cod_info->huffman.count1 = 0;
    cod_info->quant.global_gain = GLOBAL_GAIN_UNITY;
    cod_info->quant.scalefac_compress = 0;
    /* mixed_block_flag, block_type was set in psymodel.c */
    cod_info->huffman.table_select[0] = 0;
    cod_info->huffman.table_select[1] = 0;
    cod_info->huffman.table_select[2] = 0;
    cod_info->quant.subblock_gain[0] = 0;
    cod_info->quant.subblock_gain[1] = 0;
    cod_info->quant.subblock_gain[2] = 0;
    cod_info->quant.subblock_gain[3] = 0; /* this one is always 0 */
    cod_info->huffman.region0_count = 0;
    cod_info->huffman.region1_count = 0;
    cod_info->quant.preflag = 0;
    cod_info->quant.scalefac_scale = 0;
    cod_info->huffman.count1table_select = 0;
    cod_info->quant.part2_length = 0;
    if (cfg->samplerate_out <= 8000) {
      cod_info->granule.sfb_lmax = SBPSY_l_8KHZ;
      cod_info->granule.sfb_smin = SBPSY_s_8KHZ;
      cod_info->granule.psy_lmax = SBPSY_l_8KHZ;
    }
    else {
      cod_info->granule.sfb_lmax = SBPSY_l;
      cod_info->granule.sfb_smin = SBPSY_s;
      cod_info->granule.psy_lmax = gfc->sv_qnt.sfb21_extra ? SBMAX_l : SBPSY_l;
    }
    cod_info->granule.psymax = cod_info->granule.psy_lmax;
    cod_info->granule.sfbmax = cod_info->granule.sfb_lmax;
    cod_info->granule.sfbdivide = 11;
    for (sfb = 0; sfb < SBMAX_l; sfb++) {
        cod_info->granule.width[sfb]
            = gfc->scalefac_band.l[sfb + 1] - gfc->scalefac_band.l[sfb];
        cod_info->granule.window[sfb] = 3; /* which is always 0. */
    }
    if (cod_info->granule.block_type == SHORT_TYPE) {
        LAME_FLOAT   ixwork[SAMPLES_PER_GRANULE];
        LAME_FLOAT  *ix;

        cod_info->granule.sfb_smin = 0;
        cod_info->granule.sfb_lmax = 0;
        if (cod_info->granule.mixed_block_flag) {
            /*
             *  MPEG-1:      sfbs 0-7 long block, 3-12 short blocks
             *  MPEG-2(.5):  sfbs 0-5 long block, 3-12 short blocks
             */
            cod_info->granule.sfb_smin = 3;
            cod_info->granule.sfb_lmax = cfg->mode_gr * 2 + 4;
        }
        if (cfg->samplerate_out <= 8000) {
            cod_info->granule.psymax
                = cod_info->granule.sfb_lmax
                + 3 * (SBPSY_s_8KHZ - cod_info->granule.sfb_smin);
            cod_info->granule.sfbmax
                = cod_info->granule.sfb_lmax + 3 * (SBPSY_s_8KHZ - cod_info->granule.sfb_smin);
        }
        else {
            cod_info->granule.psymax
                = cod_info->granule.sfb_lmax
                + 3 * ((gfc->sv_qnt.sfb21_extra ? SBMAX_s : SBPSY_s) - cod_info->granule.sfb_smin);
            cod_info->granule.sfbmax
                = cod_info->granule.sfb_lmax + 3 * (SBPSY_s - cod_info->granule.sfb_smin);
        }
        cod_info->granule.sfbdivide = cod_info->granule.sfbmax - 18;
        cod_info->granule.psy_lmax = cod_info->granule.sfb_lmax;
        /* re-order the short blocks, for more efficient encoding below */
        /* By Takehiro TOMINAGA */
        /*
           Within each scalefactor band, data is given for successive
           time windows, beginning with window 0 and ending with window 2.
           Within each window, the quantized values are then arranged in
           order of increasing frequency...
         */
        ix = &cod_info->granule.xr[gfc->scalefac_band.l[cod_info->granule.sfb_lmax]];
        memcpy(ixwork, cod_info->granule.xr, sizeof(ixwork));
        for (sfb = cod_info->granule.sfb_smin; sfb < SBMAX_s; sfb++) {
            int const start = gfc->scalefac_band.s[sfb];
            int const end = gfc->scalefac_band.s[sfb + 1];
            int     window, l;
            for (window = 0; window < 3; window++) {
                for (l = start; l < end; l++) {
                    *ix++ = ixwork[3 * l + window];
                }
            }
        }

        j = cod_info->granule.sfb_lmax;
        for (sfb = cod_info->granule.sfb_smin; sfb < SBMAX_s; sfb++) {
            cod_info->granule.width[j] = cod_info->granule.width[j + 1]
                = cod_info->granule.width[j + 2]
                = gfc->scalefac_band.s[sfb + 1] - gfc->scalefac_band.s[sfb];
            cod_info->granule.window[j] = 0;
            cod_info->granule.window[j + 1] = 1;
            cod_info->granule.window[j + 2] = 2;
            j += 3;
        }
    }

    cod_info->huffman.count1bits = 0;
    cod_info->quant.sfb_partition_table = nr_of_sfb_block[0][0];
    cod_info->quant.slen[0] = 0;
    cod_info->quant.slen[1] = 0;
    cod_info->quant.slen[2] = 0;
    cod_info->quant.slen[3] = 0;

    cod_info->granule.max_nonzero_coeff = 575;

    /*  fresh scalefactors are all zero
     */
    memset(cod_info->quant.scalefac, 0, sizeof(cod_info->quant.scalefac));

}



/************************************************************************
 *
 *      bin_search_StepSize()
 *
 *  author/date??
 *
 *  binary step size search
 *  used by outer_loop to get a quantizer step size to start with
 *
 ************************************************************************/

typedef enum {
    BINSEARCH_NONE,
    BINSEARCH_UP,
    BINSEARCH_DOWN
} binsearchDirection_t;

static int
bin_search_StepSize(lame_internal_flags * const gfc, gr_info * const cod_info,
                    int desired_rate, const int ch, const LAME_FLOAT xrpow[SAMPLES_PER_GRANULE])
{
    int     nBits = LARGE_BITS;
    int     last_gain = -1;
    int     CurrentStep = gfc->sv_qnt.CurrentStep[ch];
    int     flag_GoneOver = 0;
    int const start = gfc->sv_qnt.OldValue[ch];
    binsearchDirection_t Direction = BINSEARCH_NONE;
    cod_info->quant.global_gain = start;
    desired_rate -= cod_info->quant.part2_length;

    assert(CurrentStep);
    for (;;) {
        int     step;
        /* At the gain endpoints the search can revisit the same trial.
         * No noise cache is used here, so reuse the immediately prior result. */
        if (last_gain != cod_info->quant.global_gain) {
            nBits = count_bits(gfc, xrpow, cod_info, 0);
            last_gain = cod_info->quant.global_gain;
        }

        if (CurrentStep == 1 || nBits == desired_rate)
            break;      /* nothing to adjust anymore */

        if (nBits > desired_rate) {
            /* increase Quantize_StepSize */
            if (Direction == BINSEARCH_DOWN)
                flag_GoneOver = 1;

            if (flag_GoneOver)
                CurrentStep /= 2;
            Direction = BINSEARCH_UP;
            step = CurrentStep;
        }
        else {
            /* decrease Quantize_StepSize */
            if (Direction == BINSEARCH_UP)
                flag_GoneOver = 1;

            if (flag_GoneOver)
                CurrentStep /= 2;
            Direction = BINSEARCH_DOWN;
            step = -CurrentStep;
        }
        cod_info->quant.global_gain += step;
        if (cod_info->quant.global_gain < 0) {
            cod_info->quant.global_gain = 0;
            flag_GoneOver = 1;
        }
        if (cod_info->quant.global_gain > GLOBAL_GAIN_MAX) {
            cod_info->quant.global_gain = GLOBAL_GAIN_MAX;
            flag_GoneOver = 1;
        }
    }

    assert(cod_info->quant.global_gain >= 0);
    assert(cod_info->quant.global_gain <= GLOBAL_GAIN_MAX);

    while (nBits > desired_rate && cod_info->quant.global_gain < GLOBAL_GAIN_MAX) {
        cod_info->quant.global_gain++;
        nBits = count_bits(gfc, xrpow, cod_info, 0);
    }
    gfc->sv_qnt.CurrentStep[ch] = (start - cod_info->quant.global_gain >= 4) ? 4 : 2;
    gfc->sv_qnt.OldValue[ch] = cod_info->quant.global_gain;
    cod_info->huffman.part2_3_length = nBits;
    return nBits;
}




/************************************************************************
 *
 *      trancate_smallspectrums()
 *
 *  Takehiro TOMINAGA 2002-07-21
 *
 *  trancate smaller nubmers into 0 as long as the noise threshold is allowed.
 *
 ************************************************************************/
static int
floatcompare(const void *v1, const void *v2)
{
    const LAME_FLOAT *const a = v1, *const b = v2;
    if (*a > *b)
        return 1;
    if (*a < *b)
        return -1;
    return 0;
}

static void
trancate_smallspectrums(lame_internal_flags const *gfc,
                        gr_info * const gi, const LAME_FLOAT * const l3_xmin, LAME_FLOAT * const work)
{
    int     sfb, j, width;
    LAME_FLOAT   distort[SFBMAX];
    calc_noise_result dummy;

    if ((!(gfc->sv_qnt.substep_shaping & SUBSTEP_SHORT_BLOCKS)
         && gi->granule.block_type == SHORT_TYPE)
        || gfc->sv_qnt.substep_shaping & SUBSTEP_RESV_FULL)
        return;
    (void) calc_noise(gfc, gi, l3_xmin, distort, &dummy, 0);
    for (j = 0; j < SAMPLES_PER_GRANULE; j++) {
        LAME_FLOAT   xr = 0.0;
        if (gi->quant.l3_enc[j] != 0)
            xr = fabs(gi->granule.xr[j]);
        work[j] = xr;
    }

    j = 0;
    sfb = 8;
    if (gi->granule.block_type == SHORT_TYPE)
        sfb = 6;
    do {
        LAME_FLOAT   allowedNoise, trancateThreshold;
        int     nsame, start;

        width = gi->granule.width[sfb];
        j += width;
        if (distort[sfb] >= 1.0)
            continue;

        qsort(&work[j - width], width, sizeof(LAME_FLOAT), floatcompare);
        if (EQ(work[j - 1], 0.0))
            continue;   /* all zero sfb */

        allowedNoise = (1.0 - distort[sfb]) * l3_xmin[sfb];
        trancateThreshold = 0.0;
        start = 0;
        do {
            LAME_FLOAT   noise;
            for (nsame = 1; start + nsame < width; nsame++)
                if (NEQ(work[start + j - width], work[start + j + nsame - width]))
                    break;

            noise = work[start + j - width] * work[start + j - width] * nsame;
            if (allowedNoise < noise) {
                if (start != 0)
                    trancateThreshold = work[start + j - width - 1];
                break;
            }
            allowedNoise -= noise;
            start += nsame;
        } while (start < width);
        if (EQ(trancateThreshold, 0.0))
            continue;

        do {
            if (fabs(gi->granule.xr[j - width]) <= trancateThreshold)
                gi->quant.l3_enc[j - width] = 0;
        } while (--width > 0);
    } while (++sfb < gi->granule.psymax);

    gi->huffman.part2_3_length = noquant_count_bits(gfc, gi, 0);
}


/*************************************************************************
 *
 *      loop_break()
 *
 *  author/date??
 *
 *  Function: Returns zero if there is a scalefac which has not been
 *            amplified. Otherwise it returns one.
 *
 *************************************************************************/

inline static int
loop_break(const gr_info * const cod_info)
{
    int     sfb;

    for (sfb = 0; sfb < cod_info->granule.sfbmax; sfb++)
        if (cod_info->quant.scalefac[sfb]
            + cod_info->quant.subblock_gain[cod_info->granule.window[sfb]] == 0)
            return 0;

    return 1;
}




/*  mt 5/99:  Function: Improved calc_noise for a single channel   */

/*************************************************************************
 *
 *      quant_compare()
 *
 *  author/date??
 *
 *  several different codes to decide which quantization is better
 *
 *************************************************************************/

static double
penalties(double noise)
{
    return FAST_LOG10(0.368 + 0.632 * noise * noise * noise);
}

static double
get_klemm_noise(const LAME_FLOAT * distort, const gr_info * const gi)
{
    int     sfb;
    double  klemm_noise = 1E-37;
    for (sfb = 0; sfb < gi->granule.psymax; sfb++)
        klemm_noise += penalties(distort[sfb]);

    return Max(1e-20, klemm_noise);
}

inline static int
quant_compare(const int quant_comp,
              const calc_noise_result * const best,
              calc_noise_result * const calc, const gr_info * const gi, const LAME_FLOAT * distort)
{
    /*
       noise is given in decibels (dB) relative to masking thesholds.

       over_noise:  ??? (the previous comment is fully wrong)
       tot_noise:   ??? (the previous comment is fully wrong)
       max_noise:   max quantization noise

     */
    int     better;

    switch (quant_comp) {
    default:
    case 9:{
            if (best->over_count > 0) {
                /* there are distorted sfb */
                better = calc->over_SSD <= best->over_SSD;
                if (calc->over_SSD == best->over_SSD)
                    better = calc->bits < best->bits;
            }
            else {
                /* no distorted sfb */
                better = ((calc->max_noise < 0) &&
                          ((calc->max_noise * 10 + calc->bits) <=
                           (best->max_noise * 10 + best->bits)));
            }
            break;
        }

    case 0:
        better = calc->over_count < best->over_count
            || (calc->over_count == best->over_count && calc->over_noise < best->over_noise)
            || (calc->over_count == best->over_count &&
                EQ(calc->over_noise, best->over_noise) && calc->tot_noise < best->tot_noise);
        break;

    case 8:
        calc->max_noise = get_klemm_noise(distort, gi);
        /* fall through */
    case 1:
        better = calc->max_noise < best->max_noise;
        break;
    case 2:
        better = calc->tot_noise < best->tot_noise;
        break;
    case 3:
        better = (calc->tot_noise < best->tot_noise)
            && (calc->max_noise < best->max_noise);
        break;
    case 4:
        better = (calc->max_noise <= 0.0 && best->max_noise > 0.2)
            || (calc->max_noise <= 0.0 &&
                best->max_noise < 0.0 &&
                best->max_noise > calc->max_noise - 0.2 && calc->tot_noise < best->tot_noise)
            || (calc->max_noise <= 0.0 &&
                best->max_noise > 0.0 &&
                best->max_noise > calc->max_noise - 0.2 &&
                calc->tot_noise < best->tot_noise + best->over_noise)
            || (calc->max_noise > 0.0 &&
                best->max_noise > -0.05 &&
                best->max_noise > calc->max_noise - 0.1 &&
                calc->tot_noise + calc->over_noise < best->tot_noise + best->over_noise)
            || (calc->max_noise > 0.0 &&
                best->max_noise > -0.1 &&
                best->max_noise > calc->max_noise - 0.15 &&
                calc->tot_noise + calc->over_noise + calc->over_noise <
                best->tot_noise + best->over_noise + best->over_noise);
        break;
    case 5:
        better = calc->over_noise < best->over_noise
            || (EQ(calc->over_noise, best->over_noise) && calc->tot_noise < best->tot_noise);
        break;
    case 6:
        better = calc->over_noise < best->over_noise
            || (EQ(calc->over_noise, best->over_noise) &&
                (calc->max_noise < best->max_noise
                 || (EQ(calc->max_noise, best->max_noise) && calc->tot_noise <= best->tot_noise)
                ));
        break;
    case 7:
        better = calc->over_count < best->over_count || calc->over_noise < best->over_noise;
        break;
    }


    if (best->over_count == 0) {
        /*
           If no distorted bands, only use this quantization
           if it is better, and if it uses less bits.
           Unfortunately, part2_3_length is sometimes a poor
           estimator of the final size at low bitrates.
         */
        better = better && calc->bits < best->bits;
    }


    return better;
}



/** \internal \brief 2^(3/8): xrpow grows by this for one scalefactor step when steps are 1.5 dB. */
#define IFQSTEP34_FINE   1.29683955465100964055
/** \internal \brief 2^(3/4): the same when steps are 3 dB (scalefac_scale set). */
#define IFQSTEP34_COARSE 1.68179283050742922612

/**
 * \internal
 * \brief Amplifies the xrpow values of one band, and keeps the largest value
 *        of the granule up to date.
 * \param xr         the first xrpow value of the band.
 * \param width      the number of values in the band.
 * \param amp        the factor.
 * \param xrpow_max  the largest xrpow value of the granule.
 */
static inline void
amp_band(LAME_FLOAT * xr, int width, LAME_FLOAT amp, LAME_FLOAT * xrpow_max)
{
    int     l;

    for (l = 0; l < width; l++) {
        xr[l] *= amp;
        if (xr[l] > *xrpow_max)
            *xrpow_max = xr[l];
    }
}

/*************************************************************************
 *
 *          amp_scalefac_bands()
 *
 *  author/date??
 *
 *  Amplify the scalefactor bands that violate the masking threshold.
 *  See ISO 11172-3 Section C.1.5.4.3.5
 *
 *  distort[] = noise/masking
 *  distort[] > 1   ==> noise is not masked
 *  distort[] < 1   ==> noise is masked
 *  max_dist = maximum value of distort[]
 *
 *  CBR/ABR use the ISO masking rule only. If all noise is masked,
 *  use 95% of the maximum distortion so the search can still advance.
 *
 *************************************************************************/
static void
amp_scalefac_bands(lame_internal_flags * gfc,
                   gr_info * const cod_info, LAME_FLOAT const *distort, LAME_FLOAT xrpow[SAMPLES_PER_GRANULE])
{
    int     j, sfb;
    LAME_FLOAT   ifqstep34, trigger;

    if (cod_info->quant.scalefac_scale == 0) {
        ifqstep34 = IFQSTEP34_FINE;
    }
    else {
        ifqstep34 = IFQSTEP34_COARSE;
    }

    /* compute maximum value of distort[]  */
    trigger = 0;
    for (sfb = 0; sfb < cod_info->granule.sfbmax; sfb++) {
        if (trigger < distort[sfb])
            trigger = distort[sfb];
    }

    if (trigger > 1.0)
        trigger = 1.0;
    else
        trigger *= .95;

    j = 0;
    for (sfb = 0; sfb < cod_info->granule.sfbmax; sfb++) {
        int const width = cod_info->granule.width[sfb];
        j += width;
        if (distort[sfb] < trigger)
            continue;

        if (gfc->sv_qnt.substep_shaping & SUBSTEP_HALF_STEP) {
            gfc->sv_qnt.pseudohalf[sfb] = !gfc->sv_qnt.pseudohalf[sfb];
        }
        cod_info->quant.scalefac[sfb]++;
        amp_band(xrpow + j - width, width, ifqstep34,
                 &cod_info->quant.xrpow_max);

    }
}

/*************************************************************************
 *
 *      inc_scalefac_scale()
 *
 *  Takehiro Tominaga 2000-xx-xx
 *
 *  turns on scalefac scale and adjusts scalefactors
 *
 *************************************************************************/

static void
inc_scalefac_scale(gr_info * const cod_info, LAME_FLOAT xrpow[SAMPLES_PER_GRANULE])
{
    int     j, sfb;

    j = 0;
    for (sfb = 0; sfb < cod_info->granule.sfbmax; sfb++) {
        int const width = cod_info->granule.width[sfb];
        int     s = cod_info->quant.scalefac[sfb];
        if (cod_info->quant.preflag)
            s += pretab[sfb];
        j += width;
        if (s & 1) {
            s++;
            amp_band(xrpow + j - width, width, IFQSTEP34_FINE,
                     &cod_info->quant.xrpow_max);
        }
        cod_info->quant.scalefac[sfb] = s >> 1;
    }
    cod_info->quant.preflag = 0;
    cod_info->quant.scalefac_scale = 1;
}



/*************************************************************************
 *
 *      inc_subblock_gain()
 *
 *  Takehiro Tominaga 2000-xx-xx
 *
 *  increases the subblock gain and adjusts scalefactors
 *
 *************************************************************************/

static int
inc_subblock_gain(const lame_internal_flags * const gfc, gr_info * const cod_info, LAME_FLOAT xrpow[SAMPLES_PER_GRANULE])
{
    int     sfb, window;
    int    *const scalefac = cod_info->quant.scalefac;

    /* subbloc_gain can't do anything in the long block region */
    for (sfb = 0; sfb < cod_info->granule.sfb_lmax; sfb++) {
        if (scalefac[sfb] >= 16)
            return 1;
    }

    for (window = 0; window < 3; window++) {
        int     s1, s2, j;
        s1 = s2 = 0;

        for (sfb = cod_info->granule.sfb_lmax + window; sfb < cod_info->granule.sfbdivide;
             sfb += 3) {
            if (s1 < scalefac[sfb])
                s1 = scalefac[sfb];
        }
        for (; sfb < cod_info->granule.sfbmax; sfb += 3) {
            if (s2 < scalefac[sfb])
                s2 = scalefac[sfb];
        }

        if (s1 < 16 && s2 < 8)
            continue;

        if (cod_info->quant.subblock_gain[window] >= 7)
            return 1;

        /* even though there is no scalefactor for sfb12
         * subblock gain affects upper frequencies too, that's why
         * we have to go up to SBMAX_s
         */
        cod_info->quant.subblock_gain[window]++;
        j = gfc->scalefac_band.l[cod_info->granule.sfb_lmax];
        for (sfb = cod_info->granule.sfb_lmax + window; sfb < cod_info->granule.sfbmax; sfb += 3) {
            LAME_FLOAT   amp;
            int const width = cod_info->granule.width[sfb];
            int     s = scalefac[sfb];
            assert(s >= 0);
            s = s - (4 >> cod_info->quant.scalefac_scale);
            if (s >= 0) {
                scalefac[sfb] = s;
                j += width * 3;
                continue;
            }

            scalefac[sfb] = 0;
            {
                /* s is negative here (the s >= 0 case continued above), so the
                   original s << (scalefac_scale + 1) was a shift of a negative
                   value. The intent is s * 2^(scalefac_scale + 1); expressing it
                   as a multiply by a power of two is defined and value-identical
                   (the small negative s cannot overflow). */
                int const gain
                    = GLOBAL_GAIN_UNITY + s * (1 << (cod_info->quant.scalefac_scale + 1));
                amp = IPOW20(gfc, gain);
            }
            j += width * (window + 1);
            amp_band(xrpow + j - width, width, amp,
                     &cod_info->quant.xrpow_max);
            j += width * (3 - window - 1);
        }

        {
            LAME_FLOAT const amp = IPOW20(gfc, GLOBAL_GAIN_UNITY - 8); /* one subblock gain step */
            j += cod_info->granule.width[sfb] * (window + 1);
            amp_band(xrpow + j - cod_info->granule.width[sfb],
                     cod_info->granule.width[sfb], amp,
                     &cod_info->quant.xrpow_max);
        }
    }
    return 0;
}



/********************************************************************
 *
 *      balance_noise()
 *
 *  Takehiro Tominaga /date??
 *  Robert Hegemann 2000-09-06: made a function of it
 *
 *  amplifies scalefactor bands,
 *   - if all are already amplified returns 0
 *   - if some bands are amplified too much:
 *      * try to increase scalefac_scale
 *      * if already scalefac_scale was set
 *          try on short blocks to increase subblock gain
 *
 ********************************************************************/
inline static int
balance_noise(lame_internal_flags * gfc,
              gr_info * const cod_info, LAME_FLOAT const *distort, LAME_FLOAT xrpow[SAMPLES_PER_GRANULE])
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    int     status;

    amp_scalefac_bands(gfc, cod_info, distort, xrpow);

    /* check to make sure we have not amplified too much
     * loop_break returns 0 if there is an unamplified scalefac
     * scale_bitcount returns 0 if no scalefactors are too large
     */

    status = loop_break(cod_info);

    if (status)
        return 0;       /* all bands amplified */

    /* not all scalefactors have been amplified.  so these
     * scalefacs are possibly valid.  encode them:
     */
    status = scale_bitcount(gfc, cod_info);

    if (!status)
        return 1;       /* amplified some bands not exceeding limits */

    /*  some scalefactors are too large.
     *  lets try setting scalefac_scale=1
     */
    if (cfg->noise_shaping > 1) {
        memset(&gfc->sv_qnt.pseudohalf[0], 0, sizeof(gfc->sv_qnt.pseudohalf));
        if (!cod_info->quant.scalefac_scale) {
            inc_scalefac_scale(cod_info, xrpow);
            status = 0;
        }
        else {
            if (cod_info->granule.block_type == SHORT_TYPE && cfg->subblock_gain > 0) {
                status = inc_subblock_gain(gfc, cod_info, xrpow)
                    || loop_break(cod_info);
            }
        }
    }

    if (!status) {
        status = scale_bitcount(gfc, cod_info);
    }
    return !status;
}



/**
 * \internal
 * \brief Raises the global gain until the granule needs at most \a limit bits.
 *
 * Each step quantizes the granule again and stores its size in
 * part2_3_length. The gain stops one above \a maxggain at most.
 *
 * \param gfc         the encoder.
 * \param xrpow       the spectrum, raised to the power 3/4.
 * \param gi          the granule; its global gain and size change.
 * \param prev_noise  the noise cache of count_bits().
 * \param limit       the most bits the granule may need.
 * \param maxggain    the largest global gain allowed.
 * \return 1 if the granule fits at a gain of \a maxggain or less, else 0.
 */
inline static int
raise_gain_until_fits(lame_internal_flags const *gfc, LAME_FLOAT const *xrpow, gr_info * gi,
                      calc_noise_data * prev_noise, int limit, int maxggain,
                      int reuse_current, int *stable_count1)
{
    int previous_count1 = prev_noise->sfb_count1;

    /* A repeated trial at the same gain can use the existing result only
     * if the previous count did not change the count1-cache boundary. */
    if (!reuse_current)
        gi->huffman.part2_3_length = count_bits(gfc, xrpow, gi, prev_noise);
    while (gi->huffman.part2_3_length > limit && gi->quant.global_gain <= maxggain) {
        gi->quant.global_gain++;
        previous_count1 = prev_noise->sfb_count1;
        gi->huffman.part2_3_length = count_bits(gfc, xrpow, gi, prev_noise);
    }
    if (stable_count1)
        *stable_count1 = previous_count1 == prev_noise->sfb_count1;
    return gi->quant.global_gain <= maxggain;
}


/************************************************************************
 *
 *  outer_loop ()
 *
 *  Function: The outer iteration loop controls the masking conditions
 *  of all scalefactorbands. It computes the best scalefac and
 *  global gain. This module calls the inner iteration loop
 *
 *  mt 5/99 completely rewritten to allow for bit reservoir control,
 *  mid/side channels with L/R or mid/side masking thresholds,
 *  and chooses best quantization instead of last quantization when
 *  no distortion free quantization can be found.
 *
 *  added VBR support mt 5/99
 *
 *  some code shuffle rh 9/00
 ************************************************************************/


static int
outer_loop(lame_internal_flags * gfc, gr_info * const cod_info, const LAME_FLOAT * const l3_xmin, /* allowed distortion */
           LAME_FLOAT xrpow[SAMPLES_PER_GRANULE], /* coloured magnitudes of spectral */
           const int ch, const int targ_bits)
{                       /* maximum allowed bits */
    SessionConfig_t const *const cfg = &gfc->cfg;
    gr_huffman best_huffman;
    gr_quant best_quant;
    int     best_is_current;
    LAME_FLOAT   distort[SFBMAX];
    calc_noise_result best_noise_info;
    int     huff_bits;
    int     better;
    calc_noise_data prev_noise;
    int     best_part2_3_length = 9999999;


    (void) bin_search_StepSize(gfc, cod_info, targ_bits, ch, xrpow);


    memset(&prev_noise, 0, sizeof(calc_noise_data));


    /* compute the distortion in this quantization */
    /* coefficients and thresholds both l/r (or both mid/side) */
    (void) calc_noise(gfc, cod_info, l3_xmin, distort, &best_noise_info, &prev_noise);
    best_noise_info.bits = cod_info->huffman.part2_3_length;


    /* the trials change cod_info in place; the best one so far is kept as
       the two pieces a trial changes */
    best_huffman = cod_info->huffman;
    best_quant = cod_info->quant;
    best_is_current = 1;

    /* BEGIN MAIN LOOP */
    do {
        calc_noise_result noise_info;
        int     maxggain = GLOBAL_GAIN_MAX;
        int     stable_count1;

        /* Check if the last scalefactor band is distorted.
         * in VBR mode we can't get rid of the distortion, so quit now
         * and VBR mode will try again with more bits.
         * (makes a 10% speed increase, the files I tested were
         * binary identical, 2000/05/20 Robert Hegemann)
         * distort[] > 1 means noise > allowed noise
         */
        if (gfc->sv_qnt.sfb21_extra) {
            if (distort[cod_info->granule.sfbmax] > 1.0)
                break;
            if (cod_info->granule.block_type == SHORT_TYPE
                && (distort[cod_info->granule.sfbmax + 1] > 1.0
                    || distort[cod_info->granule.sfbmax + 2] > 1.0))
                break;
        }

        /* try a new scalefactor conbination on cod_info */
        best_is_current = 0;
        if (balance_noise(gfc, cod_info, distort, xrpow) == 0)
            break;
        if (cod_info->quant.scalefac_scale)
            maxggain = GLOBAL_GAIN_MAX - 1; /* global_gain + scalefac_scale stays <= GLOBAL_GAIN_MAX */

        /* inner_loop starts with the initial quantization step computed above
         * and slowly increases until the bits < huff_bits.
         * Thus it is important not to start with too large of an inital
         * quantization step.  Too small is ok, but inner_loop will take longer
         */
        huff_bits = targ_bits - cod_info->quant.part2_length;
        if (huff_bits <= 0)
            break;

        /*  increase quantizer stepsize until needed bits are below maximum
         */
        if (!raise_gain_until_fits(gfc, xrpow, cod_info, &prev_noise, huff_bits, maxggain,
                                   0, &stable_count1))
            break;

        if (best_noise_info.over_count == 0
			) {
            if (!raise_gain_until_fits(gfc, xrpow, cod_info, &prev_noise,
                                       best_part2_3_length, maxggain, stable_count1, 0))
                break;
        }

        /* compute the distortion in this quantization */
        (void) calc_noise(gfc, cod_info, l3_xmin, distort, &noise_info, &prev_noise);
        noise_info.bits = cod_info->huffman.part2_3_length;

        /* check if this quantization is better
         * than our saved quantization */
        if (cod_info->granule.block_type != SHORT_TYPE) /* NORM, START or STOP type */
            better = cfg->quant_comp;
        else
            better = cfg->quant_comp_short;


        better = quant_compare(better, &best_noise_info, &noise_info, cod_info, distort);
        /* Prefer fewer severe mask violations among existing candidates.
         * Preserve C7's bit-budget and its fully masked comparison rule. */
        if(cfg->version == 1 && cfg->quant_comp == 6 &&
           cod_info->granule.block_type == NORM_TYPE && best_noise_info.over_count > 0 &&
           cfg->vbr == vbr_abr) {
            double score = noise_info.over_noise + 0.5 * Max(0.0, noise_info.max_noise)
                           + 0.05 * noise_info.over_count;
            double best_score = best_noise_info.over_noise + 0.5 * Max(0.0, best_noise_info.max_noise)
                                + 0.05 * best_noise_info.over_count;
            better = score < best_score || (EQ(score, best_score) && better);
        }




        /* save data so we can restore this quantization later */
        if (better) {
            best_part2_3_length = cod_info->huffman.part2_3_length;
            best_noise_info = noise_info;
            best_huffman = cod_info->huffman;
            best_quant = cod_info->quant;
            best_is_current = 1;
        }
    }
    while ((cod_info->quant.global_gain + cod_info->quant.scalefac_scale) < GLOBAL_GAIN_MAX);

    if (!best_is_current) {
        cod_info->huffman = best_huffman;
        cod_info->quant = best_quant;
    }
    assert((cod_info->quant.global_gain + cod_info->quant.scalefac_scale) <= GLOBAL_GAIN_MAX);
    /*  finish up
     */
    /*  do the 'substep shaping'
     */
    if (gfc->sv_qnt.substep_shaping & SUBSTEP_TRUNCATE)
        trancate_smallspectrums(gfc, cod_info, l3_xmin, xrpow);

    return best_noise_info.over_count;
}








/************************************************************************
 *
 *      iteration_finish_one()
 *
 *  Robert Hegemann 2000-09-06
 *
 *  update reservoir status after FINAL quantization/bitrate
 *
 ************************************************************************/

static void
iteration_finish_one(lame_internal_flags * gfc, int gr, int ch)
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    III_side_info_t *const l3_side = &gfc->l3_side;
    gr_info *const cod_info = &l3_side->tt[gr][ch];

    /*  try some better scalefac storage
     */
    best_scalefac_store(gfc, gr, ch, l3_side);

    /*  best huffman_divide may save some bits too
     */
    if (cfg->use_best_huffman == 1)
        best_huffman_divide(gfc, cod_info);

    /*  update reservoir status after FINAL quantization/bitrate
     */
    ResvAdjust(gfc, cod_info);
}



/************************************************************************
 *
 *      get_framebits()
 *
 *  Robert Hegemann 2000-09-05
 *
 *  calculates how many bits each bitrate would provide
 *
 ************************************************************************/

static void
get_framebits(lame_internal_flags * gfc, int frameBits[15])
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    EncResult_t *const eov = &gfc->ov_enc;
    int     bitsPerFrame, i;

    eov->bitrate_index = 1;

    for (i = 1; i <= cfg->vbr_max_bitrate_index; i++) {
        eov->bitrate_index = i;
        frameBits[i] = ResvFrameBegin(gfc, &bitsPerFrame);
#if LAME_ENABLE_MP3PRO
        if(gfc->mp3pro_stream && frameBits[i] < 64 * cfg->channels_out)
            frameBits[i] = -1;
#endif
    }
}



/*********************************************************************
 *
 *      VBR_prepare()
 *
 *  2000-09-04 Robert Hegemann
 *
 *  * converts LR to MS coding when necessary
 *  * calculates allowed/adjusted quantization noise amounts
 *  * detects analog silent frames
 *
 *  some remarks:
 *  - lower masking depending on Quality setting
 *  - quality control together with adjusted ATH MDCT scaling
 *    on lower quality setting allocate more noise from
 *    ATH masking, and on higher quality setting allocate
 *    less noise from ATH masking.
 *  - experiments show that going more than 2dB over GPSYCHO's
 *    limits ends up in very annoying artefacts
 *
 *********************************************************************/

/* RH: this one needs to be overhauled sometime */

/**
 * \internal
 * \brief Sets the masking_lower factor of a granule and channel from the
 *        masking adjustment of its block type.
 * \param gfc       the encoder state; receives sv_qnt.masking_lower.
 * \param cod_info  the granule and channel.
 * \param adjust    subtracted from the masking adjustment, in dB.
 */
static void
set_masking_lower(lame_internal_flags * gfc, gr_info const *cod_info, LAME_FLOAT adjust)
{
    LAME_FLOAT   masking_lower_db;

    if (cod_info->granule.block_type != SHORT_TYPE) { /* NORM, START or STOP type */
        masking_lower_db = gfc->sv_qnt.mask_adjust - adjust;
    }
    else {
        masking_lower_db = gfc->sv_qnt.mask_adjust_short - adjust;
    }
    gfc->sv_qnt.masking_lower = pow(10.0, masking_lower_db * 0.1);
}

/**
 * \internal
 * \brief Scales the bit budget of every granule and channel down in
 *        proportion, when their sum is above the limit of the frame.
 * \param cfg       the session; gives the granule and channel counts.
 * \param max_bits  the budgets.
 * \param bits      their sum.
 * \param limit     the bits that the frame can hold.
 */
static void
scale_max_bits(SessionConfig_t const *cfg, int max_bits[2][2], int bits, int limit)
{
    int     gr, ch;

    for (gr = 0; gr < cfg->mode_gr; gr++) {
        for (ch = 0; ch < cfg->channels_out; ch++) {
            if (bits > limit && bits > 0) {
                max_bits[gr][ch] *= limit;
                max_bits[gr][ch] /= bits;
            }
        }
    }
}

static int
VBR_new_prepare(lame_internal_flags * gfc,
                const LAME_FLOAT pe[2][2], const III_psy_ratio ratio[2][2],
                LAME_FLOAT l3_xmin[2][2][SFBMAX], int frameBits[16], int max_bits[2][2],
                int* max_resv)
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    EncResult_t *const eov = &gfc->ov_enc;

    int     gr, ch;
    int     analog_silence = 1;
    int     avg, bits = 0;
    int     maximum_framebits;

    if (!cfg->free_format) {
        eov->bitrate_index = cfg->vbr_max_bitrate_index;
        (void) ResvFrameBegin(gfc, &avg);
        *max_resv = gfc->sv_enc.ResvMax;

        get_framebits(gfc, frameBits);
        maximum_framebits = frameBits[cfg->vbr_max_bitrate_index];
    }
    else {
        eov->bitrate_index = 0;
        maximum_framebits = ResvFrameBegin(gfc, &avg);
        frameBits[0] = maximum_framebits;
        *max_resv = gfc->sv_enc.ResvMax;
    }

    for (gr = 0; gr < cfg->mode_gr; gr++) {
        (void) on_pe(gfc, pe, max_bits[gr], avg, gr, 0);
        if (gfc->ov_enc.mode_ext == MPG_MD_MS_LR) {
            ms_convert(gfc, gr);
        }
        for (ch = 0; ch < cfg->channels_out; ++ch) {
            gr_info *const cod_info = &gfc->l3_side.tt[gr][ch];

            gfc->sv_qnt.masking_lower = pow(10.0, gfc->sv_qnt.mask_adjust * 0.1);

            init_outer_loop(gfc, cod_info);
            if (0 != calc_xmin(gfc, &ratio[gr][ch], cod_info, l3_xmin[gr][ch]))
                analog_silence = 0;

            bits += max_bits[gr][ch];
        }
    }
    scale_max_bits(cfg, max_bits, bits, maximum_framebits);
    if (analog_silence) {
        *max_resv = 0;
    }
    return analog_silence;
}



void
VBR_new_iteration_loop(lame_internal_flags * gfc, const LAME_FLOAT pe[2][2],
                       LAME_UNUSED const LAME_FLOAT ms_ener_ratio[2], const III_psy_ratio ratio[2][2])
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    EncResult_t *const eov = &gfc->ov_enc;
    LAME_FLOAT   l3_xmin[2][2][SFBMAX];

    LAME_FLOAT   xrpow[2][2][SAMPLES_PER_GRANULE];
    int     frameBits[16];
    int     used_bits;
    int     max_bits[2][2];
    int     ch, gr, analog_silence, pad;
    III_side_info_t *const l3_side = &gfc->l3_side;

    const LAME_FLOAT (*const_l3_xmin)[2][SFBMAX] = (const LAME_FLOAT (*)[2][SFBMAX])l3_xmin;
    const LAME_FLOAT (*const_xrpow)[2][SAMPLES_PER_GRANULE] = (const LAME_FLOAT (*)[2][SAMPLES_PER_GRANULE])xrpow;
    const int (*const_max_bits)[2] = (const int (*)[2])max_bits;


    memset(xrpow, 0, sizeof(xrpow));

    analog_silence = VBR_new_prepare(gfc, pe, ratio, l3_xmin, frameBits, max_bits, &pad);

    for (gr = 0; gr < cfg->mode_gr; gr++) {
        for (ch = 0; ch < cfg->channels_out; ch++) {
            gr_info *const cod_info = &l3_side->tt[gr][ch];

            /*  init_outer_loop sets up cod_info, scalefac and xrpow
             */
            if (0 == init_xrpow(gfc, cod_info, xrpow[gr][ch])) {
                max_bits[gr][ch] = 0; /* silent granule needs no bits */
            }
        }               /* for ch */
    }                   /* for gr */

    /*  quantize granules with lowest possible number of bits
     */

    used_bits = VBR_encode_frame(gfc, const_xrpow, const_l3_xmin, const_max_bits);



    if (!cfg->free_format) {
        int     i, j;

        /*  find lowest bitrate able to hold used bits
         */
        if (analog_silence && !cfg->enforce_min_bitrate) {
            /*  we detected analog silence and the user did not specify
             *  any hard framesize limit, so start with smallest possible frame
             */
            i = 1;
        }
        else {
            i = cfg->vbr_min_bitrate_index;
        }

        for (; i < cfg->vbr_max_bitrate_index; i++) {
            if (used_bits <= frameBits[i]) 
                break;
        }
        if (i > cfg->vbr_max_bitrate_index) {
            i = cfg->vbr_max_bitrate_index;
        }
        if (pad > 0) {
            for (j = cfg->vbr_max_bitrate_index; j > i; --j) {
                int const unused = frameBits[j] - used_bits;
                if (unused <= pad) 
                    break;
            }
            eov->bitrate_index = j;
        }
        else {
            eov->bitrate_index = i;
        }
    }
    else {
        eov->bitrate_index = 0;
    }
    if (used_bits <= frameBits[eov->bitrate_index]) {
        /* update Reservoire status */
        int     mean_bits, fullframebits;
        fullframebits = ResvFrameBegin(gfc, &mean_bits);

        assert(used_bits <= fullframebits);
        for (gr = 0; gr < cfg->mode_gr; gr++) {
            for (ch = 0; ch < cfg->channels_out; ch++) {
                gr_info const *const cod_info = &l3_side->tt[gr][ch];
                ResvAdjust(gfc, cod_info);
            }
        }
        ResvFrameEnd(gfc, mean_bits);
    }
    else {
        /* SHOULD NOT HAPPEN INTERNAL ERROR
         */
        ERRORF(gfc, "INTERNAL ERROR IN VBR NEW CODE, please send bug report\n");
        gfc->sv_enc.internal_error = 1;
    }
}





/********************************************************************
 *
 *  calc_target_bits()
 *
 *  calculates target bits for ABR encoding
 *
 *  mt 2000/05/31
 *
 ********************************************************************/

static void
calc_target_bits(lame_internal_flags * gfc,
                 const LAME_FLOAT pe[2][2],
                 LAME_FLOAT const ms_ener_ratio[2],
                 int targ_bits_out[2][2], int *analog_silence_bits_out,
                 int *max_frame_bits_out)
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    EncResult_t *const eov = &gfc->ov_enc;
    III_side_info_t const *const l3_side = &gfc->l3_side;
    LAME_FLOAT   res_factor;
    int     gr, ch, totbits, mean_bits;
    int     framesize = SAMPLES_PER_GRANULE * cfg->mode_gr;
    int     max_frame_bits=0, analog_silence_bits=0, targ_bits[2][2]={0};

    eov->bitrate_index = cfg->vbr_max_bitrate_index;
    max_frame_bits = ResvFrameBegin(gfc, &mean_bits);

    eov->bitrate_index = 1;
    mean_bits = getframebits(gfc) - cfg->sideinfo_len * 8;
    analog_silence_bits = mean_bits / (cfg->mode_gr * cfg->channels_out);

    mean_bits = cfg->vbr_avg_bitrate_kbps * framesize * 1000;
    if (gfc->sv_qnt.substep_shaping & SUBSTEP_TRUNCATE)
        mean_bits *= 1.09;
    mean_bits /= cfg->samplerate_out;
    mean_bits -= cfg->sideinfo_len * 8;
    mean_bits /= (cfg->mode_gr * cfg->channels_out);

    /*
       res_factor is the percentage of the target bitrate that should
       be used on average.  the remaining bits are added to the
       bitreservoir and used for difficult to encode frames.

       Since we are tracking the average bitrate, we should adjust
       res_factor "on the fly", increasing it if the average bitrate
       is greater than the requested bitrate, and decreasing it
       otherwise.  Reasonable ranges are from .9 to 1.0

       Until we get the above suggestion working, we use the following
       tuning:
       compression ratio    res_factor
       5.5  (256kbps)         1.0      no need for bitreservoir
       11   (128kbps)         .93      7% held for reservoir

       with linear interpolation for other values.

     */
    res_factor = .93 + .07 * (11.0 - cfg->compression_ratio) / (11.0 - 5.5);
    if (res_factor < .90)
        res_factor = .90;
    if (res_factor > 1.00)
        res_factor = 1.00;

    for (gr = 0; gr < cfg->mode_gr; gr++) {
        int     sum = 0;
        for (ch = 0; ch < cfg->channels_out; ch++) {
            targ_bits[gr][ch] = res_factor * mean_bits;

            if (pe[gr][ch] > 700) {
                int     add_bits = bits_in_range((pe[gr][ch] - 700) / 1.4, 0, mean_bits * 3 / 2);

                gr_info const *const cod_info = &l3_side->tt[gr][ch];

                /* short blocks use a little extra, no matter what the pe */
                if (cod_info->granule.block_type == SHORT_TYPE) {
                    if (add_bits < mean_bits / 2)
                        add_bits = mean_bits / 2;
                }
                /* at most increase bits by 1.5*average */
                if (add_bits > mean_bits * 3 / 2)
                    add_bits = mean_bits * 3 / 2;
                else if (add_bits < 0)
                    add_bits = 0;

                targ_bits[gr][ch] += add_bits;
            }
            if (targ_bits[gr][ch] > MAX_BITS_PER_CHANNEL) {
                targ_bits[gr][ch] = MAX_BITS_PER_CHANNEL;
            }
            sum += targ_bits[gr][ch];
        }               /* for ch */
        if (sum > MAX_BITS_PER_GRANULE) {
            for (ch = 0; ch < cfg->channels_out; ++ch) {
                targ_bits[gr][ch] *= MAX_BITS_PER_GRANULE;
                targ_bits[gr][ch] /= sum;
            }
        }
    }                   /* for gr */

    if (gfc->ov_enc.mode_ext == MPG_MD_MS_LR)
        for (gr = 0; gr < cfg->mode_gr; gr++) {
            reduce_side(targ_bits[gr], ms_ener_ratio[gr], mean_bits * cfg->channels_out,
                        MAX_BITS_PER_GRANULE);
        }

    /*  sum target bits
     */
    totbits = 0;
    for (gr = 0; gr < cfg->mode_gr; gr++) {
        for (ch = 0; ch < cfg->channels_out; ch++) {
            if (targ_bits[gr][ch] > MAX_BITS_PER_CHANNEL)
                targ_bits[gr][ch] = MAX_BITS_PER_CHANNEL;
            totbits += targ_bits[gr][ch];
        }
    }

    /*  repartion target bits if needed
     */
    if (totbits > max_frame_bits && max_frame_bits > 0) {
        int const act_totbits = totbits;
        totbits = 0;
        for (gr = 0; gr < cfg->mode_gr; gr++) {
            for (ch = 0; ch < cfg->channels_out; ch++) {
                targ_bits[gr][ch] *= max_frame_bits;
                targ_bits[gr][ch] /= act_totbits;
                totbits += targ_bits[gr][ch];
            }
        }
    }
    assert( totbits <= max_frame_bits );

    /*  set output arguments
     */
    for (gr = 0; gr < cfg->mode_gr; gr++) {
        for (ch = 0; ch < cfg->channels_out; ch++) {
            int const gr_ch_bits = targ_bits[gr][ch];
            targ_bits_out[gr][ch] = gr_ch_bits;
            if (analog_silence_bits > gr_ch_bits)
                analog_silence_bits = gr_ch_bits;
        }
    }
    *analog_silence_bits_out = analog_silence_bits;
    *max_frame_bits_out = max_frame_bits;
}






/********************************************************************
 *
 *  ABR_iteration_loop()
 *
 *  encode a frame with a disired average bitrate
 *
 *  mt 2000/05/31
 *
 ********************************************************************/

void
ABR_iteration_loop(lame_internal_flags * gfc, const LAME_FLOAT pe[2][2],
                   const LAME_FLOAT ms_ener_ratio[2], const III_psy_ratio ratio[2][2])
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    EncResult_t *const eov = &gfc->ov_enc;
    LAME_FLOAT   l3_xmin[SFBMAX];
    LAME_FLOAT   xrpow[SAMPLES_PER_GRANULE];
    int     targ_bits[2][2];
    int     mean_bits, max_frame_bits;
    int     ch, gr, ath_over;
    int     analog_silence_bits;
    gr_info *cod_info;
    III_side_info_t *const l3_side = &gfc->l3_side;

#if LAME_ENABLE_MP3PRO
    if(gfc->mp3pro_stream) {
        if(mp3pro_abr_select_frame(gfc) < 0) {
            gfc->sv_enc.internal_error = 1;
            return;
        }
        CBR_iteration_loop(gfc, pe, ms_ener_ratio, ratio);
        return;
    }
#endif
    mean_bits = 0;

    calc_target_bits(gfc, pe, ms_ener_ratio, targ_bits, &analog_silence_bits, &max_frame_bits);

    /*  encode granules
     */
    for (gr = 0; gr < cfg->mode_gr; gr++) {

        if (gfc->ov_enc.mode_ext == MPG_MD_MS_LR) {
            ms_convert(gfc, gr);
        }
        for (ch = 0; ch < cfg->channels_out; ch++) {
            cod_info = &l3_side->tt[gr][ch];
            set_masking_lower(gfc, cod_info, 0);


            /*  cod_info, scalefac and xrpow get initialized in init_outer_loop
             */
            init_outer_loop(gfc, cod_info);
            if (init_xrpow(gfc, cod_info, xrpow)) {
                /*  xr contains energy we will have to encode
                 *  calculate the masking abilities
                 *  find some good quantization in outer_loop
                 */
                ath_over = calc_xmin(gfc, &ratio[gr][ch], cod_info, l3_xmin);
                if (0 == ath_over) /* analog silence */
                    targ_bits[gr][ch] = analog_silence_bits;

                (void) outer_loop(gfc, cod_info, l3_xmin, xrpow, ch, targ_bits[gr][ch]);
            }
            iteration_finish_one(gfc, gr, ch);
            assert(cod_info->huffman.part2_3_length <= MAX_BITS_PER_CHANNEL);
            assert(cod_info->huffman.part2_3_length <= targ_bits[gr][ch]);
        }               /* ch */
    }                   /* gr */

    /*  find a bitrate which can refill the resevoir to positive size.
     */
    for (eov->bitrate_index = cfg->vbr_min_bitrate_index;
         eov->bitrate_index <= cfg->vbr_max_bitrate_index; eov->bitrate_index++) {
        if (ResvFrameBegin(gfc, &mean_bits) >= 0)
            break;
    }
    assert(eov->bitrate_index <= cfg->vbr_max_bitrate_index);

    ResvFrameEnd(gfc, mean_bits);
}






/************************************************************************
 *
 *      CBR_iteration_loop()
 *
 *  author/date??
 *
 *  encodes one frame of MP3 data with constant bitrate
 *
 ************************************************************************/

void
CBR_iteration_loop(lame_internal_flags * gfc, const LAME_FLOAT pe[2][2],
                   const LAME_FLOAT ms_ener_ratio[2], const III_psy_ratio ratio[2][2])
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    LAME_FLOAT   l3_xmin[SFBMAX];
    LAME_FLOAT   xrpow[SAMPLES_PER_GRANULE];
    int     targ_bits[2];
    int     mean_bits, max_bits;
    int     gr, ch;
    III_side_info_t *const l3_side = &gfc->l3_side;
    gr_info *cod_info;

    (void) ResvFrameBegin(gfc, &mean_bits);

    /* quantize! */
    for (gr = 0; gr < cfg->mode_gr; gr++) {

        /*  calculate needed bits
         */
        max_bits = on_pe(gfc, pe, targ_bits, mean_bits, gr, gr);

        if (gfc->ov_enc.mode_ext == MPG_MD_MS_LR) {
            ms_convert(gfc, gr);
            reduce_side(targ_bits, ms_ener_ratio[gr], mean_bits, max_bits);
        }

        for (ch = 0; ch < cfg->channels_out; ch++) {
            cod_info = &l3_side->tt[gr][ch];
            set_masking_lower(gfc, cod_info, 0);

            /*  init_outer_loop sets up cod_info, scalefac and xrpow
             */
            init_outer_loop(gfc, cod_info);
            if (init_xrpow(gfc, cod_info, xrpow)) {
                /*  xr contains energy we will have to encode
                 *  calculate the masking abilities
                 *  find some good quantization in outer_loop
                 */
                (void) calc_xmin(gfc, &ratio[gr][ch], cod_info, l3_xmin);
                (void) outer_loop(gfc, cod_info, l3_xmin, xrpow, ch, targ_bits[ch]);
            }

            iteration_finish_one(gfc, gr, ch);
            assert(cod_info->huffman.part2_3_length <= MAX_BITS_PER_CHANNEL);
            assert(cod_info->huffman.part2_3_length <= targ_bits[ch]);
        }               /* for ch */
    }                   /* for gr */

    ResvFrameEnd(gfc, mean_bits);
}
