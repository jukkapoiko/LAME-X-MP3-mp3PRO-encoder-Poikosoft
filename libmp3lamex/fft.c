/*
** FFT and FHT routines
**  Copyright 1988, 1993; Ron Mayer
**      Copyright (c) 1999-2000 Takehiro Tominaga
**
**  fht(fz,n);
**      Does a hartley transform of "n" points in the array "fz".
**
** NOTE: This routine uses at least 2 patented algorithms, and may be
**       under the restrictions of a bunch of different organizations.
**       Although I wrote it completely myself; it is kind of a derivative
**       of a routine I once authored and released under the GPL, so it
**       may fall under the free software foundation's restrictions;
**       it was worked on as a Stanford Univ project, so they claim
**       some rights to it; it was further optimized at work here, so
**       I think this company claims parts of it.  The patents are
**       held by R. Bracewell (the FHT algorithm) and O. Buneman (the
**       trig generator), both at Stanford Univ.
**       If it were up to me, I'd say go do whatever you want with it;
**       but it would be polite to give credit to the following people
**       if you use this anywhere:
**           Euler     - probable inventor of the fourier transform.
**           Gauss     - probable inventor of the FFT.
**           Hartley   - probable inventor of the hartley transform.
**           Buneman   - for a really cool trig generator
**           Mayer(me) - for authoring this particular version and
**                       including all the optimizations in one package.
**       Thanks,
**       Ron Mayer; mayer@acuson.com
** and added some optimization by
**           Mather    - idea of using lookup table
**           Takehiro  - some dirty hack for speed up
*/

/* $Id$ */

/*
 LAME-X | LAME extended MP3 encoder 
 Modified by Jukka Poikolainen / Poikosoft / https://www.poikosoft.com
 Modifications Copyright(c) Jukka Poikolainen & Poikosoft
*/

#ifdef HAVE_CONFIG_H
# include <config.h>
#endif

#include "lame.h"
#include "machine.h"
#include "encoder.h"
#include "util.h"
#include "fft.h"
#include "fft_pvt.h"
#include "quantize_pvt.h"
#include "float64_quantize.h"

#include "vector/lame_intrin.h"



/** \internal \brief The number of passes after the first: 1024 = 4^5. */
#define TRI_SIZE (5-1)

/**
 * \internal
 * \brief The cosine and the sine of the rotation step of each pass after the
 *        first.
 */
static const LAME_FLOAT costab[TRI_SIZE * 2] = {
    9.238795325112867e-01, 3.826834323650898e-01,
    9.951847266721969e-01, 9.801714032956060e-02,
    9.996988186962042e-01, 2.454122852291229e-02,
    9.999811752826011e-01, 6.135884649154475e-03
};

static void
fht(LAME_FLOAT * fz, int n, const LAME_FLOAT rotation[4][FHT_ROTATIONS])
{
    int     k4, offset = 0;
    LAME_FLOAT  *fi, *gi;
    LAME_FLOAT const *fn;

    n <<= 1;            /* callers pass half the transform length */
    fn = fz + n;
    k4 = 4;
    do {
        int     i, k1, k2, k3, kx;
        kx = k4 >> 1;
        k1 = k4;
        k2 = k4 << 1;
        k3 = k2 + k1;
        k4 = k2 << 1;
        fht_pass_head(fz, fn, k1, k2, k3, k4, kx);
        for (i = 1; i < kx; i++) {
            int const j = offset + i - 1;
            LAME_FLOAT const c1 = rotation[0][j], s1 = rotation[1][j];
            LAME_FLOAT const c2 = rotation[2][j], s2 = rotation[3][j];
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


static const unsigned char rv_tbl[] = {
    0x00, 0x80, 0x40, 0xc0, 0x20, 0xa0, 0x60, 0xe0,
    0x10, 0x90, 0x50, 0xd0, 0x30, 0xb0, 0x70, 0xf0,
    0x08, 0x88, 0x48, 0xc8, 0x28, 0xa8, 0x68, 0xe8,
    0x18, 0x98, 0x58, 0xd8, 0x38, 0xb8, 0x78, 0xf8,
    0x04, 0x84, 0x44, 0xc4, 0x24, 0xa4, 0x64, 0xe4,
    0x14, 0x94, 0x54, 0xd4, 0x34, 0xb4, 0x74, 0xf4,
    0x0c, 0x8c, 0x4c, 0xcc, 0x2c, 0xac, 0x6c, 0xec,
    0x1c, 0x9c, 0x5c, 0xdc, 0x3c, 0xbc, 0x7c, 0xfc,
    0x02, 0x82, 0x42, 0xc2, 0x22, 0xa2, 0x62, 0xe2,
    0x12, 0x92, 0x52, 0xd2, 0x32, 0xb2, 0x72, 0xf2,
    0x0a, 0x8a, 0x4a, 0xca, 0x2a, 0xaa, 0x6a, 0xea,
    0x1a, 0x9a, 0x5a, 0xda, 0x3a, 0xba, 0x7a, 0xfa,
    0x06, 0x86, 0x46, 0xc6, 0x26, 0xa6, 0x66, 0xe6,
    0x16, 0x96, 0x56, 0xd6, 0x36, 0xb6, 0x76, 0xf6,
    0x0e, 0x8e, 0x4e, 0xce, 0x2e, 0xae, 0x6e, 0xee,
    0x1e, 0x9e, 0x5e, 0xde, 0x3e, 0xbe, 0x7e, 0xfe
};

/**
 * \internal
 * \brief The first radix-4 butterfly of the transform, on four windowed input
 *        samples.
 * \param x   receives the four outputs.
 * \param a   the first windowed sample.
 * \param b   the sample paired with \a a.
 * \param c   the third windowed sample.
 * \param d   the sample paired with \a c.
 */
static inline void
butterfly4(LAME_FLOAT * x, LAME_FLOAT a, LAME_FLOAT b, LAME_FLOAT c, LAME_FLOAT d)
{
    LAME_FLOAT const f1 = a - b;
    LAME_FLOAT const f0 = a + b;
    LAME_FLOAT const f3 = c - d;
    LAME_FLOAT const f2 = c + d;

    x[0] = f0 + f2;
    x[2] = f0 - f2;
    x[1] = f1 + f3;
    x[3] = f1 - f3;
}

void
fft_short(lame_internal_flags const *const gfc,
          LAME_FLOAT x_real[3][BLKSIZE_s], int chn, const sample_t *const buffer[2])
{
    LAME_FLOAT const *const w = gfc->cd_psy->window_s;
    int     i;
    int     j;
    int     b;

    for (b = 0; b < 3; b++) {
        LAME_FLOAT  *x = &x_real[b][BLKSIZE_s / 2];
        int const k = (SAMPLES_PER_GRANULE / 3) * (b + 1);
        sample_t const *const s = buffer[chn] + k;
        j = BLKSIZE_s / 8 - 1;
        do {
            i = rv_tbl[j << 2];
            x -= 4;
            butterfly4(x, w[i] * s[i], w[0x7f - i] * s[i + 0x80],
                       w[i + 0x40] * s[i + 0x40], w[0x3f - i] * s[i + 0xc0]);
            butterfly4(x + BLKSIZE_s / 2, w[i + 0x01] * s[i + 0x01], w[0x7e - i] * s[i + 0x81],
                       w[i + 0x41] * s[i + 0x41], w[0x3e - i] * s[i + 0xc1]);
        } while (--j >= 0);

        gfc->fft_fht(x, BLKSIZE_s / 2, gfc->cd_psy->fft_rotation); /* fht() takes half the length */
    }
}

void
fft_long(lame_internal_flags const *const gfc,
         LAME_FLOAT x[BLKSIZE], int chn, const sample_t *const buffer[2])
{
    LAME_FLOAT const *const w = gfc->cd_psy->window;
    sample_t const *const s = buffer[chn];
    int     i;
    int     jj = BLKSIZE / 8 - 1;
    x += BLKSIZE / 2;

    do {
        i = rv_tbl[jj];
        x -= 4;
        butterfly4(x, w[i] * s[i], w[i + 0x200] * s[i + 0x200],
                   w[i + 0x100] * s[i + 0x100], w[i + 0x300] * s[i + 0x300]);
        butterfly4(x + BLKSIZE / 2, w[i + 0x001] * s[i + 0x001], w[i + 0x201] * s[i + 0x201],
                   w[i + 0x101] * s[i + 0x101], w[i + 0x301] * s[i + 0x301]);
    } while (--jj >= 0);

    gfc->fft_fht(x, BLKSIZE / 2, gfc->cd_psy->fft_rotation); /* fht() takes half the length */
}

/**
 * \internal
 * \brief Build the analysis windows and select the transform implementation.
 *
 * Two windows, because the psychoacoustic model analyzes at two time
 * resolutions: a Blackman window over the long block, and a Hann window over
 * each short sub-block.
 *
 * \todo Measure whether the long-block window matters. A comment in this file
 *       says the choice makes no real difference, but no measurement is
 *       known. The windows differ a lot in how much a strong component leaks
 *       into neighboring bins. The model estimates tonality from the ratio of
 *       the peak of a band to its mean. So the window affects the tonality
 *       estimate and every threshold computed from it.
 */
void
init_fft(lame_internal_flags * const gfc)
{
    int     i;

    /* The type of window used here will make no real difference, but */
    /* in the interest of merging nspsytune stuff - switch to blackman window */
    for (i = 0; i < BLKSIZE; i++)
        /* blackman window */
        gfc->cd_psy->window[i] = 0.42 - 0.5 * cos(2 * PI * (i + .5) / BLKSIZE) +
            0.08 * cos(4 * PI * (i + .5) / BLKSIZE);

    for (i = 0; i < BLKSIZE_s / 2; i++)
        gfc->cd_psy->window_s[i] = 0.5 * (1.0 - cos(2.0 * PI * (i + 0.5) / BLKSIZE_s));

    /* Generate the original recurrence once, at the selected precision.
     * The short transform uses the first three stages of the same table. */
    {
        int offset = 0;
        for (int pass = 0, kx = 2; pass < TRI_SIZE; ++pass, kx *= 4) {
            const LAME_FLOAT *tri = costab + 2 * pass;
            LAME_FLOAT c1 = tri[0], s1 = tri[1];
            for (int j = 1; j < kx; ++j) {
                LAME_FLOAT const oldc = c1;
                gfc->cd_psy->fft_rotation[0][offset] = c1;
                gfc->cd_psy->fft_rotation[1][offset] = s1;
                gfc->cd_psy->fft_rotation[2][offset] = 1 - (2 * s1) * s1;
                gfc->cd_psy->fft_rotation[3][offset] = (2 * s1) * c1;
                ++offset;
                c1 = oldc * tri[0] - s1 * tri[1];
                s1 = oldc * tri[1] + s1 * tri[0];
            }
        }
        assert(offset <= FHT_ROTATIONS);
    }

    if(!gfc->fft_fht)
        gfc->fft_fht = fht;

}
