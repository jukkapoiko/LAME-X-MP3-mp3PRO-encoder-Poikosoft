/*
**  Fast Hartley transform, the part shared by its C and SSE2 forms
**  Copyright 1988, 1993; Ron Mayer
**      Copyright (c) 1999-2000 Takehiro Tominaga
**
**  The notice at the top of fft.c applies to this file.
*/

/**
 * \file
 * \internal
 * \brief Initial butterflies shared by scalar and SIMD Hartley transforms.
 */

 /*
 LAME-X | LAME extended MP3 encoder
 Modified by Jukka Poikolainen / Poikosoft / https://www.poikosoft.com
 Modifications Copyright(c) Jukka Poikolainen & Poikosoft
*/

#ifndef LAME_FFT_PVT_H
#define LAME_FFT_PVT_H

#include "machine.h"
#include "util.h"

/**
 * \internal
 * \brief The radix-4 butterflies at offset 0 and at offset kx of every block of
 *        one pass, the part of the pass that needs no rotation.
 * \param fz  the transform data.
 * \param fn  the end of the data.
 * \param k1  the distance of the second input of a butterfly.
 * \param k2  the distance of the third input.
 * \param k3  the distance of the fourth input.
 * \param k4  the block size of the pass.
 * \param kx  the offset of the second butterfly in a block.
 */
static inline void
fht_pass_head(LAME_FLOAT * fz, LAME_FLOAT const *fn, int k1, int k2, int k3, int k4, int kx)
{
    LAME_FLOAT  *fi = fz;
    LAME_FLOAT  *gi = fi + kx;

    do {
        LAME_FLOAT   f0, f1, f2, f3;
        f1 = fi[0] - fi[k1];
        f0 = fi[0] + fi[k1];
        f3 = fi[k2] - fi[k3];
        f2 = fi[k2] + fi[k3];
        fi[k2] = f0 - f2;
        fi[0] = f0 + f2;
        fi[k3] = f1 - f3;
        fi[k1] = f1 + f3;
        f1 = gi[0] - gi[k1];
        f0 = gi[0] + gi[k1];
        f3 = SQRT2 * gi[k3];
        f2 = SQRT2 * gi[k2];
        gi[k2] = f0 - f2;
        gi[0] = f0 + f2;
        gi[k3] = f1 - f3;
        gi[k1] = f1 + f3;
        gi += k4;
        fi += k4;
    } while (fi < fn);
}

#endif /* LAME_FFT_PVT_H */
