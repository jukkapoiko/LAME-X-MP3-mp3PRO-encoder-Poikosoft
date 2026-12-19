/* Exercise active per-instance VBR noise reduction, including all tail lengths. */
#ifdef HAVE_CONFIG_H
#include "config.h"
#endif
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "lame.h"
#include "machine.h"
#include "encoder.h"
#include "util.h"
#include "lame_global_flags.h"
#include "float64_quantize.h"

int main(void)
{
    const char *tiers[] = { "none", "sse2", "avx", "avx2" };
    unsigned int tested = 0;
    for (unsigned int t = 0; t < sizeof(tiers) / sizeof(tiers[0]); ++t) {
        lame_t g = lame_init();
        LAME_FLOAT xr[576 + 8], xr34[576 + 8];
        if (!g) return 1;
        if (lame_set_vector_routines(g, tiers[t]) != 0) {
            lame_close(g);
            continue;
        }
        if (lame_set_VBR(g, vbr_mtrh) != 0 || lame_init_params(g) != 0) return 1;
        quantizer_tables_t *tables = &g->internal_flags->qtables;
        vector_impl_t impl = vector_implementation(g->internal_flags);
        for (int i = 0; i < PRECALC_SIZE; ++i) {
            tables->q64_boundary[i] = (LAME_FLOAT)i + (LAME_FLOAT)(0.25 + 0.125 * (i % 5));
            tables->pow43[i] = (LAME_FLOAT)pow((double)i, 4.0 / 3.0);
        }
        for (unsigned int k = 0; k < 3; ++k) {
            LAME_FLOAT step = (LAME_FLOAT)(k == 0 ? 1 : k == 1 ? 0.5 : 2);
            LAME_FLOAT step34 = (LAME_FLOAT)(k == 0 ? 1 : k == 1 ? 2 : 0.5);
            double reference = 0;
            for (unsigned int i = 0; i < 576 + 8; ++i) {
                unsigned int q = i % 7 == 0 ? IXMAX_VAL : (i * 131u) % IXMAX_VAL;
                LAME_FLOAT v = (LAME_FLOAT)q + (LAME_FLOAT)(0.125 * (i % 8));
                xr34[i] = v / step34;
                xr[i] = (LAME_FLOAT)((i % 2 ? -1 : 1) * ((i * 13) % 197 + 0.625));
            }
            for (unsigned int n = 0; n <= 576; ++n) {
                if (n) {
                    LAME_FLOAT x = xr34[n - 1] * step34;
                    int q = (int)x;
                    q += x >= tables->q64_boundary[q];
                    double d = fabs((double)xr[n - 1]) - (double)step * tables->pow43[q];
                    reference += d * d;
                }
                double actual = q64_noise_table(xr, xr34, n, step, step34, impl, tables);
                double tolerance = (LAME_USE_FLOAT32 ? 1e-4 : 1e-12) * fmax(reference, 1.0);
                if (!(fabs(actual - reference) <= tolerance)) {
                    fprintf(stderr, "%s length %u: %.17g != %.17g\n", tiers[t], n, actual, reference);
                    return 1;
                }
            }
        }
        ++tested;
        printf("noise %s PASS\n", tiers[t]);
        lame_close(g);
    }
    return tested == 0;
}
