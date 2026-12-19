/* Exercise the active per-instance quantizer dispatch, not retired SIMD kernels. */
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
        LAME_FLOAT xr[576 + 8];
        int ix[576 + 8];
        if (!g) return 1;
        if (lame_set_vector_routines(g, tiers[t]) != 0) {
            lame_close(g);
            continue;
        }
        if (lame_init_params(g) != 0) return 1;
        quantizer_tables_t *tables = &g->internal_flags->qtables;
        vector_impl_t impl = vector_implementation(g->internal_flags);
        for (int i = 0; i < PRECALC_SIZE; ++i)
            tables->q64_boundary[i] = (LAME_FLOAT)i + (LAME_FLOAT)(0.25 + 0.125 * (i % 5));
        for (unsigned int k = 0; k < 3; ++k) {
            LAME_FLOAT step = (LAME_FLOAT)(k == 0 ? 1 : k == 1 ? 0.5 : 2);
            for (unsigned int i = 0; i < 576 + 8; ++i) {
                unsigned int q = i % 7 == 0 ? IXMAX_VAL : (i * 131u) % IXMAX_VAL;
                LAME_FLOAT v = (LAME_FLOAT)q + (LAME_FLOAT)(0.125 * (i % 8));
                xr[i] = v / step;
            }
            for (unsigned int n = 0; n <= 576; ++n) {
                for (unsigned int i = 0; i < 576 + 8; ++i) ix[i] = -99999;
                simd_quantize_table(n, step, xr, ix, impl, tables);
                for (unsigned int i = 0; i < 576 + 8; ++i) {
                    LAME_FLOAT x = xr[i] * step;
                    int q = (int)x;
                    int expected = i < n ? q + (x >= tables->q64_boundary[q]) : -99999;
                    if (ix[i] != expected) {
                        fprintf(stderr, "%s length %u index %u: %d != %d\n", tiers[t], n, i, ix[i], expected);
                        return 1;
                    }
                }
            }
        }
        ++tested;
        printf("quantization %s PASS\n", tiers[t]);
        lame_close(g);
    }
    return tested == 0;
}
