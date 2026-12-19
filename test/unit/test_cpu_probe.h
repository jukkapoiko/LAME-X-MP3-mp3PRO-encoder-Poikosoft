/**
 * @file
 * @ingroup unit_tests
 * @brief Asks whether the running CPU has the AVX2 tier, for
 *        the x86 vector tests.
 *
 * A test calls the routines of a tier only when its probe returns 1. A build
 * that has no way to ask gets 0, and the tests skip the tier rather than run
 * it on a CPU that may not have it.
 */
#ifndef LAME_TEST_CPU_PROBE_H
#define LAME_TEST_CPU_PROBE_H

#include "util.h"

/**
 * @brief Checks whether the running CPU has AVX2.
 * @return 1 if it has, 0 if not or if the build cannot ask.
 */
static inline int
have_avx2(void)
{
#if LAME_HUFFMAN_AVX2
# if defined( __AVX2__ )
    return 1;
# elif defined( LAME_CPU_SUPPORTS )
    return __builtin_cpu_supports("avx2") != 0;
# else
    return 0;
# endif
#else
    return 0;
#endif
}

#endif /* LAME_TEST_CPU_PROBE_H */
