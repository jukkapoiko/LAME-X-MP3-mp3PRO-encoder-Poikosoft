/* Windows separate ISA translation unit. */
#if defined(_MSC_VER)
#ifdef HAVE_CONFIG_H
#include <config.h>
#endif
#include "lame.h"
#include "machine.h"
#include "encoder.h"
#include "util.h"
#include "quantize_pvt.h"
#include "float64_quantize.h"
#if defined(LAME_F64_X86)
#define Q64_TIER 1
#if LAME_USE_FLOAT32
#include "float32_vector.inc"
#else
#include "float64_vector.inc"
#endif
#include "resampler_vector.inc"
#endif
#endif
