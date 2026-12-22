/* LAME-X SIMD optimization features. Use the same settings for every TU. */
#ifndef LAME_SIMD_OPTIMIZATIONS_H
#define LAME_SIMD_OPTIMIZATIONS_H

/* Integer-only Huffman kernels; independent of internal sample precision. */
#ifndef LAME_HUFFMAN_SSE2
#define LAME_HUFFMAN_SSE2 1
#endif
#ifndef LAME_HUFFMAN_AVX2
#define LAME_HUFFMAN_AVX2 1
#endif
#if (LAME_HUFFMAN_SSE2 != 0 && LAME_HUFFMAN_SSE2 != 1) || (LAME_HUFFMAN_AVX2 != 0 && LAME_HUFFMAN_AVX2 != 1)
#error Huffman build flags must be 0 or 1
#endif
#if LAME_HUFFMAN_AVX2 && !LAME_HUFFMAN_SSE2
#error AVX2 Huffman also requires the SSE2 Huffman kernels
#endif

#endif
