# LAME-X 4.1 vs LAME 4.1 — MP3 audio quality

**Revision:** LAME-X compared with the supplied unmodified LAME 4.1 source.  
**Measured:** 2026-12-18, Windows x64, MSVC, Float32 encoder builds, explicit AVX2, ordinary MP3 joint stereo.

## Method

- Ten real programme excerpts, each six seconds: seven music selections (pop, classical, hi-hats, vocals, jazz) and three difficult test samples (castanets, eig, applause).
- PCM at 44.1 kHz and 48 kHz, stereo. The 48 kHz references were derived before encoding using a Kaiser-windowed polyphase resampler. Input and output sample rates are equal in each case; the encoder SRC is not being compared.
- PCM normalized IEEE Float64 input, no imposed normalization or clipping. Both encoders receive explicit scale 1.0; the original LAME preset can apply its own attenuation (e.g. 0.95 for CBR/ABR), while LAME-X uses unity. Both use the highest encoding effort (q0). Identical decoder (Poikosoft libmpg123 1.34.1 mp3PRO SIMD, core mode, Float32 PCM) with gapless enabled. All 1,320 decoded streams had exact expected length, sample rate, stereo channels and finite samples.
- CBR/ABR requests: 96, 128, 160, 192, 256, 320 kbit/s. VBR: all integer public V levels V0–V9. Each mode and sample rate is reported separately.
- Same-settings encodes are retained in the raw results. For ABR/VBR quality comparison, search LAME-X target/quality to match the actual original LAME frame rate while fixing its lowpass setting to the original. Match criterion: actual audio-frame bitrate within 1% and equal initialized lowpass setting. Actual audio bitrate excludes the first metadata frame. A bounded search cannot guarantee a match.
- Raw SNR = 10 log10(sum(reference²) / sum((reference − decoded)²)), before level compensation. Additional gain-compensated SNR uses a single fitted gain g = dot(reference, decoded)/sum(reference²), compares reference with decoded/g; this removes estimated overall attenuation, not spectral or timing differences. Each reported value averages the per-excerpt dB results equally.
- ViSQOL audio mode, 48 kHz mono (mean of stereo channels), resampling with Kaiser beta 12 when needed; Google JAX implementation, v3.3.3 audio nu-SVR model, upstream commit aeb3559fa982b9c40f4d6251c1086ba7ad34cd11. Runtime JAX 0.5.3. Model SHA-256 `1e8246ed33bf36dc5c859351f7110f2cd31f98661989715c0fcf974ec48d3e2e`. Four excerpts (IDs 0, 2, 4, 7), 352 evaluations total. MOS-LQO is an objective prediction, not a listening-panel MOS. Independent parity against the C++ implementation was not established.
- The paired tables report original LAME / LAME-X in that order. Same-setting rates cover all ten excerpts; matched-rate and quality columns use only the successful rate-matched pairs. Nonmatching cases are available in raw data. MOS pairs use the matched subset of the four ViSQOL excerpts.

## Match coverage and overall results
| Hz | Mode | Matched pairs | Raw SNR L / X (dB) | Gain-comp. SNR L / X (dB) | MOS L / X | MOS pairs |
|---:|---|---:|---:|---:|---:|---:|
| 44100 | CBR | 60/60 | 22.88 / 24.89 | 23.51 / 24.87 | 4.162 / 4.162 | 24 |
| 44100 | VBR | 100/100 | 21.40 / 21.42 | 21.34 / 21.36 | 3.804 / 3.802 | 40 |
| 44100 | ABR | 53/60 | 22.35 / 23.73 | 23.07 / 23.70 | 4.082 / 4.022 | 20 |
| 48000 | CBR | 60/60 | 23.09 / 25.03 | 23.75 / 25.01 | 4.154 / 4.145 | 24 |
| 48000 | VBR | 100/100 | 21.56 / 21.58 | 21.51 / 21.52 | 3.800 / 3.798 | 40 |
| 48000 | ABR | 54/60 | 22.64 / 24.02 | 23.37 / 23.99 | 4.071 / 4.010 | 20 |

The matched subset contains 427/440 comparisons; 13 ABR cases did not meet the rate criterion. All 200 VBR and all 120 CBR comparisons matched. The ordinary MP3 tests do not establish mp3PRO quality or Float64 quality. The 44.1 and 48 kHz results are not pooled in the detailed tables.

## Detailed results

Within each table, bitrate columns are kbit/s, SNR columns are dB and ViSQOL is MOS-LQO. Each paired value is **LAME / LAME-X**. The first rate pair uses identical requested settings; the second uses the nearest achieved-rate match. The paired quality columns use the latter only.

### 44,100 Hz — CBR

| Setting | Matches | Same-setting rates | Matched rates | Raw SNR | Gain-comp. SNR | ViSQOL | MOS pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 96 | 10/10 | 96.00 / 96.00 | 96.00 / 96.00 | 17.48 / 19.09 | 18.04 / 19.03 | 3.601 / 3.467 | 4 |
| 128 | 10/10 | 128.00 / 128.00 | 128.00 / 128.00 | 18.21 / 20.42 | 19.05 / 20.38 | 4.101 / 4.079 | 4 |
| 160 | 10/10 | 160.00 / 160.00 | 160.00 / 160.00 | 19.74 / 22.56 | 21.05 / 22.53 | 4.213 / 4.228 | 4 |
| 192 | 10/10 | 192.00 / 192.00 | 192.00 / 192.00 | 23.05 / 25.31 | 24.17 / 25.29 | 4.297 / 4.311 | 4 |
| 256 | 10/10 | 256.00 / 256.00 | 256.00 / 256.00 | 28.22 / 29.35 | 28.21 / 29.34 | 4.349 / 4.395 | 4 |
| 320 | 10/10 | 320.00 / 320.00 | 320.00 / 320.00 | 30.58 / 32.64 | 30.57 / 32.63 | 4.410 / 4.489 | 4 |

### 44,100 Hz — VBR

| Setting | Matches | Same-setting rates | Matched rates | Raw SNR | Gain-comp. SNR | ViSQOL | MOS pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| V0 | 10/10 | 261.50 / 261.31 | 261.50 / 261.31 | 30.42 / 30.43 | 30.42 / 30.43 | 4.453 / 4.453 | 4 |
| V1 | 10/10 | 227.84 / 227.61 | 227.84 / 227.61 | 27.28 / 27.29 | 27.28 / 27.28 | 4.403 / 4.402 | 4 |
| V2 | 10/10 | 197.44 / 197.20 | 197.44 / 197.20 | 24.95 / 24.96 | 24.94 / 24.95 | 4.347 / 4.346 | 4 |
| V3 | 10/10 | 180.58 / 180.29 | 180.58 / 180.29 | 23.52 / 23.53 | 23.50 / 23.51 | 4.278 / 4.277 | 4 |
| V4 | 10/10 | 160.32 / 159.99 | 160.32 / 159.99 | 21.95 / 21.96 | 21.92 / 21.93 | 4.232 / 4.233 | 4 |
| V5 | 10/10 | 135.36 / 134.99 | 135.36 / 134.99 | 19.93 / 19.95 | 19.90 / 19.91 | 3.986 / 3.983 | 4 |
| V6 | 10/10 | 117.26 / 116.86 | 117.26 / 116.86 | 18.37 / 18.39 | 18.32 / 18.34 | 3.806 / 3.802 | 4 |
| V7 | 10/10 | 101.92 / 101.59 | 101.92 / 101.59 | 16.96 / 16.98 | 16.88 / 16.90 | 3.432 / 3.427 | 4 |
| V8 | 10/10 | 96.51 / 96.20 | 96.51 / 96.20 | 16.50 / 16.52 | 16.41 / 16.43 | 3.287 / 3.283 | 4 |
| V9 | 10/10 | 78.12 / 77.97 | 78.12 / 77.97 | 14.14 / 14.15 | 13.86 / 13.87 | 1.814 / 1.813 | 4 |

### 44,100 Hz — ABR

| Setting | Matches | Same-setting rates | Matched rates | Raw SNR | Gain-comp. SNR | ViSQOL | MOS pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 96 | 10/10 | 94.56 / 95.53 | 94.56 / 94.47 | 17.52 / 19.13 | 18.11 / 19.07 | 3.510 / 3.356 | 4 |
| 128 | 10/10 | 122.96 / 127.44 | 122.96 / 122.99 | 18.25 / 20.17 | 19.10 / 20.13 | 4.065 / 3.971 | 4 |
| 160 | 10/10 | 151.15 / 158.99 | 151.15 / 151.34 | 19.78 / 22.09 | 21.11 / 22.06 | 4.212 / 4.183 | 4 |
| 192 | 9/10 | 180.79 / 191.45 | 182.30 / 182.17 | 23.22 / 24.50 | 24.38 / 24.49 | 4.284 / 4.259 | 3 |
| 256 | 7/10 | 238.39 / 254.12 | 240.75 / 240.55 | 28.79 / 29.00 | 28.78 / 29.00 | 4.319 / 4.315 | 3 |
| 320 | 7/10 | 267.55 / 294.11 | 260.49 / 259.76 | 31.26 / 31.46 | 31.26 / 31.45 | 4.341 / 4.342 | 2 |

### 48,000 Hz — CBR

| Setting | Matches | Same-setting rates | Matched rates | Raw SNR | Gain-comp. SNR | ViSQOL | MOS pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 96 | 10/10 | 96.00 / 96.00 | 96.00 / 96.00 | 17.54 / 19.12 | 18.17 / 19.05 | 3.538 / 3.406 | 4 |
| 128 | 10/10 | 128.00 / 128.00 | 128.00 / 128.00 | 18.32 / 20.48 | 19.18 / 20.44 | 4.111 / 4.053 | 4 |
| 160 | 10/10 | 160.00 / 160.00 | 160.00 / 160.00 | 19.82 / 22.63 | 21.16 / 22.60 | 4.219 / 4.219 | 4 |
| 192 | 10/10 | 192.00 / 192.00 | 192.00 / 192.00 | 23.21 / 25.44 | 24.40 / 25.43 | 4.296 / 4.311 | 4 |
| 256 | 10/10 | 256.00 / 256.00 | 256.00 / 256.00 | 28.58 / 29.52 | 28.57 / 29.51 | 4.353 / 4.399 | 4 |
| 320 | 10/10 | 320.00 / 320.00 | 320.00 / 320.00 | 31.04 / 33.02 | 31.03 / 33.01 | 4.405 / 4.483 | 4 |

### 48,000 Hz — VBR

| Setting | Matches | Same-setting rates | Matched rates | Raw SNR | Gain-comp. SNR | ViSQOL | MOS pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| V0 | 10/10 | 265.06 / 264.85 | 265.06 / 264.85 | 30.52 / 30.52 | 30.51 / 30.52 | 4.451 / 4.451 | 4 |
| V1 | 10/10 | 232.12 / 231.90 | 232.12 / 231.90 | 27.67 / 27.68 | 27.67 / 27.68 | 4.400 / 4.400 | 4 |
| V2 | 10/10 | 200.63 / 200.40 | 200.63 / 200.40 | 25.04 / 25.05 | 25.03 / 25.04 | 4.311 / 4.309 | 4 |
| V3 | 10/10 | 184.00 / 183.74 | 184.00 / 183.74 | 23.77 / 23.78 | 23.75 / 23.76 | 4.272 / 4.272 | 4 |
| V4 | 10/10 | 162.94 / 162.66 | 162.94 / 162.66 | 22.05 / 22.06 | 22.02 / 22.03 | 4.176 / 4.174 | 4 |
| V5 | 10/10 | 139.59 / 139.22 | 139.59 / 139.22 | 20.15 / 20.16 | 20.11 / 20.12 | 4.013 / 4.010 | 4 |
| V6 | 10/10 | 120.63 / 120.29 | 120.63 / 120.29 | 18.52 / 18.54 | 18.48 / 18.49 | 3.801 / 3.796 | 4 |
| V7 | 10/10 | 105.48 / 105.19 | 105.48 / 105.19 | 17.12 / 17.14 | 17.05 / 17.07 | 3.475 / 3.471 | 4 |
| V8 | 10/10 | 99.16 / 98.86 | 99.16 / 98.86 | 16.59 / 16.62 | 16.50 / 16.53 | 3.306 / 3.304 | 4 |
| V9 | 10/10 | 80.38 / 80.25 | 80.38 / 80.25 | 14.21 / 14.23 | 13.94 / 13.95 | 1.796 / 1.795 | 4 |

### 48,000 Hz — ABR

| Setting | Matches | Same-setting rates | Matched rates | Raw SNR | Gain-comp. SNR | ViSQOL | MOS pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 96 | 10/10 | 95.12 / 96.05 | 95.12 / 95.08 | 17.63 / 19.24 | 18.26 / 19.18 | 3.463 / 3.323 | 4 |
| 128 | 10/10 | 123.62 / 127.27 | 123.62 / 123.50 | 18.34 / 20.39 | 19.18 / 20.35 | 4.057 / 3.946 | 4 |
| 160 | 10/10 | 152.87 / 159.53 | 152.87 / 153.01 | 19.83 / 22.23 | 21.18 / 22.21 | 4.213 / 4.176 | 4 |
| 192 | 9/10 | 183.23 / 192.38 | 184.59 / 184.56 | 23.34 / 24.67 | 24.56 / 24.66 | 4.283 / 4.261 | 3 |
| 256 | 9/10 | 242.46 / 255.71 | 243.82 / 243.87 | 28.89 / 29.05 | 28.88 / 29.05 | 4.327 / 4.316 | 3 |
| 320 | 6/10 | 272.35 / 297.58 | 263.14 / 262.42 | 32.43 / 32.48 | 32.43 / 32.47 | 4.326 / 4.346 | 2 |

## Interpretation

- **CBR:** mean paired LAME-X minus LAME differences across the two rates: raw SNR +1.98 dB; gain-compensated SNR +1.30 dB; ViSQOL -0.004 (48 pairs). This is an equal-case summary, not a bitrate-weighted population estimate.
- **VBR:** mean paired LAME-X minus LAME differences across the two rates: raw SNR +0.01 dB; gain-compensated SNR +0.01 dB; ViSQOL -0.002 (80 pairs). This is an equal-case summary, not a bitrate-weighted population estimate.
- **ABR:** mean paired LAME-X minus LAME differences across the two rates: raw SNR +1.38 dB; gain-compensated SNR +0.63 dB; ViSQOL -0.060 (40 pairs). This is an equal-case summary, not a bitrate-weighted population estimate.
- SNR is waveform-dependent and heavily influenced by phase, filtering and gain, while ViSQOL estimates perceptual similarity. Neither establishes subjective superiority. The original CBR/ABR attenuation can penalize its raw SNR even when perceptual quality is comparable. Individual excerpts and rate settings vary.
- At identical ABR requests, the encoder may spend different actual bitrates. Use the matched results for quality comparison rather than attributing an advantage at unequal rates. Unmatched ABR cases are not evidence of a rate-matched gain.
- This is a limited six-second corpus, not exhaustive audio qualification or a blind listening test.
