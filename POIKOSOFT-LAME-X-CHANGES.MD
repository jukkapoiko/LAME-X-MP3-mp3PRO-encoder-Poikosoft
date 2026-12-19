# LAME eXtended 4.1 (LAME-X) — technical changes

Poikosoft / Jukka Poikolainen — https://www.poikosoft.com  
Upstream base: LAME 4.1.

This list describes the cumulative major changes in the current source, not every research revision. The original LAME license and third-party notices remain applicable.

## Encoder and signal processing

- Renamed the library to `libmp3lamex`; identification string `LAMEX4.1` and long name LAME eXtended 4.1.
- Added a build-time internal precision selection: `LAME_USE_FLOAT32=1` (Float32) or `=0` (Float64). Both variants accept supported integer and IEEE floating-point PCM inputs. The mp3PRO analysis path retains its dedicated Float64 DSP.
- Removed preset-driven input attenuation for ordinary encoding. The default input scale is unity (1.0); explicit application gain remains supported. No normalization or output limiter is applied. Decoded lossy audio can still exceed full scale.
- Revised quantization and noise optimization separately for CBR, ABR and VBR. Changes include scalefactor search, noise evaluation, quantizer refinement and Huffman-region selection. The old selectable encoder-effort hierarchy was consolidated into one encoding-quality path; public VBR quality remains a separate parameter.
- Preserved the native ordinary MP3 fractional VBR scale, V0 through V9.999, with content-dependent achieved bitrates. No fixed VBR bitrate translation table. Preserved original LAME automatic sample-rate/bandwidth policy, fractional bandwidth interpolation and explicit filter overrides.
- Added a separate adaptive Kaiser polyphase sample-rate converter for ordinary MP3, with instance-owned state and integer phase progression. The mp3PRO half-rate transport retains its dedicated resampling path.

## Execution and performance

- Centralized CPU/OS feature detection and per-instance SIMD dispatch. Supported x86 tiers are scalar, SSE2, AVX and AVX2 (with FMA3 where required). Auto selects the highest available safe tier; a dispatch profile may use a lower tier for an individual kernel when appropriate.
- Separate ordinary MP3 dispatch profiles for Float32/Float64 and CBR/ABR/VBR, plus separate mp3PRO dispatch for analysis and synthesis-related encoder kernels. No AVX-512 or NEON production path.
- Optimized quantization, scalefactor and noise search, FFT/filterbank and other DSP kernels, table calculations, bit counting, and streaming hot paths. ReplayGain work is conditional on the corresponding encoder setting.
- Consolidated exact Huffman optimization: packed count1 length lookup, cached overlapping region costs with integer prefix sums, exact threshold-based escape-table selection and paired count1 processing, preserving traversal and tie-breaking rules. 
- Encoder-instance isolation: encoder state, generated lookup tables, dispatch choices, work buffers and history are instance-owned; no shared mutable caches or added synchronization, atomics or thread-local state. Immutable constants and executable code may be shared. Each independent session must own its own `lame_t`.

## mp3PRO extension

- Added optional mp3PRO encoding API and frontend support. Half-rate MPEG-2 Layer III core with spectral band replication (SBR), mono, conventional stereo and LC-Stereo; enhanced output at 32, 44.1 or 48 kHz.
- Added SBR band analysis, QMF, envelope/noise estimation, LPC-related processing, wave coding and LC-Stereo analysis/packet generation, with dedicated instance-local SIMD selection.
- Supports CBR, ABR and quality-based VBR profiles. LC-Stereo uses a mono MPEG core with stereo enhancement information. Automatic LC-Stereo below 48 kbps unless explicitly disabled or incompatible with forced M/S. No full-rate SBR encoder.
- Added ancillary packet budgeting, half-rate transport and variable-rate frame selection. Higher CBR profiles can select ordinary full-rate MPEG-1 MP3 instead of SBR.
- Added VBRI metadata for mp3PRO with Poikosoft VBRX extension for original sample count, delay, padding and gapless playback. Native MP3 retains the original Info/Xing/LAME metadata format. VBRX support requires an aware decoder.
- See [POIKOSOFT-MP3PRO-FORMATS.MD](POIKOSOFT-MP3PRO-FORMATS.MD) and [POIKOSOFT-MP3PRO-API.MD](POIKOSOFT-MP3PRO-API.MD) for supported settings and integration.
