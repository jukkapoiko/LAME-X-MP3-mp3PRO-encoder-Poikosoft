# LAME-X 4.1 — LAME eXtended

LAME-X is an extended MP3 encoder developed by Jukka Poikolainen at [Poikosoft](https://www.poikosoft.com), based on the [LAME Project's LAME 4.1](https://lame.sourceforge.io/).

LAME-X builds on LAME's established MPEG Layer III encoding technology, combining refined quantization, optimized signal processing, modern SIMD acceleration and a new integrated mp3PRO encoder. The project is designed for high-quality audio conversion, efficient execution and independent parallel encoding sessions.

## Project highlights

- **Refined MP3 encoding:** mode-specific quantization and noise optimization for CBR, ABR and VBR, preserving the original LAME bandwidth policy and native VBR quality scale.
- **Unity gain:** no automatic input attenuation, normalization or limiting. The original PCM level is retained as the encoding reference; explicit gain remains available.
- **Reduced peak overshoots:** refined quantization and noise optimization reduce decoded signal peaks exceeding 0 dBFS, minimizing the risk of clipping without automatic attenuation, normalization or limiting.
- **Float32 and Float64:** two build-time internal precision configurations, with support for integer and floating-point PCM input.
- **Modern SIMD architecture:** automatic CPU and OS capability detection with scalar, SSE2, AVX and AVX2/FMA3 paths. Per-mode, per-precision dispatch profiles select appropriate kernels, including optimized Huffman, quantization and DSP routines.
- **Independent encoder instances:** instance-owned mutable state, lookup tables, dispatch choices and DSP histories. No shared mutable encoder caches, locks or thread-local state.
- **Dedicated sample-rate conversion:** adaptive Kaiser polyphase resampling for ordinary MP3, with a separate half-rate transport for mp3PRO.
- **Integrated mp3PRO:** SBR-based encoding with mono, conventional stereo and LC-Stereo; enhanced output at 32, 44.1 and 48 kHz. Supports CBR, ABR and quality-based VBR profiles.
- **Gapless audio:** standard Info/Xing/LAME metadata for ordinary MP3 and VBRI with Poikosoft's VBRX extension for mp3PRO, including exact source sample count when representable. VBRX gapless handling requires a compatible decoder.


## Measured encoding performance

Compared with unmodified LAME 4.1, the Float32 LAME-X build achieved higher throughput in all three encoding modes in the measured real-audio workload.

| Encoding mode | Float32 | Float64 |
|---|---:|---:|
| CBR | **+15.85%** | +8.72% |
| VBR | **+6.83%** | -3.38% |
| ABR | **+7.19%** | +0.24% |
| Overall | **+10.23%** | +2.23% |

These results are from 180 timing runs across 44.1 and 48 kHz using MSVC on an Intel i7 11700 Windows host, with AVX2 selected for all encoders and identical public bitrate or quality settings. Throughput varies with hardware, compiler, precision, audio content and actual encoded bitrate.

## MP3 audio quality

Rate-matched measurements at 44.1 and 48 kHz show improved waveform SNR for CBR and ABR while retaining approximately the same measured VBR quality as original LAME 4.1.

| Mode | Raw SNR difference | Gain-compensated SNR difference | ViSQOL difference |
|---|---:|---:|---:|
| CBR | +1.98 dB | +1.30 dB | -0.004 |
| VBR | +0.01 dB | +0.01 dB | -0.002 |
| ABR | +1.38 dB | +0.63 dB | -0.060 |

Unity gain contributes to the raw SNR improvements. The gain-compensated results help distinguish signal-level changes from encoding distortion.

## mp3PRO audio quality

The new integrated mp3PRO encoder achieves competitive objective perceptual quality at low bitrates. In the 44.1 kHz conventional-stereo comparison below, LAME-X scored above the supplied Nero mp3PRO references and close to the supplied xHE-AAC references.

| Nominal bitrate | LAME-X mp3PRO | Nero mp3PRO | xHE-AAC |
|---:|---:|---:|---:|
| 48 kbps | **4.196** | 3.898 | 4.178 |
| 64 kbps | 4.462 | 3.945 | **4.469** |
| 96 kbps | **4.460** | 4.216 | 4.445 |

Values are ViSQOL MOS-LQO averages on common successful excerpts, with three or four evaluated pairs per bitrate. Nero uses the supplied Highest Quality reference encodes (Fraunhofer IIS + Coding Technologies). The comparison uses nominal rather than exactly matched achieved bitrates.

## Building

### Linux / GCC

For an encoder-only build with mp3PRO enabled and both shared and static
libraries, use separate build directories from the source root:

```sh
mkdir build-f32 build-f64
(cd build-f32 && ../configure --disable-decoder --enable-shared --enable-static CFLAGS="-O2 -fno-fast-math -ffp-contract=off -DLAME_ENABLE_MP3PRO=1 -DLAME_USE_FLOAT32=1" && make -j4)
(cd build-f64 && ../configure --disable-decoder --enable-shared --enable-static CFLAGS="-O2 -fno-fast-math -ffp-contract=off -DLAME_ENABLE_MP3PRO=1 -DLAME_USE_FLOAT32=0" && make -j4)
```

The command-line program is built under `frontend/` and the static and
shared libraries under `libmp3lamex/.libs/` in each build directory.
`make install` installs the configured variant; choose separate installation
prefixes if installing both. `make dist` creates a complete source tarball.
For optional dependencies, installation and upstream unit tests, see the
original `INSTALL`, `INSTALL.configure` and `HACKING` files.

### Windows / Visual Studio

Open `vc_solution/vs_lame_encoder.slnx` for the encoder-only project set.
Float32 is the default; set `LameUseFloat32=0` for Float64. See
[README.vs.txt](vc_solution/README.vs.txt) for the Visual Studio requirements
and MSBuild commands. The standalone library solution is also included.
Native Windows build verification is separate from the Linux tests.

## Documentation

| Document | Description |
|---|---|
| [POIKOSOFT-LAME-X-CHANGES.MD](POIKOSOFT-LAME-X-CHANGES.MD) | Major technical changes and improvements |
| [POIKOSOFT-MP3PRO-FORMATS.MD](POIKOSOFT-MP3PRO-FORMATS.MD) | Supported mp3PRO sample rates, bitrates and modes |
| [POIKOSOFT-MP3PRO-API.MD](POIKOSOFT-MP3PRO-API.MD) | mp3PRO C API and integration examples |
| [POIKOSOFT-MP3-QUALITY.MD](POIKOSOFT-MP3-QUALITY.MD) | MP3 ViSQOL and SNR comparisons against LAME 4.1 |
| [POIKOSOFT-MP3PRO-QUALITY.MD](POIKOSOFT-MP3PRO-QUALITY.MD) | mp3PRO quality comparison with Nero and xHE-AAC |

## Credits and licensing

LAME-X is based on LAME 4.1, with full acknowledgment to the original LAME developers and the [LAME Project](https://lame.sourceforge.io/).

LAME-X extensions and improvements: **Jukka Poikolainen / Poikosoft** — https://www.poikosoft.com.

The original LAME license and applicable third-party notices are retained in the source package. See [COPYING](COPYING) and [LICENSE](LICENSE).

---

**LAME eXtended 4.1 · Poikosoft**
