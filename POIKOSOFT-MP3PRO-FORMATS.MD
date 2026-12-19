# LAME-X 4.1 — mp3PRO formats

All rates below are total carrier rates, including the MPEG core and SBR/LC side information, in decimal kbit/s.

## Sample rates and channels

| Full-rate PCM input / enhanced output | MPEG-2 Layer III core rate |
|---:|---:|
| 32,000 Hz | 16,000 Hz |
| 44,100 Hz | 22,050 Hz |
| 48,000 Hz | 24,000 Hz |

Each supported SBR profile below is available at all three sample rates. Mono is one input/core/output channel. Stereo and joint stereo are two input/core/output channels. LC-Stereo takes two input channels, encodes one MPEG core channel and reconstructs two enhanced output channels. Full-rate SBR is not implemented.

## CBR — half-rate mp3PRO

| Mode | Supported bitrates |
|---|---|
| Mono | 16, 24, 32, 40, 48 |
| Stereo / joint stereo | 24, 32, 40, 48, 56, 64, 80, 96 |
| LC-Stereo | 24, 32, 40, 48, 56 |

A bitrate outside its profile fails initialization rather than being rounded. The reserved metadata frame can use a higher legal MPEG frame rate than the audio frames.

## ABR — half-rate mp3PRO

| Mode | Supported mean bitrate requests |
|---|---|
| Mono | 16, 20, 24, 28, 32, 36, 40, 44, 48 |
| Stereo / joint stereo | 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 92, 96 |
| LC-Stereo | 24, 28, 32, 36, 40, 44, 48, 52, 56 |

ABR uses standard MPEG-2 frame bitrates to approximate the requested average. Non-standard individual frame rates are not emitted. For example, 36 kbit/s is a valid ABR mean, but not a CBR profile. The actual mean depends on the input and transport constraints.

## VBR — half-rate mp3PRO

| Quality | Mono nominal | Stereo / joint stereo nominal | Explicit LC-Stereo nominal | Automatic two-channel mode |
|---|---:|---:|---:|---|
| V0 | 48 | 96 | 56 | Stereo, 96 |
| V1 | 40 | 80 | 48 | Stereo, 80 |
| V2 | 32 | 64 | 40 | Stereo, 64 |
| V3 | 24 | 56 | 32 | Stereo, 56 |
| V4 | 16 | 48 | 24 | Stereo, 48 |
| V5 | — | 40 | — | LC, 40 |
| V6 | — | 32 | — | LC, 32 |
| V7 | — | 24 | — | LC, 24 |
| V8/V9 | — | — | — | Unsupported |

Only the listed integer quality levels are accepted in mp3PRO mode. V0 has the highest quality setting. Nominal rates identify quality profiles, not average-rate guarantees. VBR may vary with audio content; ABR is the appropriate mode when a mean rate is required. The VBR ceiling is one standard frame-rate step above the nominal profile; the ABR ceiling is 160 kbit/s. Both use a minimum legal frame rate of 8 kbit/s subject to packet requirements. Both disable the core reservoir; CBR retains the configured reservoir behavior. Variable-rate profiles are implemented but still described as research features in the public header; independent legacy decoder and quality qualification is distinct from a supported initialization setting.

## LC-Stereo defaults

- CBR/ABR, two-channel input: LC selected automatically at requested rates strictly below 48 kbit/s (CBR 24/32/40; ABR 24/28/32/36/40/44).
- VBR: automatic two-channel V5/V6/V7 select LC equivalent to explicit LC V2/V3/V4 respectively. Public V remains V5/V6/V7.
- At 48 kbit/s and above, conventional stereo is the automatic selection.
- Explicit LC ON supports its own complete profile table; explicit LC OFF disables automatic LC, including for low-rate stereo.
- Forced M/S suppresses automatic LC and cannot be combined with explicit LC ON.
- Defaults with no explicit CBR bitrate: mono 32, normal stereo 64, explicit LC-Stereo 48 kbit/s.

## Native MPEG-1 MP3 fallback (not mp3PRO)

When mp3PRO is enabled and a higher supported CBR bitrate is requested, the encoder can use native full-rate MP3 instead of half-rate SBR.

| Mode | Native MP3 CBR rates |
|---|---|
| Mono | 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320 |
| Stereo / joint stereo | 112, 128, 160, 192, 224, 256, 320 |

Core rate = full-rate input rate (32/44.1/48 kHz), with ordinary Info/Xing/LAME tags and ordinary MP3 reservoir behavior. No mp3PRO SBR payload or VBRX. Explicit LC ON is incompatible with these profiles. For unrestricted ordinary MP3 ABR or VBR, turn mp3PRO off.

## Restrictions and metadata

Free-format, dual channel, two-channel input explicitly set to MONO, unsupported input rates, invalid profile rates and fractional mp3PRO VBR settings are rejected. For SBR, output sample-rate request may be zero (automatic), the full input rate or its half; the MPEG core rate is selected internally. A native fallback requires zero or the full-rate request.

VBRI identifies mp3PRO metadata in this encoder. Poikosoft VBRX version 1 carries gapless information, including the exact original PCM frame count. A conventional MPEG-2 decoder can decode the core; it does not reconstruct the SBR/LC enhanced signal or necessarily honor VBRX. Metadata may be disabled using the standard tag setting.

Implementation reference: `include/lame.h`, `libmp3lamex/mp3pro/mp3pro_transport.c`, `MP3PRO-VBRI-VBRX.txt`.
