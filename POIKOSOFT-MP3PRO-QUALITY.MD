# LAME-X mp3PRO, Nero mp3PRO and xHE-AAC — audio quality

Source revision LAME-X 4.1. Measured 2026-12-18.

## Method

- Ten six-second reference excerpts at 44.1 kHz stereo (seven music and three difficult samples). Same source PCM as the ordinary MP3 comparison.
- LAME-X mp3PRO, Float32 MP3 core, dedicated Float64 SBR, explicit conventional joint stereo (LC disabled), CBR 48, 64 and 96 kbit/s. Additional explicit LC-Stereo at 48 kbit/s.
- Nero mp3PRO (Fraunhofer IIS + Coding Technologies), supplied Highest Quality 44.1 kHz reference encodes at the same three nominal rates. Supplied xHE-AAC references likewise use nominal 48/64/96 kbit/s. The archived encoder versions/build flags were not independently verified, and the xHE-AAC encoder is not rerun here.
- LAME-X and Nero decoded with the same Poikosoft libmpg123 1.34.1 mp3PRO SIMD library (enhanced output, Float32). xHE-AAC decoded with the supplied FDK AAC SDK build, float output, no added limiter/DRC. Decode and align with the original references, using gapless metadata when available and lowpass cross-correlation for independently encoded files. Nero alignment was required (recorded in raw data); LAME-X and xHE-AAC required no offset for these excerpts.
- Audio-frame bitrate for MP3 excludes the first metadata frame. xHE-AAC rate = compressed packet bytes divided by stream duration (container overhead excluded). Nero and xHE-AAC are measured from full supplied reference files, LAME-X from the six-second excerpts. Matched nominal rates, **not exact achieved-bitrate matching**.
- Raw and gain-compensated SNR as defined in the ordinary MP3 quality report. ViSQOL audio MOS-LQO (same four excerpts and model as the MP3 report), at 48 kHz with stereo downmix; a common six-second interval minus 16 samples is used to align tested signals. Not a subjective listening test, and downmix ViSQOL does not independently assess stereo image.
- Compare three codecs only on common successful samples per bitrate. Three Nero decodes reported concealment: Reunion Blues at 48, castanets at 64 and applaud at 64. These are excluded from three-codec averages, not treated as zero score or an encoder quality failure. The issue may be in the reference or decoder; not diagnosed here. All LAME-X and xHE-AAC rows completed.

## Conventional stereo — paired objective results

Each group uses the same successful sources for all three codecs. Averages are per source, not combined waveforms. Rate is actual audio payload kbit/s, SNR is dB, MOS is ViSQOL MOS-LQO.

| Nominal rate | Codec | SNR pairs | Rate | Raw SNR | Gain-comp. SNR | ViSQOL | MOS pairs |
|---:|---|---:|---:|---:|---:|---:|---:|
| 48 | LAME-X | 9 | 48.000 | 11.51 | 11.04 | 4.196 | 4 |
| 48 | Nero | 9 | 48.000 | 9.29 | 8.74 | 3.898 | 4 |
| 48 | xHE-AAC | 9 | 48.640 | 11.89 | 11.45 | 4.178 | 4 |
| 64 | LAME-X | 8 | 64.000 | 14.18 | 13.97 | 4.462 | 3 |
| 64 | Nero | 8 | 64.000 | 13.99 | 13.79 | 3.945 | 3 |
| 64 | xHE-AAC | 8 | 64.832 | 15.76 | 15.63 | 4.469 | 3 |
| 96 | LAME-X | 10 | 96.000 | 15.13 | 14.81 | 4.460 | 4 |
| 96 | Nero | 10 | 96.000 | 16.03 | 15.83 | 4.216 | 4 |
| 96 | xHE-AAC | 10 | 96.108 | 17.15 | 17.02 | 4.445 | 4 |

## LC-Stereo at 48 kbit/s

Separate comparison with conventional LAME-X stereo, same ten SNR sources and four ViSQOL sources. This is not a three-codec LC mode comparison.

| Mode | Rate | Raw SNR | Gain-comp. SNR | ViSQOL | SNR / MOS pairs |
|---|---:|---:|---:|---:|---:|
| Conventional joint stereo | 48.000 | 11.59 | 11.15 | 4.196 | 10 / 4 |
| LC-Stereo | 48.000 | 4.35 | 2.10 | 4.337 | 10 / 4 |

## Interpretation

- 48 kbit/s: LAME-X raw SNR difference vs Nero +2.22 dB and vs xHE-AAC -0.37 dB; ViSQOL difference vs Nero +0.298 and vs xHE-AAC +0.018.
- 64 kbit/s: LAME-X raw SNR difference vs Nero +0.18 dB and vs xHE-AAC -1.58 dB; ViSQOL difference vs Nero +0.518 and vs xHE-AAC -0.006.
- 96 kbit/s: LAME-X raw SNR difference vs Nero -0.91 dB and vs xHE-AAC -2.02 dB; ViSQOL difference vs Nero +0.245 and vs xHE-AAC +0.015.
- LC-Stereo prioritizes stereo reconstruction at a low carrier bitrate; waveform SNR and downmixed ViSQOL capture different aspects of its behavior. A stereo-aware listening test is required to assess spatial image.
- These results apply to the supplied reference versions, tested settings and ten programme excerpts. They do not establish general codec rankings. No independent Nero LC-only test, mono quality comparison, mp3PRO ABR/VBR quality comparison or 32/48 kHz mp3PRO quality sweep was carried out for this report.


