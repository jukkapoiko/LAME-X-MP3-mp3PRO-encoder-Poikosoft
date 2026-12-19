# LAME-X 4.1 — mp3PRO API

Public C API: `include/lame.h`. Link the LAME-X library compiled with `LAME_ENABLE_MP3PRO=1`. Internal precision is selected at build time with `LAME_USE_FLOAT32`; it is not an output-format setting.

## Extension functions

```c
int lame_enable_mp3pro(lame_global_flags *gfp, int enable);
int lame_enable_mp3pro_lc_stereo(lame_global_flags *gfp, int enable);
```

Both return 0 on success and -1 for invalid arguments or an already initialized encoder. Enabling mp3PRO is not supported in a build compiled without the extension. The default is disabled. Call the LC setter after enabling mp3PRO and before `lame_init_params()`.

- `lame_enable_mp3pro(gfp, 1)`: select the mp3PRO format policy.
- LC setter omitted: automatic LC for eligible two-channel low-rate profiles.
- `lame_enable_mp3pro_lc_stereo(gfp, 1)`: explicit LC ON.
- `lame_enable_mp3pro_lc_stereo(gfp, 0)`: explicit LC OFF, including automatic LC.
- `lame_enable_mp3pro(gfp, 0)`: disable the extension and reset LC policy to automatic for a possible subsequent enable before initialization.

Use the standard API for input sample rate, channel count, stereo mode, bitrate, VBR selection, PCM input, flush and tag finalization. See [formats](POIKOSOFT-MP3PRO-FORMATS.MD) for the complete valid matrix.

## Encoder setup example

48 kbit/s LC-Stereo CBR, 44.1 kHz, stereo IEEE Float32 PCM:

```c
#include "lame.h"

static lame_t open_mp3pro(void) {
    lame_t g = lame_init();
    if (!g) return NULL;

    if (lame_enable_mp3pro(g, 1) != 0 ||
        lame_enable_mp3pro_lc_stereo(g, 1) != 0 ||
        lame_set_in_samplerate(g, 44100) != 0 ||
        lame_set_num_channels(g, 2) != 0 ||
        lame_set_mode(g, JOINT_STEREO) != 0 ||
        lame_set_out_samplerate(g, 0) != 0 ||
        lame_set_VBR(g, vbr_off) != 0 ||
        lame_set_brate(g, 48) != 0 ||
        lame_set_vector_routines(g, "auto") != 0 ||
        lame_init_params(g) < 0) {
        lame_close(g);
        return NULL;
    }
    return g;
}
```

Pass actual two-channel PCM even for LC-Stereo. Do not select MONO for two-channel input; LC internally sets a mono MPEG core. For mono input select one channel and MONO. For conventional stereo below 48 kbit/s use explicit LC OFF. Set `lame_set_num_samples` before initialization when the count is known and representable by that API.

## Rate mode selection before initialization

In place of the CBR calls above:

```c
/* ABR: 44 kbit/s mean, e.g. LC-Stereo. */
lame_set_VBR(g, vbr_abr);
lame_set_VBR_mean_bitrate_kbps(g, 44);

/* Or VBR: LC V2 (nominal 40 kbit/s), content-dependent mean. */
lame_set_VBR(g, vbr_mtrh);
lame_set_VBR_quality(g, 2.0f);
```

Choose one mode; check each setter result and `lame_init_params()`. For automatic two-channel VBR, V5–V7 select LC with the public quality preserved. Fractional VBR is permitted for ordinary MP3 but not mp3PRO.

## PCM, streaming and finalization

Use `lame_encode_buffer_interleaved_ieee_float` or `lame_encode_buffer_interleaved_ieee_double` for normalized stereo PCM (nominal -1.0 to +1.0, with finite overshoots supported within the accepted transformed range). Planar mono/stereo and integer APIs are also available. Sample count is per channel, not the interleaved scalar count. Internal PCM validation is not a limiter. The mp3PRO path checks the transformed input for finiteness and bounds before consuming the call; a bad-input result must be handled by the caller.

Example for an already opened seekable output file and initialized encoder (caller owns the file and PCM). The buffer below covers the documented LAME worst-case output bound for 4096 input frames:

```c
#include <stdio.h>
#include "lame.h"

static int write_block(lame_t g, FILE *out, const float *pcm, int frames) {
    unsigned char bytes[16384];
    int n;
    if (frames < 0 || frames > 4096) return -1;

    n = lame_encode_buffer_interleaved_ieee_float(
        g, pcm, frames, bytes, (int)sizeof(bytes));
    if (n < 0) return n;
    return fwrite(bytes, 1, (size_t)n, out) == (size_t)n ? 0 : -1;
}

static int finish_mp3pro(lame_t g, FILE *out) {
    unsigned char bytes[16384];
    int n = lame_encode_flush(g, bytes, (int)sizeof(bytes));
    if (n < 0) return n;
    if (fwrite(bytes, 1, (size_t)n, out) != (size_t)n) return -1;
    lame_mp3_tags_fid(g, out);
    return ferror(out) ? -1 : 0;
}
```

The caller checks encoding and finalization results, closes the encoder using `lame_close(g)` exactly once, and closes the file. The tag helper returns void; if the application needs explicit tag status, use `lame_get_lametag_frame` after flushing, check the returned size against allocated capacity, and overwrite the originally reserved metadata frame, accounting for any leading ID3v2 tag. Do not append the final metadata frame to the audio. Nonseekable output needs an explicit metadata policy; disable the reserved tag with `lame_set_bWriteVbrTag(g, 0)` before init if it cannot be finalized. A missing optional tag is not an audio-frame failure, but can affect seeking and gapless behavior.

## Output interpretation

- In half-rate mp3PRO, `lame_get_out_samplerate(g)` returns the MPEG-2 core rate (e.g. 22,050 Hz); the enhanced output rate is twice this.
- Delay/padding getters refer to the MPEG core. Do not interpret them as enhanced-rate samples without conversion.
- LC core mode is MONO after initialization; enhanced output remains stereo.
- With native high-bitrate CBR fallback, the core is full rate; no SBR is emitted.
- For exact enhanced-rate length and gapless playback use VBRI/VBRX with a decoder that supports this extension, e.g. Poikosoft libmpg123 1.34.1 mp3PRO. Do not independently trim again if the decoder has already applied the metadata.

## SIMD and independent instances

```c
lame_set_vector_routines(g, "auto"); /* default */
```

Supported explicit names: `none` (scalar), `sse2`, `avx`, `avx2`. The latter requires FMA3 where necessary for Float64. Check support and initialization result for explicit selections. `lame_get_vector_routines(g)` returns the selected tier after successful initialization, not a guarantee that every kernel uses that ISA. Auto dispatch considers CPU and OS state; individual kernels may use lower tiers from the active profile.

Create one separate `lame_t` for each encoding job. No independent job shares mutable encoder state; do not make concurrent calls on the same handle. The extension uses the same standard flush/close lifecycle.

Frontend options: `--mp3pro`, `--mp3pro-lc-stereo` (or `--lc-stereo`), `--mp3pro-stereo` (or `--no-lc-stereo`). The API is authoritative for application integrations.

## Blade-compatible Windows DLL (lame_enc.dll)

The legacy `beInitStream` remains ordinary MP3. The extended interface
provides a separate entry point; the packed `BE_CONFIG` structure and all
existing entry points and ordinals are unchanged.

```c
BE_ERR beInitStreamMP3PRO(PBE_CONFIG config, DWORD mode,
                        PDWORD samples, PDWORD buffer_size,
                        PHBE_STREAM stream);
```

Include `windows.h` and `BladeMP3EncDLL.h` from the Dll directory. Resolve
`TEXT_BEINITSTREAMMP3PRO` with `GetProcAddress` using the
`BEINITSTREAMMP3PRO` function-pointer type (cdecl).

| mode | Meaning |
|---|---|
| `BE_MP3PRO_AUTO` | Allow the core's automatic LC-Stereo selection; also used for mono. |
| `BE_MP3PRO_STEREO` | Explicitly disable LC-Stereo, including automatic selection. |
| `BE_MP3PRO_LC_STEREO` | Require two-channel input and explicit LC-Stereo. |

For a 44.1 kHz, 48 kbit/s LC-Stereo CBR stream, initialize the original
LHV1 structure and use the new entry point:

```c
BE_CONFIG cfg = {0};
DWORD samples = 0, room = 0;
HBE_STREAM stream = NULL;

cfg.dwConfig = BE_CONFIG_LAME;
cfg.format.LHV1.dwStructVersion = CURRENT_STRUCT_VERSION;
cfg.format.LHV1.dwStructSize = sizeof(cfg);
cfg.format.LHV1.dwSampleRate = 44100;
cfg.format.LHV1.nMode = BE_MP3_MODE_STEREO;
cfg.format.LHV1.dwBitrate = 48;
cfg.format.LHV1.nPreset = LQP_NOPRESET;
cfg.format.LHV1.bWriteVBRHeader = TRUE; /* VBRI + VBRX for SBR */

BE_ERR err = init_mp3pro(&cfg, BE_MP3PRO_LC_STEREO,
                        &samples, &room, &stream);
```

Here `init_mp3pro` is the function pointer resolved from the DLL. CBR uses
`dwBitrate`; ABR uses `bEnableVBR=TRUE`, `nVbrMethod=VBR_METHOD_ABR` and
`dwVbrAbr_bps` (e.g. 44000 for 44 kbit/s); VBR uses `bEnableVBR=TRUE`,
`nVbrMethod=VBR_METHOD_MTRH`, `nVBRQuality` and `dwVbrAbr_bps=0`.
Use `dwBitrate=0` for ABR/VBR unless setting a minimum deliberately.
The underlying encoder validates legal mp3PRO profiles; MPEG-1-specific
quality presets are not mp3PRO profiles.

Allocate the returned buffer size. Feed full-rate PCM in blocks of the
returned sample count (across channels for `beEncodeChunk`, per channel
for `beEncodeChunkFloatS16NI`). SBR uses 1152 full-rate samples per input
channel; LC-Stereo requires both channels even though its MPEG core is
mono. Use `beDeinitStream` for the final flush. If the tag option is enabled,
write the complete stream to a seekable file and call `beWriteInfoTag`
with that specific handle to finalize VBRI/VBRX and release it. Without a
tag, close using `beCloseStream`. Do not use the legacy global
`beWriteVBRHeader` path for concurrent streams.

The DLL additionally exports `lame_enable_mp3pro` and
`lame_enable_mp3pro_lc_stereo` plus core configuration, PCM encode,
SIMD selection and tag functions for applications using the direct LAME API.
Call these on a handle returned by `lame_init`, before `lame_init_params`;
do not change an initialized Blade stream. The DLL's legacy export ordinals
remain identical; bind direct API functions by name rather than assuming
all ordinals match a different DLL.
