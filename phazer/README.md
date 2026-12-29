# Phazer

Phazer views interferograms saved by Interferomatic's Collect Bulk Data mode, and can filter a whole record in place.

```bash
cd phazer
python3 main.py [file]
```

With no path, Phazer opens `~/Desktop/uv_4s_9th_2.bin` when that file is present. Use the same system `python3` as Interferomatic (`python3 main.py`). Dependencies are Dear PyGui, NumPy, and SciPy (`phazer/requirements.txt`).

The raw file is little-endian int16 with no header. The sidecar `name.bin.bulk.json` supplies the sample rate and the digitizer scale. Phazer reads the entire file into memory and converts every sample to volts as IEEE binary128: a 113-bit significand in 16 bytes, computed with GCC `__float128` and libquadmath. A 400 million sample record is about 6.4 GB in that form. Apply keeps a second copy, so a full-length transform needs roughly that much free memory again. If it does not fit, Apply stops and the raw trace stays. Binary128 arithmetic on this CPU is software, so a full-record filter takes longer than a hardware float.

The window is a vertical stack. The interferogram is on top. The spectrogram in the middle is off until you enable it, and it is only a placeholder: a full-record FFT spectrogram does not fit in memory on this machine, so Phazer does not compute one. Filters and Phazer settings are along the bottom.

Display can show the whole record, or a stack of the center bursts. The stack keeps a window of a chosen width around each burst. That width is the bucket size times the number of colored blocks: each block is the average of that many samples. The image draws one burst per row. The model draws each burst as a slice and stacks the slices along the horizontal axis. Drag the model to turn it, right-drag to pan, and use the wheel to zoom. Export model writes a glTF `.glb` file with the same colors. Use the filtered trace after a Hilbert envelope if you want the outline of each burst instead of the raw samples.

Transforms run on the whole record, in this order: high/low pass, bell, then the Hilbert envelope. They are zero-phase (forward and back), so the filtered trace stays lined up with the raw one. Forward-and-back doubles the slope, and doubles a bell's decibels, so the bell is designed at half the requested gain. A Butterworth or Linkwitz-Riley cutoff lands near −6 dB on the trace. Bessel uses a constant-group-delay design frequency. The Hilbert envelope is the magnitude of the analytic signal, from a binary128 FFT. Long records are transformed in overlapping blocks because one FFT of the whole file does not fit.

High/low pass can be Butterworth, Bessel, or Linkwitz-Riley. Slope is dB/octave (Butterworth and Bessel step by 6, Linkwitz-Riley by 12). The bell takes a center frequency, Q, and gain. Nothing is filtered until you press Apply. Apply can be cancelled. Changing the sample rate clears the transformed trace and redraws the time axis.

The font scale starts from `phazer/config.json` when that file exists, otherwise from Interferomatic's `config.json`. Change scale writes only `phazer/config.json`.
