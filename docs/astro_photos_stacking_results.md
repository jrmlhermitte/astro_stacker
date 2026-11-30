# Deep-Sky Stacking Results & Methods (`astro_photos`)

This document records the exact datasets, frame selections, `astro_stacker` methods/CLI invocations, engine enhancements, and quantitative outcomes from stacking the deep-sky astrophotography sets in `/home/julien/projects/astro_photos` (branch `feat/stack-astro-photos`).

---

## 1. Engine Enhancements Added on `feat/stack-astro-photos`

1. **Dynamic Canon 14-bit RGGB Sensor Geometry (`types.hpp`, `raw_loader.cpp`):**
   - Replaced compile-time Canon EOS 1100D (Rebel T3) constants with runtime sensor geometry populated from `LibRaw::imgdata.sizes` via `configure_sensor_geometry_from_directory()` / `set_sensor_geometry()`.
   - Automatically supports both **Canon EOS 1100D (T3)** (`4352×2874` raw / `4290×2856` active, `left_margin=62`) and **Canon EOS 700D (T5i)** (`5280×3528` raw / `5208×3476` active, `left_margin=72`, 14-bit RGGB, ~2048 ADU black pedestal).
2. **Optional `--darks` (`main.cpp`, `calibration.cpp`):**
   - When `--darks` is omitted, `calibrate_light_cfa()` performs per-row smoothed optical-black pedestal subtraction without dark subtraction, enabling darkless sequences (e.g., Custer M42 and Hamptons M42).
3. **256-Frame Stack Buffers (`integrator.cpp`, `flat_field.cpp`):**
   - Raised fixed per-pixel stack buffers from `64` to `256` frames.
4. **Out-of-Core NVMe Streaming (`FrameCache`, `--cache-dir <dir|auto|none>`):**
   - Automatically activates when estimated demosaiced float32 RGB footprint exceeds 2.5 GB (e.g., 90 × 18.1 MP T5i frames = 19.55 GB).
   - Streams calibration/demosaicing in bounded parallel threads (`min(threads, 4)`), streams `lum_clean` one frame at a time in EM registration Phase B (M-step and E-step), uses `float32` 4×4 grids in synthetic flat-fielding, and performs **192-row horizontal strip-streamed integration** with on-the-fly flat division.
   - Verified **bit-for-bit identical** (`max_abs_diff = 0.0`) against the in-RAM path on `custer_m51_300s`.
   - Reduced peak RSS on the 90-frame M104 EM + flat-field stack from **>26 GB (OOM)** down to **3.54 GB (0 swaps)** in **7m 15s** wall-clock time.

---

## 2. Quantitative Results Summary

All linear luminance metrics are computed on the interior ROI (`[128:-128, 128:-128]`) of the 32-bit IEEE-754 linear TIFF (`L = 0.25 R + 0.50 G + 0.25 B`).

| Run ID | Target & Date | Camera & Geometry | Frames Used | Calibration | Registration / Stacking / Flat Method | Matched | Reg RMS (px) | Sky Med | Sky MAD | `p99.99 − med` | Peak SNR | Corner / Ctr | Wall Time |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `custer_m51_300s` | **M51 Whirlpool Galaxy** (2017-03-18) | EOS 1100D (`4290×2856`) | `IMG_3787`–`3790` (`4×300s`, ISO 1600) | `IMG_3792`–`3799` (`8×299s` darks) | `--reg-mode stars --stack-mode winsorized` | 4 / 4 | 0.24–0.39 | 106.78 | 15.65 | 1362.6 | **87.0** | 0.717 | 2.5 s |
| `custer_m51_300s_em` | **M51 Whirlpool Galaxy** (2017-03-18) | EOS 1100D (`4290×2856`) | `IMG_3787`–`3790` (`4×300s`, ISO 1600) | `IMG_3792`–`3799` (`8×299s` darks) | `--reg-mode stars --stack-mode em` | 4 / 4 | 0.24–0.39 | 106.46 | 15.63 | 1346.2 | 86.1 | 0.716 | 3.6 s |
| `custer_m42` | **M42 Orion Nebula** (2017-03-17) | EOS 1100D (`4290×2856`) | `IMG_3767`–`3777` (`11×29s`, ISO 1600) | OB pedestal only | `--reg-mode stars --stack-mode winsorized` | 11 / 11 | 0.37–0.61 | 44.66 | 8.72 | 9238.3 | **1059.1** | 0.718 | 3.9 s |
| `custer_m42_clean13` | **M42 Orion Nebula** (2017-03-17) | EOS 1100D (`4290×2856`) | `IMG_3764, 3766` (`2×59s`) + `3767`–`3777` (`11×29s`) | OB pedestal only | `--reg-mode stars --stack-mode winsorized` | 13 / 13 | 0.37–0.78 | 44.24 | 8.35 | 8793.0 | **1053.3** | 0.698 | 4.5 s |
| `hamptons_m42_clean5` | **M42 Orion Nebula** (2017-03-29) | EOS 1100D (`4290×2856`) | `IMG_3869` (`5s`) + `3870`–`3873` (`4×15s`, ISO 1600) | OB pedestal only | `--reg-mode stars --stack-mode winsorized` | 5 / 5 | 0.50–0.86 | 15.37 | 10.63 | 10534.9 | **990.9** | 0.248 | 2.2 s |
| `hamptons_widefield_3` | **Wide-Field Night Sky** (2017-03-29) | EOS 1100D (`4290×2856`) | `IMG_3876`–`3878` (`3×30s`, ISO 1600/400) | OB pedestal only | `--reg-mode stars --stack-mode winsorized` | 3 / 3 | 0.45–1.07 | 332.45 | 126.69 | 3577.7 | 28.2 | 0.655 | 1.8 s |
| `nick_m104_20` | **M104 Sombrero Galaxy** (2017-06-02) | EOS 700D (`5208×3476`) | First 20 of `IMG_9594`–`9727` (`20×30s`, ISO 800) | `Darks/` (`20×30s`) | `--reg-mode stars --stack-mode winsorized` | **1 / 20** (failed) | — | 41.00 | 5.88 | 289.7 | 49.3 | 0.863 | 14.3 s |
| `nick_m104_20_em` | **M104 Sombrero Galaxy** (2017-06-02) | EOS 700D (`5208×3476`) | First 20 (`20×30s`, ISO 800) | `Darks/` (`20×30s`) | `--reg-mode em-image --stack-mode em` | **20 / 20** | ~0.01 (post σ) | 40.88 | 4.12 | 484.4 | 117.5 | 0.858 | 42.2 s |
| `nick_m104_20_em_flat` | **M104 Sombrero Galaxy** (2017-06-02) | EOS 700D (`5208×3476`) | First 20 (`20×30s`, ISO 800) | `Darks/` (`20×30s`) | `--reg-mode em-image --stack-mode em --flat-mode full-iter` | **20 / 20** | ~0.01 (post σ) | 43.43 | 4.14 | 506.7 | 122.5 | **0.969** | 56.8 s |
| `nick_m104_90_em_flat_v2` | **M104 Sombrero Galaxy (Full, Fixed)** (2017-06-02) | EOS 700D (`5208×3476`) | All 90 (`90×30s` = 45 min, ISO 800) | `Darks/` (`20×30s`) | `--reg-mode em-image --em-max-shift 512 --em-angle-search 2.0 --stack-mode em --flat-mode full-iter` | **90 / 90** (`N_eff=89.5`, `NCC 0.73–0.88`) | ~0.01 (post σ) | 43.22 | **2.00** | **527.2** | **264.0** | **0.971** | 455.2 s (3.54 GB RSS) |

---

## 3. Per-Target Notes & Lessons Learned

### M104 — Sombrero Galaxy (`photos/170603-nick`)
- **Why star registration failed:** Consistent with the original DeepSkyStacker `NrStars = 0` logs, `astro_stacker --reg-mode stars` detected only **1 star** in the reference frame (`IMG_9605.CR2`), leaving 0 triangles and 0/19 matched frames.
- **Why EM succeeded:** Full-image cryo-EM-style registration (`--reg-mode em-image`) aligned the extended galaxy + faint field directly:
  - On the 20-frame subset, all 20/20 frames locked on with `NCC = 0.726–0.840`, zero posterior entropy, and `0.01 px` posterior σ, boosting SNR **2.38×** (`49.3 → 117.5`).
  - Adding `--flat-mode full-iter` removed ~13–14% center-to-corner vignetting and ~1.0–1.3% dust-mote RMS, improving corner/center flatness from `0.858` to `0.969` (20 frames) / `0.944` (90 frames).
  - On the full **90-frame** (45-minute) run with expanded coarse EM search bounds (`--em-max-shift 512 --em-angle-search 2.0`), **all 90/90 frames** locked cleanly across the mid-session dark/bias break (`dy = -358.9..+43.7 px`, `dtheta = -2.64°..+0.48°`, `NCC = 0.727–0.879`, `max_entropy = 0.000`, `kish_n_eff = 89.48 / 90`), eliminating the shifted-up ghost caused by the old `160 px` search cap. Sky MAD dropped to **`2.00`** (matching the theoretical $\sqrt{90/20} \approx 2.12\times$ noise reduction from 20 frames), peak SNR reached **`264.0`** (5.35× over star registration), and corner/center sky flatness reached **`0.971`** in **3.54 GB peak RSS** with zero swaps.

### M51 — Whirlpool Galaxy (`photos/17-03-18-custer-whirlpool`)
- Separated lights (`IMG_3787`–`3790`, 4 × 300s) and matching darks (`IMG_3792`–`3799`, 8 × 299s) from the M42 sequence in the same folder.
- All 4 frames registered at `0.24–0.39 px` RMS (`30–54` star inliers). `winsorized` and `em` stacking achieved nearly identical sky noise (`15.65` vs `15.63`) and SNR (`87.0` vs `86.1`), with EM flagging 1.5–2.3% outlier pixels.
- Additional variable-exposure frames `IMG_3784` (64s, 26 inliers, 0.22 px RMS) and `IMG_3791` (151s, 17 inliers, 0.92 px RMS) also match M51; `IMG_3781`–`3783` did not match (`0` inliers).

### M42 — Orion Nebula (`photos/17-03-18-custer-whirlpool` & `photos/17-03-29-hamptons-astrophotos`)
- **Custer M42:** `IMG_3767`–`3777` (11 × 29s) + `IMG_3764, 3766` (2 × 59s) all registered cleanly (`13/13`, `39–59` inliers, `0.37–0.78 px` RMS) using optical-black pedestal calibration (`--darks` omitted). Earlier test shots `IMG_3758`–`3762` had different framing/rotation and did not match.
- **Hamptons M42:** `IMG_3869` (5s) + `IMG_3870`–`3873` (4 × 15s) registered cleanly (`5/5`, `15–56` inliers, `0.50–0.86 px` RMS). `IMG_3866`–`3868` had different framing; `IMG_3876`–`3878` turned out to be a separate wide-field lens sequence (`377` stars, `2.34 px` FWHM), stacked separately as `hamptons_widefield_3` (`3/3` matched).

### Deferred Non-Star Targets (Tier 2)
- `17-03-29-hamptons-astrophotos/Moon/290317_222339/` (366 × 16-bit `.tif` lunar lucky imaging), `17-03-19-sun-astrophotos` (45 `.CR2` solar disk), `17-08-21-eclipse` (210 bracketed `.CR2` solar eclipse), and `15-04-14`/`15-04-13` Jupiter (Nikon D90 `.NEF`) contain no field stars and require surface phase-correlation / limb-centroiding lucky-imaging pipelines rather than deep-sky star/EM registration.
