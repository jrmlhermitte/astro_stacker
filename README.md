# Astro Stacker

> **Work in Progress (WIP) — Single Camera Only:** This project is actively evolving and **currently only works with raw `.CR2` exposures from a Canon EOS 1100D (Rebel T3)** (hardcoded 14-bit RGGB sensor geometry, optical-black strip, and ADU validation bounds). It will reject files from other cameras until dynamic `LibRaw` sensor support is implemented—see [Camera Support & Adapting to Other Cameras](#camera-support--adapting-to-other-cameras) below.
>
> **Development Note:** Much of the C++20 implementation, evaluation harness, and documentation was **heavily AI-assisted** (making it possible to build in limited spare time) and **human-directed & validated** against real astrophotography data. Read the full story behind how this was built in the companion blog post: [Hill-Climbing an Astro Stacker with Carbon](https://jrmlhermitte.github.io/2026/11/26/hill-climbing-an-astro-stacker-with-carbon.html).

A fast, pure-CPU **C++20 / OpenMP** deep-sky astrophotography stacking engine for raw DSLR exposures.

Built from first principles to recover faint deep-sky signal near the Poisson sky floor amidst unguided mount drift, celestial field rotation, outdoor sensor cooling, sensor-locked dust motes, optical vignetting, and corrupted raw bitstreams.

| Single Raw Reference (M57 Ring Nebula) | Stacked Output (`astro_stacker`) |
| :---: | :---: |
| ![M57 Single Reference](paper/figures/m57_single_ref.png) | ![M57 Stacked](paper/figures/m57_stack_best.png) |

| Unflattened Stack (M31 Andromeda) | Blind Synthetic Flat-Fielded Stack |
| :---: | :---: |
| ![M31 Unflattened](paper/figures/m31_unflattened_raw.png) | ![M31 Flat-Corrected](paper/figures/m31_flat_corrected.png) |

---

## Features

- **Strict RAW Validation & Partial-Row Salvage** — Thread-safe `LibRaw` decoding with lossless-JPEG bitstream validation, 14-bit ADC sanity gates, and row-level salvage for partially corrupted exposures.
- **Thermal-Aware Dark Calibration** — Per-row optical-black pedestal smoothing, temporal Winsorized Sigma-Clipped master dark, and per-frame hot-site thermal dark scaling ($\alpha$).
- **Linear RGGB Demosaicing** — Exact 5x5 Malvar–He–Cutler linear demosaicing without floor clipping.
- **Geometric Hashing Registration** — Autonomous sharpest-frame selection, Valdes chiral triangle geometric hashing, 4-DOF similarity / 6-DOF affine refinement, photometric flux scaling, and PSF/SNR frame weighting.
- **Synthetic Sensor-Space Flat-Fielding** — Optional blind estimation of radial optical vignetting and sensor-locked dust motes directly from light frames (with save/load support for cross-target flat calibration).
- **High-Fidelity Integration** — Partition-of-unity Lanczos-3 resampling, differential planar sky matching, and per-pixel temporal Winsorized Sigma Clipping.
- **Multiple Export Formats & Machine-Readable Telemetry** — Exports 32-bit IEEE-754 linear TIFF, 16-bit auto-stretched preview TIFF, 32-bit linear FITS, NumPy `.npy`, and JSON registration transforms, while emitting structured JSON run telemetry to `stdout`.

---

## Requirements

- Linux (tested on Ubuntu) with a C++20 compiler (`g++ >= 10` or `clang++ >= 12`)
- OpenMP (included with `g++`)
- `libraw` development headers (`libraw_r`)
- `make` or `cmake >= 3.16` (with `pkg-config` for CMake)

### Install Dependencies on Ubuntu / Debian

```bash
sudo apt update
sudo apt install -y g++ make libraw-dev
```

*(Optional, if building with CMake: `sudo apt install -y cmake pkg-config`.)*

---

## Install & Build

### Install on Ubuntu (PPA — Recommended)

Prebuilt `.deb` packages are available via Launchpad PPA for supported Ubuntu releases (22.04 LTS `jammy`, 24.04 LTS `noble`, 26.04 LTS `resolute`, and 26.10 `stonking`):

```bash
sudo add-apt-repository ppa:jrmlhermitte/astro-stacker
sudo apt update
sudo apt install astro-stacker
```

Both `astro_stacker` and `astro-stacker` (and `man astro_stacker` / `man astro-stacker`) are installed in `/usr/bin`.

### Build from Source — Using Make

```bash
make -j$(nproc)
```

The binary is built at `cpp_stacker/build/astro_stacker`.

To install system-wide (defaults to `/usr/local/bin/astro_stacker`, with `astro-stacker` symlink):

```bash
sudo make install
```

For portable binaries without host-specific `-march=native` instructions (e.g., for `.deb` packaging):

```bash
make PORTABLE=1 -j$(nproc)
```

### Build from Source — Using CMake

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
```

Pass `-DASTRO_NATIVE_ARCH=OFF` for portable builds.

### Building a Debian / Ubuntu Package (`.deb`)

The Debian package is named `astro-stacker` (Debian Policy disallows underscores in package names) and installs `/usr/bin/astro_stacker` along with the `/usr/bin/astro-stacker` symlink and man page (`man astro_stacker` / `man astro-stacker`).

#### Standard Debian build (`dpkg-buildpackage`, recommended / PPA-ready)

```bash
sudo apt install -y debhelper dpkg-dev devscripts cmake pkg-config libraw-dev lintian
dpkg-buildpackage -us -uc -b
```

This writes `../astro-stacker_<version>_<arch>.deb`. Install it with:

```bash
sudo apt install ../astro-stacker_*.deb
```

For a signed source package and full Launchpad PPA upload / multi-release instructions, see [`docs/debian_ppa_release.md`](docs/debian_ppa_release.md).

#### Quick standalone `.deb` via CMake / CPack

If you only have CMake installed (without `debhelper`):

```bash
cmake -B build-deb -DCMAKE_BUILD_TYPE=Release -DASTRO_NATIVE_ARCH=OFF
cmake --build build-deb -j$(nproc)
cpack --config build-deb/CPackConfig.cmake -B build-deb/pkg -G DEB
sudo apt install ./build-deb/pkg/astro-stacker_*.deb
```

---

## Quick Start

Stack a directory of raw light `.CR2` frames using a directory of dark `.CR2` frames:

```bash
./cpp_stacker/build/astro_stacker \
  --lights /path/to/lights \
  --darks /path/to/darks \
  --out-tif stack_linear32.tif \
  --out-preview-tif stack_preview16.tif
```

Enable synthetic sensor-space flat-fielding (removes radial vignetting and dust motes without separate twilight/panel flat frames):

```bash
./cpp_stacker/build/astro_stacker \
  --lights /path/to/lights \
  --darks /path/to/darks \
  --flat-mode full-iter \
  --save-flat session_flat.npy \
  --out-fits stack.fits \
  --out-preview-tif stack_preview16.tif
```

Reuse a saved session flat on another target from the same optical train:

```bash
./cpp_stacker/build/astro_stacker \
  --lights /path/to/other_target_lights \
  --darks /path/to/darks \
  --load-flat session_flat.npy \
  --out-tif other_target_linear32.tif \
  --out-preview-tif other_target_preview16.tif
```

Run star-free full-image Expectation Maximization registration (`--reg-mode em-image`) and temporal EM stacking (`--stack-mode em`) for low-SNR / star-starved frames:

```bash
./cpp_stacker/build/astro_stacker \
  --lights /path/to/lights \
  --darks /path/to/darks \
  --reg-mode em-image \
  --stack-mode em \
  --em-reg-log em_reg_stats.json \
  --em-log em_stack_stats.json \
  --out-tif stack_em_linear32.tif \
  --out-preview-tif stack_em_preview16.tif
```

---

## CLI Reference

Run `astro_stacker --help` to view all options.

| Flag | Required | Description |
| :--- | :---: | :--- |
| `--lights <dir>` | Yes | Directory containing raw light `.CR2` exposures |
| `--darks <dir>` | Yes | Directory containing raw dark `.CR2` exposures |
| `--out-tif <file.tif>` | * | 32-bit IEEE-754 linear RGB TIFF |
| `--out-preview-tif <file.tif>` | * | 16-bit auto-stretched RGB preview TIFF (for quick viewing) |
| `--out-fits <file.fits>` | * | 32-bit IEEE-754 linear RGB FITS cube (`NAXIS1=W, NAXIS2=H, NAXIS3=3`) |
| `--out-npy <file.npy>` | * | 32-bit float RGB NumPy array of shape `(H, W, 3)` |
| `--out-transforms <file.json>` | * | Per-frame registration transforms, inlier counts, and weights |
| `--ref-frame <filename>` | No | Pin a specific light frame as the coordinate reference (default: auto-select sharpest) |
| `--reg-mode <mode>` | No | Registration mode: `stars` (default) or `em-image` (star-free cryo-EM-style alignment) |
| `--em-reg-log <file.json>` | No | Write detailed EM registration diagnostics and timing stats to JSON |
| `--stack-mode <mode>` | No | Temporal stacking mode: `winsorized` (default) or `em` |
| `--em-log <file.json>` | No | Write detailed EM stacking hyperparameters and stats to JSON |
| `--sim-add-noise <ADU>` | No | Inject deterministic Gaussian noise for low-SNR registration/stacking benchmarks |
| `--flat-mode <mode>` | No | Synthetic flat mode: `none` (default), `motes-self`, `motes-iter`, `full-self`, `full-iter` |
| `--flat-chroma <mode>` | No | Flat chromaticity: `coupled` (default) or `per-channel` |
| `--flat-iters <N>` | No | Iterations for `motes-iter` / `full-iter` (default: `3`) |
| `--save-flat <file.npy>` | No | Save the estimated synthetic flat field to a `.npy` file |
| `--load-flat <file.npy>` | No | Load and apply an existing flat field `.npy` file |
| `-h`, `--help` | No | Show usage and exit |
| `-v`, `--version` | No | Show version and exit |

*\* At least one `--out-*` flag must be specified.*

On completion, `astro_stacker` prints a structured JSON summary to `stdout` (frame counts, selected reference, flat-field statistics, and per-stage wall-clock timings), making it straightforward to wrap in scripts or a future UI.

---

## Daylight Astronomy Experiment (Blind EM Notes)

An experimental goal for `--reg-mode em-image` is recovering daytime stars from bright-sky exposures **without** relying on star detection or a sidereal motion prior. Because blind Soft-EM hits a sharp sample-complexity cliff ($N \propto M / \text{SNR}_{\text{frame}}^6$) below $\text{SNR}_{\text{frame}} \lesssim 1$, the capture setup needs to keep single-frame combined star SNR $\gtrsim 2$:

### Capture Checklist (Smartphone / Small Telephoto)
1. **Lens & Target:** Use a **telephoto lens (3×–5× on a phone, or DSLR telephoto)** aimed near zenith at a bright star away from the Sun (e.g., **Vega**, **Arcturus**, or **Capella**; on a 5× phone telephoto, Vega alone is $\text{SNR}_1 \approx 4\text{--}5$ per frame and nearby mag 4 stars like $\varepsilon/\zeta$ Lyrae serve as faint-star verification). Avoid the wide 1× lens for full daylight, where $\text{SNR}_{\text{frame}} \lesssim 0.8$.
2. **RAW Only:** Capture uncompressed **10-bit/12-bit RAW (`.DNG` / `.CR2`)** with all HDR, Night Mode, and computational processing disabled.
3. **Infinity Focus:** Manually focus on a distant horizon/building/cloud edge *before* tilting up, then lock focus.
4. **Exposure:** Base ISO (50–100) and manual shutter speed (~1/200 s to 1/1000 s) so the sky histogram sits around **60–75%** with **Red and Green unclipped** (Blue saturates first due to Rayleigh scattering).
5. **Stationary Burst:** Mount on a tripod/stable surface and capture **300–2,000+ frames** over **3–15 minutes** (sidereal drift across the stationary sensor automatically enables high-SNR PRNU flat-fielding).

### Processing Steps
1. **Sensor-space flat-fielding:** Divide each frame by the sensor-space temporal median to remove PRNU (~0.5–1.5%), vignetting, and dust motes (otherwise EM locks onto the sensor instead of the sky).
2. **Channel selection & high-pass:** Drop the Blue channel (use Red, or inverse-variance-weighted Red + Green) and subtract a local smooth background (~10–15 px) to suppress sky gradients and thin haze.
3. **Blind EM alignment & stacking:** Run `--reg-mode em-image --stack-mode em` (note: smartphone `.DNG` files require either a Python prototype or the planned `LibRaw` dynamic geometry generalization noted below).

---

## Camera Support & Adapting to Other Cameras

> **Current Limitation:** Out of the box, `astro_stacker` **only supports the Canon EOS 1100D (Rebel T3)** (`4352 x 2874` raw / `4290 x 2856` active, 14-bit RGGB `.CR2`, ~2048 ADU black pedestal with a left optical-black strip). Exposures from any other camera will be rejected during raw validation.

### Can it be used with other cameras?

- **Not yet without code changes**, though the core algorithms (dark calibration, Malvar–He–Cutler demosaicing, chiral triangle registration, synthetic flat-fielding, and Lanczos-3 Winsorized integration) are **camera-agnostic**.
- **Other 14-bit RGGB Canon `.CR2` bodies** (with a ~2048 ADU pedestal and left optical-black strip): can be made to work right now by updating the compile-time sensor constants in [`cpp_stacker/include/types.hpp`](cpp_stacker/include/types.hpp) and the 80% partial-row salvage constant in [`cpp_stacker/src/raw_loader.cpp`](cpp_stacker/src/raw_loader.cpp), then rebuilding.
- **Other DSLRs / mirrorless cameras (`.CR3`, `.NEF`, `.ARW`, `.DNG`, 12-bit/16-bit, or non-RGGB Bayer)** require generalizing the 5 places marked `// CAMERA-SPECIFIC` in the codebase:
  1. [`cpp_stacker/include/types.hpp`](cpp_stacker/include/types.hpp) — hardcoded `RAW_W`/`RAW_H`/`TOP_MARGIN`/`LEFT_MARGIN`/`ACTIVE_W`/`ACTIVE_H` and `OB_LEFT_*` strip bounds (replace with runtime dimensions from `LibRaw::imgdata.sizes`).
  2. [`cpp_stacker/src/raw_loader.cpp`](cpp_stacker/src/raw_loader.cpp) — `.CR2`-only extension filter, strict geometry equality check, 14-bit max (`16383`) & ~2048-pedestal underflow (`1750` / `1850`) gates, and `2285`-row salvage threshold.
  3. [`cpp_stacker/src/calibration.cpp`](cpp_stacker/src/calibration.cpp) — left optical-black strip assumption and 14-bit ADU hot-site scaling bounds (`250..9000`, `220`, `12500`).
  4. [`cpp_stacker/src/demosaic.cpp`](cpp_stacker/src/demosaic.cpp) — RGGB-only Bayer phase in `demosaic_mhc_rggb()` (needs `(r0, c0)` Bayer phase offset for `BGGR`/`GRBG`/`GBRG`, or a separate demosaicer for X-Trans).
  5. [`cpp_stacker/src/star_detector.cpp`](cpp_stacker/src/star_detector.cpp) — 14-bit star saturation cutoff (`10500.0f` ADU).

### Roadmap

- [ ] Generalize sensor geometry, Bayer phase, black/saturation levels, and file extensions dynamically via `LibRaw` for arbitrary DSLR/mirrorless cameras (`.CR2`, `.CR3`, `.NEF`, `.ARW`, `.DNG`)
- [x] Ubuntu Debian packaging (`.deb` / PPA)
- [ ] Interactive UI (desktop, web, or mobile frontend driving the `astro_stacker` core)

---

## Repository Layout

```text
.
├── Makefile                # Top-level build & install wrapper
├── CMakeLists.txt          # CMake & CPack DEB build configuration
├── debian/                 # Debian/Ubuntu packaging metadata (dpkg-buildpackage / PPA)
├── cpp_stacker/            # C++20/OpenMP stacking engine (include/, src/, Makefile)
├── paper/                  # Research paper (LaTeX source, figures, compiled PDF)
├── scripts/                # Pure-NumPy evaluation harness, torture tests, figure scripts
├── docs/                   # Man page (astro_stacker.1), research notes, and analysis
└── legacy_2020/            # Archived 2020 Python prototype referenced in the paper
```

---

## Research Paper, Blog Post & Evaluation

- **Blog Post:** [Hill-Climbing an Astro Stacker with Carbon](https://jrmlhermitte.github.io/2026/11/26/hill-climbing-an-astro-stacker-with-carbon.html) — overview of the AI-assisted, human-validated development workflow and results.
- **Technical Paper:** [`paper/astro_stacker_paper.pdf`](paper/astro_stacker_paper.pdf) — the full write-up covering the postmortem of the [`legacy_2020/`](legacy_2020/README.md) prototype, raw bitstream forensics, the 28-test adversarial evaluation harness (`scripts/evaluate.py`), evolutionary optimization results on M57 and holdout M31, and synthetic flat-fielding.

---

## License

Copyright (C) 2020–2026 Julien Lhermitte.

This project is licensed under the **GNU General Public License v3.0** — see the [LICENSE](LICENSE) file for details.
