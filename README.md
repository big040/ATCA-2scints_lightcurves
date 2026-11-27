# ATCA-2scints_lightcurves

Flux density light curves from Australia Telescope Compact Array (ATCA) observations of two scintillating radio sources (`J0425-5906` and `J04362-5951`) across seven epochs in 2023 Oct–Dec at two observing bands (`5500 MHz` and `9000 MHz`).

## Repository Contents

- `*.cal_I2`: 28 ASCII light-curve files (one per epoch, source, and frequency).
  - Line 1 contains the epoch date (and source/frequency for all epochs except `2023OCT31`, where line 1 is a directory path and line 7 holds `File # 1  = <source>_c.<freq>.cal`).
  - Data begin on line 12 with four columns: `UT seconds (from 00:00 UT on epoch date)`, `flux density (Jy)`, `0.0`, and `standard error (Jy)`.
- `plot_lightcurves.py`: Python script using `numpy` and `matplotlib` to parse all `.cal_I2` files and generate the light-curve figures.
- `lightcurves_overview.png`: Multi-epoch comparison grid across both sources, both frequencies, and all 7 epochs.
- `lightcurves_j0425-5906.png`: Full Oct–Dec 2023 UTC timeline and zoomed per-epoch panels for `J0425-5906`.
- `lightcurves_j04362-5951.png`: Full Oct–Dec 2023 UTC timeline and zoomed per-epoch panels for `J04362-5951`.

## Usage

```bash
python3 plot_lightcurves.py
```

Requires Python 3 with `numpy` and `matplotlib`.
