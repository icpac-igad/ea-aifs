# staggered-grid-wrf-gpu: WRF on one GPU (gpuwm / ArWen) for East Africa and AIFS-ENS v2 downscaling

Sizing studies, configs and runners for running WRF-ARW on a single GPU with **gpuwm 3.0.5** (ArWen, the CUDA port of
WRF; WOOF namelists) on an RTX 5000 Ada (30 GiB). Written 2026-11-24 to 2026-11-25. Memory and disk figures come from
`gpuwm check` and gpuwm's estimators on a CPU-only install; run times are scaled from timings on other cards.
**Nothing here has run on the GPU yet.** Paths such as `/tank` and `/var/tmp` refer to that machine's disks.

The aim is a WRF training set at 6 km (staggered, native WRF grid) for a downscaler applied to AIFS-ENS v2 output,
plus IFS-driven forecast setups from 12 km down to sub-km over Greater Nairobi.

## Documents

| File | What |
|---|---|
| `PLAN.md` | East Africa (15S-25N, 20-53E) from IFS: 12 km / 3 km Kenya nest test plan, IFS 0.1 deg at 3 and 6 km, 156-run training cost (local, Colab T4, rented, CPU cluster), Mac M3 feasibility |
| `COMPUTE-EXPLAINED.md` | What WRF solves in each cell, why cost scales as dx^-3, Fortran MPI patches/halos vs GPU-resident kernels, worked 6 km example |
| `era5-6km/PLAN-ERA5-6KM.md` | ERA5-driven 6 km training set: re-initialised vs spectrally nudged designs, memory, GPU time, storage, pilot; section 9: weekly Monday starts 2019-2026 as a CERRA-like target for a U-Net downscaler of AIFS-ENS |
| `era5-6km/AIFS-WRF-VARIABLES.md` | Spectral nudging in WRF, model levels vs pressure levels (10 hPa top for 50 hPa), mapping of the 119 AIFS-ENS v2 fields to WRF output |
| `africa-12km/AFRICA-12KM-PLAN.md` | 12 km all-Africa outer grid with 6 km nests: GPU memory (48 GB / 80-96 GB cases), the 2019-2026 weekly plan on it, Colab Pro+ compute units vs rented or owned 48 GB cards, and reusing a stored 12 km run for other 6 km regions |
| `INPUT-OUTPUT-VARIABLES.md` | Fields WRF needs to start (IFS open data as read in the test run; ERA5 from the ARCO store on Google Cloud, 1940 to about a week ago), the wrfout variables written, and the committed scripts |
| `WRF-GPU-VS-CPU.md` | One GPU vs a CPU cluster for the 10-day 12 + 6 km run: about 160 cores / 100-150 GB to match 15.3 h, AWS CPU about $75 vs GPU $8-28 per run (about 1/4) and why; measured 4 km streamed speed (21 min per simulated hour, about 5.5x slower than 6 km) |
| `downscaler/MAM-4KM-DOWNSCALER-PLAN.md` | After WRF: MAM-first 4 km ERA5-driven targets (2019-2026), critical review of the earlier plans, U-Net on the WRF grid vs an Anemoi graph on N320/O2560, imitating AIFS-ENS CRPS training, cost, evaluation |
| `test-12km-4km/RESULTS-4KM.md` | First 4 km run (12 h, streamed on a 30 GB card): speed, checks, and why convection-permitting 4 km matters for rain extremes (2.5-4x the area of heavy 3 h rain, hourly rates to 91 mm/h, 0.4x the wet area of 6 km KF) |
| `nairobi/NAIROBI-SUBKM.md` | IFS 0.25 deg -> 12 -> 3 -> 0.75 km and IFS 0.1 deg -> 3 -> 0.75/0.6/0.5 km over Greater Nairobi; largest sub-km nest that fits |

## Configs and scripts

| File | What |
|---|---|
| `ea12_smoke6h`, `ea12_10d`, `ea12_3km_kenya_24h`, `ea12_3km_kenya_10d`, `ea6_10d` (`.toml` + `.namelist.wps`) | IFS-driven East Africa test runs (12 km, 12 + 3 km Kenya nest, 6 km from IFS 0.1 deg) |
| `ea.geojson`, `kenya.geojson`, `nairobi/greater-nairobi.geojson` | Domain polygons for `gpuwm domain --polygon` |
| `run_test.sh` | Step-by-step runbook for the test runs (copy-paste, not end to end) |
| `era5-6km/*_template.toml` + `.namelist.wps` | Templates: A `ea6_era5_reinit` (fits 30 GiB), B `ea6_era5_nudged_weekly` (needs 48 GB), C `ea7_era5_nudged_weekly` |
| `era5-6km/make_segments.py` | Writes `segments/<design>/<id>/` configs; default 2023-2025 (548 / 157 / 157), or e.g. `--from 2019-01-01 --to 2027-01-01 --monday` for 418 weekly Monday segments. Generated output is not committed; rerun to rebuild |
| `era5-6km/run_segments.sh` | Sequential runner: `gpuwm go`, `gpuwm ml-export --append` into one Zarr, clean up |
| `test-12km-6km/` | One-start IFS test: 12 km outer grid with a concurrent 6 km East Africa nest (25.95 GiB), smoke 6 h / 24 h / 10-day configs, `run.sh` runbook, README |
| `africa-12km/africa12_*.toml` | 12 km all-Africa configs (alone, with the 6 km EA nest, and nudged sizing variants) |
| `tools/check_wrf_io.py` | Checks a run's inputs (IFS GRIB2 against the manifest and the fields gpuwm reads; ERA5 netCDF) and outputs (gaps, history_vars, NaN, ranges, rain, city values) |
| `nairobi/s1_*`, `nairobi/s2_*` | Ladder 1 (IFS 0.25 deg) and ladder 2 (IFS 0.1 deg) sub-km configs |

Before running any config: set the cycle date (`[experiment] start_time` and `[fetch] cycle`), download the geography
(`gpuwm fetch-geog --config ...`), and run `gpuwm check --vram-gib 30` on it.
