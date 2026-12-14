# DeepLST ensemble LST forecasting for East Africa: the WeatherGenerator hackathon plan

This folder is the entry point for the WeatherGenerator community hackathon (Jena, 26-28 January 2027) project. The project produces hourly, 10-day **ensemble land surface temperature (LST) forecasts** for East Africa with DeepLST. The forcing comes from forecasts, not reanalysis:
* the IFS ensemble (ECMWF open data, 0.1 deg);
* AIFS-ENS v2 run in-house, made hourly with HourGlass.

WRF 4 km provides a physics benchmark and downscaling targets.

**Main document:** [`deeplst-combined-scientific-plan.md`](deeplst-combined-scientific-plan.md). It covers the abstract, components and their state, hypotheses H1-H6, experiment arms, region and periods, verification, work plan, compute and risks.

---

## How the pieces connect

```
                          SEVIRI LST (truth, 7-day lookback)
                                        |
 IFS ENS 0.1 deg (open data, 50 m) --> 3-hourly to hourly ----------+
                                                                    |
 AIFS-ENS v2 (in-house, 51 m) --> HourGlass (hourly) --+            +--> DeepLST --> ensemble LST
                                                       |            |     (arms I9, A1-A3, M)
                         ERA5 to ERA5-Land U-Net (9 km)+------------+
                                                                    |
 ERA5 + ERA5-Land (reanalysis) -----------------------------------+--> DeepLST (arm R, upper bound)

 WRF 4 km (GPU) --> skin temperature vs SEVIRI (arm WRF-T); training targets for the 4 km U-Net
 WeatherGenerator fine-tuned on SEVIRI LST (arm W)
```

## Document map

| Topic | Document | What it gives the hackathon plan |
|---|---|---|
| **The plan** | [`deeplst-combined-scientific-plan.md`](deeplst-combined-scientific-plan.md) | design, arms, scores, timeline |
| AIFS-ENS v2 operational run | [`../fp16FahamuAIFSv2/README.md`](../fp16FahamuAIFSv2/README.md), [`LOCAL_GPU_RUN.md`](../fp16FahamuAIFSv2/LOCAL_GPU_RUN.md), [`CYCLE_DATA_INVENTORY.md`](../fp16FahamuAIFSv2/CYCLE_DATA_INVENTORY.md) | the 51-member forcing system; which fields and steps each cycle stores |
| AIFS-ENS hindcasts (any past date) | [`../bc-fp16FahamuAIFSv2/README.md`](../bc-fp16FahamuAIFSv2/README.md), [`COLAB_PLAN.md`](../bc-fp16FahamuAIFSv2/COLAB_PLAN.md) | ERA5-started members with EDA perturbations; Colab cost model; the route to MAM 2024 and DJF hindcast forcing |
| HourGlass (hourly from 6-hourly) | [`../hourglass-aifs-ens/HOURGLASS_PLAN.md`](../hourglass-aifs-ens/HOURGLASS_PLAN.md), [`RUNBOOK_20261210.md`](../hourglass-aifs-ens/RUNBOOK_20261210.md) | arm A2; measured cost (16.5 s per window on an L4); the 51-member test; the verification still to do |
| WRF on GPU, overview | [`../staggered-grid-wrf-gpu/README.md`](../staggered-grid-wrf-gpu/README.md) | index of all WRF documents |
| WRF 10-day 6 km run | [`../staggered-grid-wrf-gpu/test-12km-6km/RESULTS-10DAY.md`](../staggered-grid-wrf-gpu/test-12km-6km/RESULTS-10DAY.md) | the 8-18 December 2026 run used for arm WRF-T (`TSK` output) |
| WRF 4 km | [`../staggered-grid-wrf-gpu/test-12km-4km/RESULTS-4KM.md`](../staggered-grid-wrf-gpu/test-12km-4km/RESULTS-4KM.md) | convection-permitting run; rain-extreme behaviour |
| WRF inputs and outputs | [`../staggered-grid-wrf-gpu/INPUT-OUTPUT-VARIABLES.md`](../staggered-grid-wrf-gpu/INPUT-OUTPUT-VARIABLES.md) | the variables available for LST comparison and forcing |
| WRF cost | [`../staggered-grid-wrf-gpu/WRF-GPU-VS-CPU.md`](../staggered-grid-wrf-gpu/WRF-GPU-VS-CPU.md) | GPU vs CPU cluster; 4 km speed |
| U-Net downscaler (WRF target) | [`../staggered-grid-wrf-gpu/downscaler/MAM-4KM-DOWNSCALER-PLAN.md`](../staggered-grid-wrf-gpu/downscaler/MAM-4KM-DOWNSCALER-PLAN.md) | MAM 2019-2026 4 km targets, U-Net vs Anemoi graph, CRPS training, parallel production |
| ERA5-driven WRF training set | [`../staggered-grid-wrf-gpu/era5-6km/PLAN-ERA5-6KM.md`](../staggered-grid-wrf-gpu/era5-6km/PLAN-ERA5-6KM.md) | re-initialised vs nudged designs; ERA5 from the ARCO store |
| 12 km all-Africa option | [`../staggered-grid-wrf-gpu/africa-12km/AFRICA-12KM-PLAN.md`](../staggered-grid-wrf-gpu/africa-12km/AFRICA-12KM-PLAN.md) | reusing one Africa run for several regional nests; Colab and 48 GB cards |
| Repository overview | [`../README.md`](../README.md) | weekly cycles, stores, verification |

External sources:
* DeepLST code: https://github.com/EarthyScience/deep_lst
* HourGlass checkpoint: `met-no/Bris-HourGlass` on Hugging Face
* ECMWF open data: `s3://ecmwf-forecasts` (`ifs/0p1/enfo`, `aifs-ens/0p25/enfo`)
* Hackathon: https://events.ecmwf.int/event/582/

---

## Readiness for the hackathon (as of 14 December 2026)

| Item | State | Next action |
|---|---|---|
| Scientific plan | **written** | review with the team |
| AIFS-ENS v2, 51 members | **operational** (weekly cycles) | run 0-240 h for the common cycles with full N320 state kept |
| HourGlass on AIFS-ENS v2 | **runs** (51 members, 6-72 h; anchors exact) | extend to 6-240 h; verify against stations, IMERG and ERA5 hourly |
| AIFS-ENS hindcasts | **routine exists** (bc-fp16 Phase A) | build MAM 2024 and DJF starts for the hindcast set |
| IFS ENS 0.1 deg data | **checked**: 50 members, every DeepLST variable, from 20 October 2026 | write the byte-range download and crop for the 15 fields |
| WRF benchmark run | **done** (6 km, 8-18 December; 4 km 12 h test) | compare `TSK` with SEVIRI LST |
| DeepLST code | public (BSD-3) | install (`uv`, `eodata` v0.3 with GDAL) and pass its tests |
| DeepLST weights and data stores | **not available** | ask the authors; otherwise prepare an East Africa selection and retrain |
| SEVIRI LST, ERA5, ERA5-Land for the box | not collected | choose the box with the LST-validity climatology; download the lookback and verification windows |
| Forcing adapter (forecast fields to DeepLST inputs) | not written | write: names, units, accumulations, `msl` to `sp`, `tcw` to `tcwv`, soil levels |
| WeatherGenerator | not started | read the tutorials; prepare the SEVIRI LST dataset in Anemoi format |
| Team talk (5 min, day 1) | not started | build from the plan's abstract and arms table |

**In short:** the forecast side is ready or nearly ready (AIFS-ENS, HourGlass, open data, WRF). The DeepLST side is not: install, weights or data, forcing adapter and SEVIRI data are the critical path before 26 January.
