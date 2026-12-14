# WRF at 4 km over East Africa on one GPU: first run, and why 4 km matters for rainfall extremes

The test ran on 11 December 2026 with gpuwm 3.0.5 on one RTX 5000 Ada (32 GB). It is a 12 h forecast from the IFS HRES 2026-12-08 00Z cycle. That is the same cycle, the same extent and the same method as the 10-day 6 km run (`../test-12km-6km/RESULTS-10DAY.md`).

**Status:** 12 h only. It is deterministic, has not been compared with observations, and the first hours include model spin-up. The rain figures show *how the two resolutions differ*, not which one is right.

## 1. Summary

* **It works on a 30 GB card.** The 4 km nest (918 x 1,158 x 49 = 52 M cells) needs 49.6 GiB if kept on the GPU. Streamed through host memory, it ran to completion: exit 0, output checks PASS.
* **Speed:** 21.0 min per simulated hour, so 12 h took 4 h 12 min. That is about 5.5x slower than the 6 km run, about 80-84 h for 10 days on this card. An 80-96 GB card that holds the whole grid should need about 18-20 h for 10 days (estimate).
* **Rain looks different at 4 km.** In the first 12 h, the 4 km grid, with no cumulus scheme:
  * rains on **0.4x the area** of the 6 km grid, which uses the Kain-Fritsch scheme;
  * has **2.5x the area with 25 mm or more in 3 h**, **4x the area with 50 mm or more in 3 h**, and **3x the area with 100 mm or more in 12 h**;
  * reaches hourly rates of **up to 91 mm/h**, with **3-9 thousand km2 above 20 mm/h** by hours 9-12.

  These are the intense, compact storms that matter for flash floods. A cumulus scheme spreads them out as widespread light rain.

## 2. Configuration

| | 6 km run (reference) | 4 km run |
|---|---|---|
| Outer grid (d01) | 12 km, 402 x 482 (20.6S-29.6N, 14.8-58.2E) | the same |
| Nest (d02) | 6 km, 612 x 772, ratio 2, 15 s step | **4 km, 918 x 1,158, ratio 3, 10 s step**; same corner (i/j 49), so the same extent (15.7S-25.1N, 19.9-53.1E) |
| Convection | Kain-Fritsch on both grids | Kain-Fritsch on 12 km; **none on 4 km (convection-permitting)** |
| Other physics | Morrison microphysics, YSU, Noah, RTE+RRTMGP every 12 min | the same |
| Coupling | one-way (`feedback = 0`) | the same |
| GPU memory | 25 GiB on the card | 49.6 GiB if kept on the card; **streamed**: `[tiles] mode = "on"`, `tile_nx = 306`, `tile_ny = 386` (3 x 3 tiles on d02), estimated peak 22.1 GiB |
| History | 3-hourly | hourly |
| Config | `../test-12km-6km/ea12-6_10d.toml` | `ea12-4_12h.toml` (this folder) |

**Why ratio 3 and no cumulus:**
* At 6 km, a one-way nest at ratio 2 is valid.
* But 6 km sits in the convective grey zone (about 4-10 km), where neither a cumulus scheme nor the resolved dynamics handles convection properly.
* At 4 km, convection is treated as resolved. 12 to 4 km is also an odd ratio, which keeps two-way feedback possible later.

## 3. How it ran

| Measure | Value |
|---|---|
| Fetch (cached IFS files) / preparation | 19 s / 1 min 30 s |
| Forecast, 12 h | **4 h 12 min** (21.0 min per simulated hour; between 18 and 21 throughout) |
| GPU | 29.5 GiB in use, 100 % busy, about 195 W |
| Host memory | 37 GiB peak resident (about 17 GiB pinned for streamed tiles) |
| Disk | 60 GiB for 12 h with hourly history, prepared inputs and a checkpoint |
| Output check (`../tools/check_wrf_io.py outputs`) | **PASS** on both grids: 13 hourly files each, all 43 history variables, no NaN/Inf, values in range, rain accumulating |

The pre-run memory check (`gpuwm check --alloc`) fails for this setup whatever the tile size: its probe stops at a fixed 29.20 GiB step that does not reflect streaming. The real run allocated and ran without trouble.

**Projected cost of 4 km:**

| Where | 10-day run |
|---|---|
| This card (streamed) | about 80-84 h, about 16 kWh |
| 80-96 GB card (resident) | about 18-46 h; $20-50 rented (estimate) |
| CPU cluster | about 6,000 core-hours; about $225 on AWS on demand (estimate) |

`../WRF-GPU-VS-CPU.md` has the comparison.

## 4. Rainfall in the first 12 h: 4 km vs 6 km

Both runs come from the same IFS cycle. Areas are in km2, using each grid's cell area (16 km2 at 4 km, 36 km2 at 6 km). The 6 km grid writes only 3-hourly history, so its hourly rates are not available.

### 4.1 Totals and extremes (whole 4 km/6 km nest)

| Measure | 6 km (KF) | 4 km (no cumulus) | 4 km / 6 km |
|---|---|---|---|
| Land-mean rain, 12 h | 0.62 mm | 0.32 mm | 0.5 |
| Wet area, 12 h total >= 1 mm | 2,012,000 km2 | 819,000 km2 | **0.4** |
| Share from the cumulus scheme | 85 % | 0 % | – |
| Area with a 3 h total >= 10 mm | 217,000 km2 | 161,000 km2 | 0.7 |
| Area with a 3 h total >= 25 mm | 18,900 km2 | 47,000 km2 | **2.5** |
| Area with a 3 h total >= 50 mm | 1,870 km2 | 7,790 km2 | **4.2** |
| Area with a 12 h total >= 50 mm | 10,500 km2 | 11,400 km2 | 1.1 |
| Area with a 12 h total >= 100 mm | 400 km2 | 1,230 km2 | **3.1** |
| Highest 12 h total (any point) | 158 mm | 201 mm | 1.3 |
| Highest 3 h total | 140 mm | 125 mm | 0.9 |
| Land 2 m temperature at 12 UTC | 28.8 C | 28.6 C | – |

### 4.2 Hourly intensity at 4 km

| Hour | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Highest rate, mm/h | 14 | 40 | 52 | 68 | 61 | 78 | 75 | 73 | 88 | 87 | 87 | 91 |
| Area >= 20 mm/h, km2 | 0 | 1,776 | 2,912 | 2,672 | 3,152 | 3,792 | 4,640 | 5,264 | 5,456 | 6,144 | 9,008 | 7,632 |
| Area >= 50 mm/h, km2 | 0 | 0 | 32 | 80 | 80 | 256 | 160 | 320 | 240 | 448 | 464 | 416 |

Rates and areas still grow at hour 12, so resolved convection has not finished spinning up. A longer run will give the equilibrium values.

### 4.3 By region (12 h totals and largest 3 h totals, mm)

| Region | 6 km mean / max 12 h / max 3 h | 4 km mean / max 12 h / max 3 h |
|---|---|---|
| Lake Victoria basin (3S-1N, 31-35E) | 5.96 / 150 / 139 | 4.43 / 125 / 105 |
| Kenya highlands (1.5S-1.5N, 35-38E) | 0.61 / 16 / 9 | 0.14 / **26 / 22** |
| Tanzania | 2.90 / 150 / 139 | 1.53 / 148 / 118 |
| Northern Mozambique-Malawi | 2.21 / 43 / 26 | 0.91 / **61 / 42** |
| Eastern DRC | 2.79 / 89 / 76 | 1.66 / **122 / 118** |

**Pattern:** at 4 km, regional means fall by 40-75 %, while the local maxima stay the same or rise. That is most visible in the Kenya highlands, northern Mozambique-Malawi and eastern DRC.

## 5. Why 4 km is important for detecting rainfall extremes

1. **Extremes are made by individual storms, which 6 km cannot represent.**
   * East African flash floods come from convective cells a few kilometres to a few tens of kilometres across, lasting 1-3 h: Lake Victoria night storms, afternoon storms over the highlands and the Rift, coastal squall lines.
   * At 6 km the Kain-Fritsch scheme represents them statistically. It rains early, lightly and over large areas: 85 % of the 6 km rain came from the scheme, and the wet area was 2.5x the 4 km wet area.
   * At 4 km the storms are simulated explicitly, so rain concentrates into cores with high rates (here up to about 90 mm/h). The areas above 25 and 50 mm in 3 h are 2.5-4x larger.
2. **Warnings depend on intensity and area, not on totals.**
   * Flash-flood and landslide warnings use thresholds such as 20-50 mm/h, or 50-100 mm in a few hours, over small catchments.
   * A grid that spreads rain thinly under-forecasts exactly those exceedances, while over-forecasting light-rain days.
   * The first 12 h already show both effects.
3. **The 10-day 6 km run showed the cost of the grey zone.**
   * About 1,100 mm fell over northern Mozambique-Malawi in 10 days, with 62-85 % from the cumulus scheme. That is probably over-production.
   * At the same time, the nocturnal Lake Victoria storms were weak.
   * A convection-permitting grid removes the scheme from the nest, so whether that excess persists becomes a direct test (section 7).
4. **Terrain.** At 4 km the Kenya and Ethiopian highlands, the Rift escarpments and the mountains (Kilimanjaro, Mount Kenya, Rwenzori) are better resolved. The higher maxima over the Kenya highlands and eastern DRC are consistent with that.
5. **Downstream uses depend on it:**
   * **Training targets:** a downscaler trained on WRF learns what WRF gives it. A 4 km convection-permitting target teaches intense, compact rain; a 6 km KF target teaches drizzle and smoothed peaks. See `../downscaler/MAM-4KM-DOWNSCALER-PLAN.md`.
   * **HourGlass:** the hourly downscaler applied to AIFS-ENS reaches 13-20 mm/h maxima in our test. The paper reports that it underestimates intense rates. A 4 km reference with realistic hourly peaks gives something to verify and calibrate it against.
   * **LST and impact models:** rain timing and intensity control soil wetting and the next day's surface temperature, which the DeepLST plan relies on.

## 6. Caveats

* **Spin-up:** the first 12 h are dominated by storms developing from a 0.25 deg start. Hourly maxima rose from 14 to 91 mm/h and had not levelled off.
* **Not verified:** convection-permitting models can also overdo peak intensities. Higher peaks are only better if observations confirm them. IMERG (which itself underestimates peaks), CHIRPS and gauges (TAHMO, national networks) are needed.
* **One case, one deterministic forecast, 12 h.**
* **Output frequency differs:** 6 km has 3-hourly output and 4 km hourly. The comparison uses 3 h and 12 h totals for both.
* **Wet-season region:** December's rain belt lies south of the equator, so the Ethiopia and Sudan results here say little.

## 7. Next steps

1. **3-day 4 km run** from the same cycle: about 21 h on this card. It gets past spin-up and is the first fair comparison with 6 km.
2. **Verify both against IMERG** (half-hourly) for 8-11 December:
   * fractions skill score at 20-100 km;
   * frequency bias for 1, 10, 25 and 50 mm/3 h;
   * the diurnal cycle over Lake Victoria and the highlands;
   * the northern Mozambique-Malawi totals.
3. **6 km with Grell-Freitas, and 6 km with no cumulus**, to separate the effect of resolution from the effect of the scheme.
4. **Decide the resolution of the training target** for the MAM downscaler. Then run the MAM 2024 pilot at 4 km on rented 80-96 GB cards, or streamed here.

## Files

| File | What |
|---|---|
| `ea12-4_12h.toml`, `ea12-4_12h.namelist.wps` | the 4 km configuration (streamed tiles) |
| `../tools/check_wrf_io.py` | output check (gaps, variables, NaN, ranges, rain accumulation) |
| `../tools/rain_summary.py` | regional rain summary |
| `../WRF-GPU-VS-CPU.md`, section 5 | speed, memory and cost against 6 km and CPU |
| Run directory (not in git) | `/var/tmp/ea12-6/run-4km-12h/` (60 GiB) |
