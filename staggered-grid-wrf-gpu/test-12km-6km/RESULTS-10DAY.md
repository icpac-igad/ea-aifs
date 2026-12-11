# 10-day WRF (ArWen) run, 12 km + 6 km East Africa, IFS 2026-12-08 00Z: results, and the 4 km plan

Run 2026-12-10 on the RTX 5000 Ada (gpuwm 3.0.5). **Deterministic**: driven by the single IFS HRES forecast (`oper` stream, 0.25 deg), not an ensemble member.
Figures from `tools/check_wrf_io.py` (PASS) and `tools/rain_summary.py` (land points only; regions are rough lat/lon boxes, not borders).
**Not yet compared with observations** (IMERG, CHIRPS, stations): read the numbers as the model's forecast, not as truth.

## 1. Run facts
* 240 h forecast in 15.3 h: **1.53 GPU-h per simulated day**. 81 three-hourly files per grid, no gaps, no NaN/Inf, all values in range.
* Output: 55 variables per file (see `../INPUT-OUTPUT-VARIABLES.md`); 104 GiB in total, including prepared inputs.

## 2. Rainfall (10-day totals, 6 km grid; 12 km in brackets)

Daily land-mean rain rises through the run: 1.6, 1.8, 2.4, 3.6, 4.3, 3.6, 4.8, 6.0, 5.8, 4.9 mm/day (12 km: 2.2 to 5.7).
Land mean 38.7 mm (41.9), maximum 1,099 mm (1,191). Kain-Fritsch cumulus produced 75 % of the 6 km rain (85 % on 12 km).

| Region (land) | Mean mm | 95th pct mm | Max mm (at) | Area > 1 mm | Cumulus share |
|---|---|---|---|---|---|
| Kenya | 15.8 (19.1) | 73 | 244 (2.6S 34.6E, near Lake Victoria) | 69 % | 82 % |
| Uganda | 7.4 (8.9) | 39 | 185 | 41 % | 90 % |
| Rwanda-Burundi | 84.0 (91.0) | 225 | 454 | 100 % | 86 % |
| Tanzania | 93.5 (94.8) | 233 | 582 (11.5S 35.0E, south) | 99 % | 73 % |
| Lake Victoria basin | 30.7 (41.8) | 97 | 259 | 93 % | 81 % |
| Eastern DRC | 77.7 (94.5) | 238 | 809 | 83 % | 76 % |
| **N Mozambique-Malawi** | **246.7** (265.1) | **623** | **1,099 (15.0S 37.0E)** | 100 % | 62 % |
| Ethiopia | 0.9 (1.0) | 5 | 80 | 18 % | 60 % |
| Somalia | 1.9 (2.8) | 11 | 53 | 27 % | 76 % |
| South Sudan | 0.3 (0.4) | 1 | 80 | 5 % | 92 % |
| Sudan | 0.2 (0.1) | 0 | 51 | 2 % | 6 % |

Points (10-day total, 6 km): Nairobi 52 mm, Kigali 46, Kampala 15, Kisumu 2, Dar es Salaam 230, Mogadishu 42, Addis Ababa 0, Khartoum 0.

What it shows:
* **The seasonal pattern is right:**
  * In December the rain belt lies south of the equator: Tanzania, Rwanda-Burundi, eastern DRC and northern Mozambique are wet.
  * Ethiopia, Sudan and South Sudan are dry.
  * Kenya is at the tail of the short rains (16 mm on average).
* **The 6 km grid is drier than the 12 km grid almost everywhere (by 5-25 %), and less of its rain comes from cumulus.**
  * The nest resolves part of the convection itself.
  * Its largest totals still come from KF.
* **Northern Mozambique and Malawi look too wet.**
  * 247 mm on average, 623 mm at the 95th percentile, and 1,099 mm at the peak in 10 days.
  * Even for the wet season, this is likely over-production by KF in the 4-10 km convective grey zone.
  * It is the first thing to verify against IMERG.
* **Lake Victoria** has 31 mm on average but only 2 mm at Kisumu. The nocturnal lake storms that usually dominate the basin's rain are weak in this run.
* **2 m temperature** averages 22.8 C over land (6 km) and 21.6 C (12 km); **10 m wind** averages 4.0 m/s on both grids.

Next checks:
1. IMERG Early/Late for 8-18 Dec 2026, regridded to both grids.
2. The same run with Grell-Freitas, or with no cumulus on the 6 km grid.
3. The 4 km run below, which has no cumulus at all.

## 3. Plan: 12 km all Africa with a 4 km East Africa nest (same IFS cycle, same method)

| | 6 km run (done) | 4 km plan |
|---|---|---|
| d01 (12 km) | East Africa + 500 km, 402 x 482 | **all Africa** (35S-38N, 18W-52E), 652 x 738 |
| Nest | 6 km, 612 x 772, 15.7S-25.1N, 19.9-53.1E | **4 km, 810 x 1,473, 26S-25.2N, 22-51E** (adds Zambia, Malawi, Mozambique and Madagascar) |
| Nest cells / time step | 23.2 M / 15 s | 58.5 M / 10 s, convection-permitting (no cumulus) |
| Work per simulated day | 1.6e11 cell-steps | 5.7e11 cell-steps (3.6x) |
| GPU memory, kept on the card | 25 GiB | **59.6 GiB**: an 80 GB card (A100 80 GB, H100) or a 96 GB RTX PRO 6000 |
| On this 30 GB card | resident | tile streaming only: 27.1 GiB estimated, but `gpuwm check --alloc` **fails by about 1.3 GiB** on the real card |
| 10-day time | 15.3 h measured | **about 55 h** on a big card at this card's speed (about 22 h on an RTX PRO 6000, est.); streamed on this card gpuwm estimates **77-288 h** |
| History (3-hourly) | 65 GiB | about 155 GiB, plus about 60 GiB of preparation and checkpoint |

Config: `../test-africa12-ea4km/africa12_ea4_10d.toml` (tiles on). To run it on this card the grid must shrink by about 5 %. Options:
* move the nest's north edge to about 20N (drops northern Sudan and the Red Sea coast);
* use 45 levels instead of 49;
* or run it on an 80-96 GB card (rented or Colab G4 / A100 80 GB), where it runs resident and is fastest.

## 4. Nest ratio (2 vs 3) and the convective grey zone: is 6 km scientifically valid?

The extents of this 10-day run were **not** all Africa:

| Grid | Points | Extent |
|---|---|---|
| d01, 12 km | 402 x 482 | 20.6S-29.6N, 14.8-58.2E |
| d02, 6 km | 612 x 772 | 15.7S-25.1N, 19.9-53.1E |

The same run with a 4 km nest (ratio 3, both extents unchanged):
* the nest grows to 918 x 1,158 points, with a 10 s time step and no cumulus scheme;
* it needs 49.6 GiB if kept on the card, so an 80 GB card; tile streaming on this card is estimated at 28.2 GiB, which is unlikely to pass `--alloc`;
* a 10-day run takes about 46 h at this card's speed, or about 18-20 h on an RTX PRO 6000 or A100 80 GB (estimate).

**The ratio of 2 is valid here.**
* WRF accepts any whole-number parent-to-nest ratio.
* The advice to use odd ratios (3 or 5) applies to **two-way** nesting, where the nest's solution is averaged back onto the parent. With an odd ratio, the centre nest cell sits on a parent grid point, so that averaging is clean; with an even ratio it does not.
* This run is **one-way** (`feedback = 0`). The 6 km grid only takes boundaries from the 12 km grid and returns nothing, so the odd-ratio advice does not apply. One-way nests at ratio 2 are common practice.

**The real scientific issue with 6 km is the convective grey zone (about 4-10 km).**
* At these spacings, convection is neither resolved nor small enough for a cumulus scheme's assumptions to hold.
* The run shows the symptoms:
  * Kain-Fritsch made 75 % of the 6 km rain;
  * northern Mozambique and Malawi reached a 1,099 mm peak in 10 days, likely over-production;
  * the nocturnal Lake Victoria storms were weak.
* 4 km is usually run **convection-permitting**, with no cumulus scheme; 3 km is the more common choice. This is a real gain for rainfall, the hardest field for the downscaler.
* Ratio 3 (12 -> 4 km) also leaves two-way feedback open as an option.

**Recommendation: target 4 km, with 6 km as the fallback that fits this card.**
* Compare against IMERG for this same cycle:
  * (a) 4 km, on a rented or Colab 80 GB card;
  * (b) 6 km on this card with Grell-Freitas;
  * (c) 6 km on this card with no cumulus.
* If 4 km clearly fixes the Mozambique excess and the Lake Victoria storms, budget the training set at 4 km. That is about 3x the 6 km compute: about 40k GPU-h at this card's speed for the 8-year weekly plan, or about $5-15k on rented 80 GB cards (estimate).
* If 6 km with a better or no cumulus scheme comes close, 6 km stays a defensible, cheaper choice.

**4 km measured (2026-12-11):** the same-extent 4 km nest ran streamed on this card at 21.0 min per simulated hour over a complete 12 h test (about 80-84 h for 10 days, about 5.5x the 6 km run; output check PASS). Details and the CPU/AWS comparison are in `../WRF-GPU-VS-CPU.md` section 5.
