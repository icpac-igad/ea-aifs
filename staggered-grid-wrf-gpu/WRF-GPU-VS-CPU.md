# WRF on one GPU vs a CPU cluster (AWS): cores, memory, cost, and the 4 km streamed speed

Reference case: the 10-day 12 km + 6 km East Africa run (IFS 2026-12-08 00Z; `test-12km-6km/RESULTS-10DAY.md`).
* The GPU figures were measured on this machine (RTX 5000 Ada, 32 GB, gpuwm 3.0.5).
* The CPU figures are **estimates** scaled from typical Fortran WRF speeds; nothing was run on a CPU cluster. Treat them as +/- 50 %.
* Prices are approximate public on-demand rates in late 2026; check them before buying.

## 1. The workload

| Grid | Cells | Time step | Steps in 10 days | Cell-steps |
|---|---|---|---|---|
| 12 km, 402 x 482 x 49 | 9.5 M | 30 s | 28,800 | 2.7e11 |
| 6 km, 612 x 772 x 49 | 23.2 M | 15 s | 57,600 | 1.3e12 |
| **Total** | 32.7 M | | | **about 1.6e12** |

Physics: Morrison microphysics, Kain-Fritsch on both grids, YSU, Noah, and RTE+RRTMGP radiation every 12 min.
**Measured on the GPU: 15.3 h for 10 days (1.53 GPU-h per simulated day), 25 GiB of GPU memory, about 195 W.**

## 2. CPU cluster needed to match 15.3 h

Fortran WRF with this physics takes roughly **3-5.5 microseconds per cell-step per core** on current EPYC or Xeon chips.
That makes **about 2,000 core-hours (1,350-2,450)** for the 10-day run.

| Cores | Nodes (128 cores) | Wall time for 10 days |
|---|---|---|
| 128 | 1 | about 16-19 h |
| **about 160** | **1-2** | **about 15 h: the same as the one GPU** |
| 256 | 2 | about 9 h |
| 512 | 4 | about 5 h |
| 1,024 | 8 | about 3 h (halo communication starts to dominate) |

These times assume about 85 % parallel efficiency. Past about 1,000 cores, each core's patch of the 6 km grid shrinks to about 15 x 20 points and scaling falls off.

**Memory (CPU):**
* the model needs about 40-50 GB: 1.5-2x the GPU's 25 GiB, because of halo copies and I/O buffers;
* each MPI process adds about 0.3-0.5 GB;
* the I/O rank gathers whole fields.

That makes **about 100-150 GB per job (0.5-1 GB per core)**. Any standard node with 2-4 GB per core is enough. WPS and `real.exe` need 16-32 GB on one node.

**Disk:** about 65 GiB of 3-hourly output, the same as the GPU run.

**Equivalence:** one RTX 5000 Ada did this run as fast as **about 130 CPU cores (90-190)**.
* That replaces the pre-measurement guess of about 50 in `PLAN.md`; the measured GPU speed was 3.4x better than assumed.
* An L40S, RTX PRO 6000 or H100 is roughly 1.5-3.5x faster still: about 200-450 cores (scaled by memory bandwidth, not measured).

## 3. Cost of one 10-day 12 km + 6 km run

| Route | Rate | 10-day run | vs AWS CPU |
|---|---|---|---|
| AWS CPU, hpc7a on demand (192 cores, about $7.20/h = $0.0375 per core-h) | 2,000 core-h | **about $75 ($50-90)** | 1 |
| AWS CPU, hpc7a with a 1-year reservation (about $0.026 per core-h) | 2,000 core-h | about $52 | 0.7 |
| AWS GPU, g6e.xlarge (1 x L40S 48 GB, about $1.86/h) | about 10-15 h | **about $20-28** | **about 1/3** |
| Rented GPU marketplace, RTX 5000 Ada / L40S class (about $0.5-1/h) | about 10-15 h | about $8-15 | about 1/5 to 1/9 |
| Owned card (this machine) | 15.3 h at 195 W = 3 kWh | under $1 of power (plus about $4-5k to buy the card) | negligible per run |

So the GPU route costs about **one quarter** of AWS CPU: roughly 1/3 if both are bought on AWS, and 1/5 or less on GPU marketplaces.

For the 418 weekly segments of the 2019-2026 plan, the cost scales linearly:

| Route | 2019-2026 weekly plan |
|---|---|
| AWS CPU | about $30k |
| AWS GPU | about $8-12k |
| Marketplace GPU | about $3-6k |

## 4. Why the GPU is cheaper

1. **WRF is limited by memory bandwidth, not arithmetic.**
   * Each step streams every 3-D field through memory and does only a few operations per byte.
   * One RTX 5000 Ada moves 576 GB/s; an L40S 864 GB/s; an H100 about 3,000 GB/s.
   * A whole 192-core hpc7a node moves about 900 GB/s, and costs about 4x the hourly price of an L40S.
   * Per dollar of rental, a GPU buys more memory bandwidth.
2. **No network halo exchange.**
   * On a cluster, every core trades its patch edges with its neighbours every step, and across nodes that goes over the interconnect.
   * On one GPU the whole grid sits in one memory: neighbours are read directly, with no messages and no waiting.
3. **Fewer machines to pay for.**
   * One GPU replaces 1-2 full nodes, with their memory, interconnect and power.
   * For the owned card, the running cost is about 3 kWh per 10-day run.
4. **Rental market structure.**
   * HPC-grade CPU instances carry a premium for the low-latency fabric (EFA) that WRF needs across nodes.
   * A single-GPU run needs no fabric, so it can use cheap single-GPU instances or marketplaces.

**Where the CPU cluster still wins:**
* **Grid size is not capped by one card's memory.** A cluster adds nodes. The GPU must stream through host RAM (section 5, about 5x slower), or use an 80-96 GB card, or several GPUs in one machine.
* **Wall time:** with 500-1,000 cores, a cluster finishes one forecast in 3-5 h. One GPU cannot go faster than one GPU.
* **Maturity:** stock WRF has every physics option and a decades-long validation record. gpuwm/ArWen ports a subset, and some schemes are marked "implemented-unverified".

## 5. 4 km nest, same extent, streamed through host memory on this card (measured)

Setup:
* d01 is unchanged: 12 km, 402 x 482.
* d02 is 4 km, 918 x 1,158 x 49 = 52 M cells, at ratio 3 from the same i/j 49.
* The 4 km grid uses a 10 s step and no cumulus.
* Config: `test-12km-4km/ea12-4_12h.toml`, with `[tiles] mode = "on"` and `tile_nx = 306`, `tile_ny = 386`. That gives 3 x 3 tiles on d02 and lowers the estimated GPU peak from 28.2 to 22.1 GiB.

On the run:
* **`gpuwm check --alloc` fails anyway.** Its allocation probe aborts at the same "29.20 GiB needed" step whatever the tile size. It appears not to account for streaming, and the run itself allocates and integrates fine.
* **Measured resources:** 29.5 GiB of GPU memory in use, 100 % utilisation, 195 W; about 17 GiB of pinned host RAM for the streamed tiles.

**Measured speed** (complete 12 h test, 2026-12-11, IFS 2026-12-08 00Z, hourly history; exit 0):

| | 6 km (measured) | 4 km streamed (measured) |
|---|---|---|
| Forecast phase, 12 h | about 46 min | **4 h 12 min** (fetch 19 s, prepare 1 min 30 s) |
| Wall time per simulated hour | 3.8 min | **21.0 min** (2.9x faster than real time; steady at 18-21 min throughout) |
| 10 days (projected) | 15.3 h | **about 80-84 h (3.4-3.5 days)**; the lower figure with 3-hourly history |
| Times slower than 6 km | 1 | **about 5.5** |
| Host memory (peak resident) | – | 37 GiB |
| Disk, 12 h with hourly history | – | 60 GiB including prepared inputs and checkpoint |

This is about 3x the arithmetic of the 6 km run, plus about 1.8x for the PCIe copies of streaming.

**Output check** (`tools/check_wrf_io.py outputs`): PASS on both grids. 13 hourly files each, all 43 history variables, no NaN or Inf, values in range, rain accumulating.

**First 12 h, 4 km vs 6 km, same cycle.** These figures include spin-up: resolved convection takes several hours to develop, so they are not yet a fair rain comparison.

| | Land-mean rain | Max | Land area > 1 mm | Cumulus share | N Mozambique-Malawi mean / max | Land T2 at 12 UTC |
|---|---|---|---|---|---|---|
| 6 km (Kain-Fritsch) | 0.62 mm | 158 mm | 10 % | 85 % | 1.9 / 43 mm | 28.8 C |
| 4 km (no cumulus) | 0.32 mm | 201 mm | 4 % | 0 % | 0.9 / 61 mm | 28.6 C |

The 4 km grid rains on a smaller area, with stronger peaks, as expected for resolved convection. A 3-10 day 4 km run is needed to judge the northern Mozambique-Malawi excess.

Options for the same 4 km run:

| Card and mode | 10-day time | Cost of one 10-day run |
|---|---|---|
| 80-96 GB card, fully resident | about 18-46 h (estimated) | about $20-50 on GPU marketplaces |
| This card, streamed | about 80-84 h (measured rate) | about 16 kWh of power |
| AWS CPU (about 3x the 6 km core-hours, about 6,000 core-h) | about 20 h on about 350 cores | about $225 on demand |
