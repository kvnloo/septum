# SEPTUM

**SEPTUM** is a zero-tuning-knob spatial transcript-to-cell segmentation engine for 2D and 3D subcellular spatial transcriptomics (Xenium, CosMx SMI, MERFISH, and sparse 2 µm binned Visium HD).

On an independent five-tissue sealed evaluation with nuclear priors (two tissues are sections of one study), version 0.3.0 raises strict 1:1 cytoplasm F1 from 0.520 to 0.564 median (5 wins, 0 losses vs. 0.2.0; 4 wins, 1 tie vs. ProSeg; 5 wins, 0 losses vs. Baysor), while trading purity for assignment accuracy.

Marker co-expression and hybrid-cell share are worse on 4 of 5 tissues vs. 0.2.0, with 1 tie; matching cells 1:1 to shared nuclei and equalizing transcript depth shows most of the rise (~82% of the raw sealed gap) reflects 0.2.0's smaller, more numerous cells, while a small real loss remains. It also cuts stain-free duplicate-detection false cells at 400,000 transcripts to zero.

On the four-tissue seen-once holdout below, cytoplasm F1 ties or trails a plain 5 µm nuclear expansion by 0.1 to 5.5 points, while leading on membrane-only boundary F1 (3 of 3), cell IoU (3 of 4), and marker co-expression (4 of 4).

Beating a plain 5 µm expansion on all-cell cytoplasm F1 remains our open target, alongside closing the marker-co-expression gap against ProSeg. We are targeting both by deriving the cytoplasmic shell offset directly from the normalized shell density (removing the remaining additive surface offset) and refining boundary assignment on dense, mixed-lineage tissues.

Version 0.3.0 runs a deterministic C++20/OpenMP solver with optional nuclear priors and an optional FP64 CUDA backend, with zero user-facing tuning knobs. Every internal constant is audited in [METHOD.md](METHOD.md) and [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md) under a uniform 0.02 perturbation threshold (18 open cliff constants remain, none closed as kept; up from 17 in 0.3.0 after tracking the 64-nucleus prior DM neighbor count separately).


## Known issues (0.3.1)

- **Lower transcript assignment on tissue with large polarized cells (regression vs. 0.2.0):** On public 10x Xenium human kidney 500 µm ROIs (prior-assisted, vendor reference is a 15 µm nuclear expansion), versions 0.3.0 and 0.3.1 assign fewer transcripts than 0.2.0. On healthy kidney (86,340 transcripts), unassigned transcripts rise from **20.5%** (0.2.0) to **37.8%** (0.3.0/0.3.1), strict 1:1 cytoplasm F1 drops from **0.5875** to **0.5591** (−0.0284), and apical proximal-tubule markers are mostly dropped (73.8%–85.5% unassigned vs. 33.5%–43.9% in 0.2.0: GATM 81.3%, RIDA 85.5%, GLYATL1 76.8%, BBOX1 82.5%, RBP5 73.8%, S100A1 82.6%).
- **Second section (kidney cancer):** On kidney cancer (54,806 transcripts), unassigned transcripts rise from **9.5%** to **15.2%** and strict 1:1 cytoplasm F1 drops from **0.7673** to **0.7446** (−0.0227). The converged extent scale drops from 2.96 µm in 0.2.0 to 1.88 µm in 0.3.0/0.3.1 on healthy kidney (2.92 to 1.58 µm on kidney cancer).
- **Cause (0.3.0):** Controlled reverts trace this drop to two 0.3.0 changes: a one-sided local spatial smoothing term that penalized peripheral cytoplasm surrounded by unassigned transcripts, and tighter seeding of unanchored cells (not the background gene profile or exponential decay).
- **Status (fix moved to 0.4.0):** A standalone 0.3.2 patch is held because removing that penalty alone lowers F1 by 0.012 to 0.014 on stain-referenced CosMx lung sections (0.6554 to 0.6430, 0.6107 to 0.5965, and 0.6437 to 0.6303). The fix ships in 0.4.0's extent-model redesign.

## Fixed in 0.3.1

- **Local 64-nucleus prior-mode null calibration:** Replaced the dataset-pooled paired-annulus test (whose negative bias was squared two-sided and triggered on 200,000+ fake-prior runs) with local 64-nucleus neighborhood concordance combining the local signal field with conservative Kish-weighted Dirichlet-Multinomial overdispersion, and fixed weighted-row expectation (2,000 to 0 false cells on 400k weighted noise).
- **Verified on i.i.d.-gene structureless fields (40k to 3.2M, tiled and untiled):** On constant-density uniform 2D transcripts with random 4 µm fake nuclei (5 seeds each at 40k–800k, 2 seeds at 1.6M), version 0.3.1 returns 0 false cells in 27 of 27 prior-mode runs and 27 of 27 stain-free runs (vs. 14 of 27 failing in 0.3.0), and 0 on the 800k open evaluation guard (vs. 1,995 in 0.3.0).
- **Residual limits with fake nuclei:** Fake nuclei can still be kept when abutting real tissue within about 80 units (66/240 to 64/3,840 vs. all kept in 0.3.0), in cell-free fields with 5% or more same-gene optical duplicates (0 at 2%; 81/210 to 260/2,098 at 5%), on flat expression zones or checkerboards (0–22/999 at radius 4; 139–1,000/1,000 at radius 8), or on very small panels at 400k (10–64 cells at 2–20 genes), or rarely on a heavy-tailed 400k cloud with transcript-centered nuclei (2 false cells vs. 0 in 0.3.0).
- **Shared prior-trust scalar:** `kappa_prior` remains dataset-wide, so distant rejected fake nuclei still shift tissue F1 (0.975 to 0.942 at 3,840 fake nuclei, vs. 0.892 in 0.3.0). Across 12 abutting and separated fake-nucleus tissue cases, tissue F1 is higher than 0.3.0 in 9, equal in 1, and lower in 2 (0.804 vs. 0.864 on 16× abutting; 0.953 vs. 0.964 on 16× separated with 960 fake nuclei).
- **Unchanged on real tissues:** Identical cell labels to 0.3.0 across all 13 tested real datasets (0 differing transcripts; posteriors differ by up to 1.9e-7) and identical open evaluation metrics to 4 decimals (0.6431 prior 1:1 cytoplasm F1). Noise-beside-tissue regressions from 0.3.0 do not share this root cause and remain targeted for 0.4.0.

| 0.3.1 verification check | v0.3.0 | v0.3.1 |
|---|---:|---:|
| Fake-prior 40k max cells (5 seeds) | 0 | 0 |
| Fake-prior 100k max cells (5 seeds) | 0 | 0 |
| Fake-prior 200k max cells (5 seeds) | 1,000 | 0 |
| Fake-prior 400k max cells (5 seeds) | 1,998 | 0 |
| Fake-prior 800k max cells (5 seeds) | 4,000 | 0 |
| Fake-prior 1.6M max cells (2 seeds, tiled) | 7,998 | 0 |
| Fake-prior 400k forced tiled (4 tiles) | 995 | 0 |
| Fake-prior 1.6M forced untiled | 7,990 | 0 |
| Fake-prior 400k weighted | 2,000 | 0 |
| Fake-prior 400k ramp 1×–6× | 1,956 | 0 |
| Fake-prior 400k step 1×–4× | 1,947 | 0 |
| Separated tissue + 2,000 fake nuclei (340-unit gap) | 1,264 | 0 |
| Abutting noise 4× area (fake nuclei kept, of 960) | 960 | 63 |
| Open evaluation prior fake-nuclei 800k | 1,995 | 0 |
| Open evaluation median cyto F1 1:1 (prior, 6 ROIs) | 0.6431 | 0.6431 |
| Breast 1.04M isolated wall time (3 repeats, 16t) | 9.12 s | 9.08 s |
| Breast 1.04M isolated peak RSS (3 repeats, 16t) | 5,115 MB | 5,099 MB |

## Highlights

- **Independent sealed evaluation (5 unseen tissues, 2 sections of one study):** Against 0.2.0, version 0.3.0 improves prior-assisted 1:1 cytoplasm F1 on 5 of 5 (median 0.5202 to 0.5637, mean 0.4769 to 0.5291; +0.0436 paired median) and cuts median cell-to-nucleus ratio from 1.9 to 1.2, but **trades purity for assignment accuracy**: marker co-expression (`MECR_both_present`) is worse on 4 of 5 with 1 tie (mean 0.0603 to 0.0977, median 0.0652 to 0.0676), and hybrid-cell share is worse on 4 of 5 with 1 tie (mean 0.1743 to 0.2818, median 0.1532 to 0.1690). Stain-free 1:1 F1 improves on 3 of 5 (median 0.0877 to 0.1892), while stain-free MECR is worse on 5 of 5 (mean 0.0201 to 0.0427, median 0.0228 to 0.0453). With cells matched 1:1 to shared nuclei and transcript depth equalized across 5 seeds, roughly 82% of the raw sealed MECR gap (~72% of the 1:1 gap) comes from 0.2.0's smaller, more numerous cells (sealed cells/nucleus 1.854 → 1.189 median, 2.323 → 1.448 mean; raw median tx/cell 176 → 251, mean of medians 154.0 → 303.4; 1:1 matched mean of medians 311.7 → 403.9), leaving a small real loss: depth-matched 1:1 mean MECR 0.0823 → 0.0890 sealed (1W/1T/3L, −0.0067; raw 1:1 0.0828 → 0.1065, 1W/1T/3L) and 0.0721 → 0.0738 open across 6 datasets (1W/1T/4L, −0.0017; raw 1:1 0.0737 → 0.0755, 1W/2T/3L).
- **Zero false cells across 150 tested noise-only inputs (147 stain-free plus 3 small-N fake-prior inputs; plus 0 of 27 prior-mode fake-prior runs at 40k–1.6M in 0.3.1, see Fixed in 0.3.1):** Plate 1 shows 148 of 148 (20 standard/extended, 14 duplicate/re-detection up to 400k transcripts and 10% triplets, 23 depth and square-lattice, 1 wide 20,000-gene panel, and 90 small-N runs), plus 2 tiled 1M-transcript Gaussian and disc nulls (150 total).
- **Stronger control-probe rejection:** Negative-control probes on the 283k breast region are left unassigned 8.87× more often than gene probes (31 of 162 probes, 19.1% vs 2.2%, up from 4.05× and 13 of 162 in 0.2.0).
- **Fast, deterministic, and megascale-ready:** Segments 1.04M breast transcripts in 8.9 s on 16 CPU threads (4.2× faster than Baysor 0.9.0, 11.3× faster than ProSeg 3.2.0), scales up to 63.1M transcripts in 12.6 min, and converges on 457 of 457 tiled runs with 0 NaNs.
- **Exact symmetries and explicit packaging:** Bit-identical across thread counts (1t vs 16t), 37° rotation ARI 1.00000 on 283k breast transcripts, and 0 RNG calls. Defines the `polygons` extra and fails loudly at build time if no C++20 compiler is available unless `SEPTUM_ALLOW_PURE_PYTHON=1` is set.

![SEPTUM benchmark overview](figures/plate1_benchmark_overview.png)

## Installation

SEPTUM requires a C++20 compiler to build its extension from source (OpenMP is detected automatically and disabled cleanly on toolchains without `libomp`). Set `SEPTUM_ALLOW_PURE_PYTHON=1` only if you want the slow pure-Python/NumPy fallback.

```bash
pip install septum
# Optional: AnnData, Parquet/CSV I/O, and GeoJSON concave-hull polygons
pip install "septum[io,polygons]"
```

## Quick start

### Python API

```python
import septum

res = septum.segment(
    x=x,
    y=y,
    z=z,                              # optional 3D coordinate
    gene_id=gene_id,                  # non-negative integer gene indices
    prior_cell_id=nuclear_cell_id,    # optional; 0 = unassigned, >0 = nucleus ID
    weights=umi_counts,               # optional; for sparse binned assays
    n_threads=16,
    compute_polygons=False,
)

# 0 = extracellular background; 1..C = segmented cells
cell_ids = res.cell_id
posteriors = res.posterior
adata = res.to_anndata(gene_id, x, y, z=z, gene_names=gene_names)
```

### Command line

```bash
septum transcripts.parquet -o out_dir --threads 16 --anndata --polygons
```

## Benchmarks

All CPU runs use 16 threads unless noted. Cytoplasm F1 and IoU are measured strictly on cytoplasmic transcripts outside input nuclei against each dataset's held-out stain segmentation.

### Independent sealed evaluation (5 unseen tissues)

Aggregate-only results from the independent sealed evaluation suite on CPU across all 5 full-scale tissues (note: 2 of the 5 tissues are independent sections of one study; a 6th tiny vendor fixture is excluded from real-tissue aggregates). Earlier 0.3.0 notes quoted marker co-expression on only 3 panels due to a case-sensitive gene-matching bug in the scorer; the full 5-tissue results below supersede them.

Version 0.3.0 **trades purity for assignment accuracy on unseen tissue**: against 0.2.0 with priors, strict 1:1 cytoplasm F1 is better on 5 of 5 (+0.0436 paired median), while marker co-expression (`MECR_both_present`) is worse on 4 of 5 with 1 tie (mean 0.0603 to 0.0977; median 0.0652 to 0.0676) and hybrid-cell share is worse on 4 of 5 with 1 tie (mean 0.1743 to 0.2818; median 0.1532 to 0.1690). 

Stain-free marker co-expression is worse on 5 of 5 (mean 0.0201 to 0.0427; median 0.0228 to 0.0453). 

Against incumbents on prior-mode co-expression, 0.3.0 is **1 win, 0 ties, 4 losses** vs. ProSeg 3.2.0, **1 win, 0 ties, 4 losses** vs. Baysor 0.9.0, and **3 wins, 1 tie, 1 loss** vs. plain 5 µm Voronoi expansion (where 0.2.0 had 5 of 5). Paired prior IoU is 2 wins, 1 tie, 2 losses (−0.0022 paired median; group medians 0.6597 to 0.5926). 

With cells matched 1:1 to shared nuclei and transcript depth equalized across 5 seeds, roughly 82% of the raw sealed MECR gap (~72% of the 1:1 gap) comes from 0.2.0's smaller, more numerous cells (sealed cells/nucleus 1.854 → 1.189 median, 2.323 → 1.448 mean; raw median tx/cell 176 → 251, mean of medians 154.0 → 303.4; 1:1 matched mean of medians 311.7 → 403.9), leaving a small real loss: depth-matched 1:1 mean MECR 0.0823 → 0.0890 sealed (1W/1T/3L, −0.0067; raw 1:1 0.0828 → 0.1065, 1W/1T/3L) and 0.0721 → 0.0738 open across 6 datasets (1W/1T/4L, −0.0017; raw 1:1 0.0737 → 0.0755, 1W/2T/3L).

| Method | Cyto F1 1:1 (med / mean) | Median IoU (med / mean) | MECR (med / mean) | Hybrid (med / mean) | Median time | Cells / nuclei |
|---|---:|---:|---:|---:|---:|---:|
| SEPTUM 0.3.0 (prior) | 0.5637 / 0.5291 | 0.5926 / 0.6428 | 0.0676 / 0.0977 | 0.1690 / 0.2818 | 9.81 s | 1.2 |
| SEPTUM 0.2.0 (prior) | 0.5202 / 0.4769 | 0.6597 / 0.6863 | 0.0652 / 0.0603 | 0.1532 / 0.1743 | 9.00 s | 1.9 |
| SEPTUM 0.3.0 (no nuclei) | 0.1892 / 0.1765 | 0.3369 / 0.3288 | 0.0453 / 0.0427 | 0.1045 / 0.1116 | 8.88 s | 3.5 |
| SEPTUM 0.2.0 (no nuclei) | 0.0877 / 0.1539 | 0.2353 / 0.2365 | 0.0228 / 0.0201 | 0.0386 / 0.0355 | 11.66 s | 3.6 |
| ProSeg 3.2.0 | 0.3763 / 0.4252 | 0.4512 / 0.4403 | 0.0603 / 0.0863 | 0.1420 / 0.2657 | 27.56 s | 1.0 |
| Baysor 0.9.0 (prior) | 0.2801 / 0.2975 | 0.6433 / 0.6449 | 0.0454 / 0.0528 | 0.0607 / 0.1034 | 25.97 s | 4.0 |
| Voronoi 5 µm | 0.5922 / 0.5895 | 0.6734 / 0.6686 | 0.1422 / 0.1123 | 0.4631 / 0.3624 | 0.23 s | 1.0 |

### Four-tissue holdout (second evaluation)

These four tissues were run on 16 CPU threads and first scored once on an earlier unreleased 0.3.0 draft (never read during design of this release, so reported as a second evaluation rather than an untouched blind set). Version 0.3.0 improves cytoplasm F1 over 0.2.0 on 4 of 4 tissues (+1.3 to +6.8 pp) and beats Voronoi 5 µm on membrane-only F1 (3 of 3), IoU (3 of 4), and MECR (4 of 4).

| Tissue | Tx | SEPTUM F1 | SEPTUM Mem | SEPTUM IoU | SEPTUM MECR | Holdout time | v0.2 F1 | Voronoi F1 (Mem) | ProSeg F1 | Baysor F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CosMx lung FOV 20–22 | 2.8M | 0.559 | — | 0.747 | 0.0811 | 33.2 s | 0.491 | 0.614 (—) | 0.418 | — |
| Prime lymph node A | 1.45M | 0.701 | 0.643 | 0.772 | 0.0375 | 14.6 s | 0.679 | 0.707 (0.631) | 0.434 | 0.357 |
| Prime lymph node B | 1.77M | 0.697 | 0.657 | 0.775 | 0.0300 | 19.9 s | 0.685 | 0.700 (0.645) | 0.420 | — |
| Prime ovary 5k | 846k | 0.678 | 0.550 | 0.749 | 0.0231 | 7.6 s | 0.654 | 0.679 (0.511) | 0.449 | 0.279 |

### Development, regression, and full-slide benchmarks (15 stained datasets)

Measured on 16 CPU threads; the earlier 0.2.0 holdout tissues (CosMx FOV 15–17, Colon P2, Prime lung, and Prime mouse brain) were reused during 0.3.0 development and are reported here as development/regression results. SEPTUM 0.3.0 improves both cytoplasm F1 and IoU over 0.2.0 on 15 of 15 datasets, while Prime mouse brain omits membrane-only F1 because all methods score below 0.05 on that subset.

| Dataset | Tx | Cyto F1 | Mem F1 | IoU | MECR | Hybrid | Time | v0.2 F1 | Voronoi F1 | ProSeg F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Breast 2-FOV ROI | 283k | 0.684 | — | 0.743 | 0.0269 | 0.223 | 2.5 s | 0.681 | 0.687 | 0.471 |
| Breast 2-FOV full | 1.04M | 0.669 | — | 0.731 | 0.0445 | 0.260 | 8.9 s | 0.665 | 0.675 | 0.498 |
| Ovary ROI | 174k | 0.743 | 0.509 | 0.792 | 0.0771 | 0.645 | 1.7 s | 0.737 | 0.766 | 0.487 |
| Pancreas ROI | 266k | 0.619 | — | 0.655 | 0.0394 | 0.631 | 4.0 s | 0.586 | 0.627 | 0.461 |
| Pancreas full | 7.2M | 0.644 | — | 0.679 | 0.0345 | 0.429 | 94.2 s | 0.610 | 0.647 | — |
| CosMx lung FOV 1–3 | 3.4M | 0.657 | — | 0.807 | 0.0799 | 0.662 | 39.6 s | 0.605 | 0.675 | 0.494 |
| Prime prostate ROI | 373k | 0.632 | 0.548 | 0.716 | 0.0094 | 0.006 | 3.6 s | 0.582 | 0.656 | 0.453 |
| Prime prostate full | 53.3M | 0.644 | 0.519 | 0.744 | 0.0092 | 0.007 | 611.7 s | 0.580 | 0.650 | — |
| Prime skin ROI | 1.74M | 0.728 | 0.513 | 0.728 | 0.0220 | 0.027 | 21.7 s | 0.716 | 0.736 | 0.564 |
| Prime skin full | 63.1M | 0.714 | 0.515 | 0.746 | 0.0229 | 0.091 | 755.1 s | 0.665 | 0.719 | — |
| CosMx lung FOV 15–17 | 3.3M | 0.549 | — | 0.699 | 0.0803 | 0.596 | 41.3 s | 0.448 | 0.622 | 0.388 |
| Colon P2 ROI | 423k | 0.658 | — | 0.726 | 0.0652 | 0.239 | 3.6 s | 0.606 | 0.680 | 0.430 |
| Colon P2 full | 50.6M | 0.670 | — | 0.747 | 0.0621 | 0.143 | 549.7 s | 0.643 | 0.677 | — |
| Prime lung ROI | 321k | 0.713 | 0.457 | 0.783 | 0.0261 | 0.088 | 3.7 s | 0.665 | 0.733 | 0.519 |
| Prime mouse brain ROI | 1.13M | 0.742 | — | 0.820 | 0.0559 | 0.259 | 9.5 s | 0.601 | 0.676 | 0.582 |

In same-session isolated 3-repeat measurements on the 1.04M breast run (16 CPU threads), version 0.3.0 averaged 8.84 s and 5051 MB peak RSS vs 8.61 s and 3987 MB in 0.2.0 (the extra ~1.1 GB holds the 40-neighbor shell-averaged KD-tree). 

Single-run cross-session full-slide timings were 15%–23% lower than published 0.2.0 runs (up to 63.1M Skin in 755.1 s vs 983.0 s; full 23-dataset single-process suite peak RSS was 43,609 MB / 42.6 GiB — no like-for-like 23-dataset 0.2.0 peak RSS was recorded; 0.2.0 logged 29.9 GB on a stopped 149.4M lung run).

### Unstained tissues and version 0.3.0 tradeoffs

Version 0.3.0 replaces 0.2.0's global perinuclear threshold with an expression-gated local-contrast peak gate. That raises sparse out-of-section recovery from 0/20 to 20/20 at 0.35×–0.5× density, but seeds fewer unanchored cells in dense unstained tissue, leaving lower assigned fraction and higher MECR/hybrid rate than 0.2.0 (while still beating Voronoi 5 µm on all four).

| Dataset | Tx | v0.3 Assigned | v0.3 MECR | v0.3 Hybrid | v0.3 Cells | v0.2 Assigned | v0.2 MECR | v0.2 Hybrid | Voronoi Hybrid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Breast Rep1 ROI | 344k | 65.2% | 0.0553 | 0.491 | 1,972 | 71.5% | 0.0517 | 0.427 | 0.698 |
| Mouse brain ROI | 473k | 69.3% | 0.0741 | 0.519 | 2,089 | 74.9% | 0.0697 | 0.469 | 0.706 |
| Breast Rep1 full | 34.5M | 75.6% | 0.0588 | 0.529 | 174,878 | 79.7% | 0.0552 | 0.496 | 0.653 |
| Mouse brain full | 9.4M | 66.5% | 0.0815 | 0.578 | 42,160 | 74.6% | 0.0755 | 0.551 | 0.748 |

On the 34.5M Breast Rep1 slide, Chromium-calibrated MECR O/E is 0.431 (vs 0.432 in 0.2.0, 0.651 for 10x default, and 0.509 for Voronoi 5 µm). On the 344k Breast ROI, downstream MERIDIAN 2D embeddings give hybrid fraction 50.5% and silhouette 0.117 — slightly worse than 0.2.0 (43.9% and 0.130), better than 10x default (79.8% and 0.108), and behind ProSeg 3.2.0 (48.1% and 0.154).

![SEPTUM holdout, megascale, and downstream biology](figures/plate2_scale_blind_and_biology.png)

### Null calibration and stress tests

- **Noise-only fields (150 of 150 = 0 cells — 147 stain-free plus 3 small-N fake-prior inputs at <= 40,000; holds for stain-free mode and the inputs listed, and 0 of 27 prior-mode fake-prior runs across 40k–1.6M in 0.3.1 — see Fixed in 0.3.1):** Plate 1 shows 148 of 148 — 20 standard and extended nulls (2D/3D Poisson, ramps, Gaussian/t₃ clouds, flat zones, checkerboards, 1× to 4× steps, sinusoidal stripes, 1.4M Poisson), 14 duplicate/re-detection nulls (including 10% same-gene duplicates at 400k transcripts across seeds 0, 1, 42: 0 vs 6,700–6,744 false cells in 0.2.0, and 10% random-label triplets: 0 vs 7,098), 23 depth-preserving, rising-depth, and square-lattice nulls, 1 wide 20,000-gene panel null, and 90 small-N runs — plus 2 tiled 1M-transcript Gaussian and disc nulls (150 total).
- **Synthetic accuracy and invariances:** On 60 packed mixed-shape cells, SEPTUM scores macro F1 0.968 prior (background recall 0.780, up from 0.710) and 0.975 stain-free (60/60 exact cells). Corrupted-prior in-cell ARI rises from 0.865 to 0.927, 3D stacked ARI is 0.999, and 4× compartment-shift F1 is 0.961. Forced 2×2 tiling on the 283k breast ROI (26.8 µm halo) agrees with untiled segmentation on 98.6% of transcripts (cytoplasm F1 0.684 vs 0.684).
- **Adjacent noise and enclosed pockets:** Pure noise beside tissue assigns 0.0%–0.3% with nuclei (0–4 false cells vs 0–2 in 0.2.0; tissue ARI 0.92–0.99) and 1.2%–6.5% without nuclei (5–29 false cells vs 4–16 in 0.2.0; tissue ARI 0.65–0.78 vs 0.66–0.98). Enclosed tissue-density noise pockets (radius 30–45) assign 0.7%–1.6% with nuclei (vs 0.9%–2.0% in 0.2.0; 11–13 false cells vs 7–11; tissue ARI 0.91–0.94 vs 0.96–0.97) and 75.6%–78.9% without nuclei (vs 46%–54% in 0.2.0).

## Known limitations

- **Cytoplasm F1, IoU, and MECR vs 5 µm Voronoi:** On all-cell cytoplasm F1, plain 5 µm expansion still ties or leads on most datasets (by 0.1–5.5 pp on the 4-tissue holdout and 2.8 pp median on the 5 sealed datasets). SEPTUM leads on membrane-only F1 on 5 of 6 development/regression and 3 of 3 holdout tissues, on IoU on 10 of 15 development/regression and 3 of 4 holdout tissues (lower on 4 of 15, tied on 1, and lower on sealed median 0.593 vs 0.673), and on hybrid rate on 14 of 15 development/regression and 4 of 4 holdout tissues (MECR is higher than 5 µm expansion on breast full, prostate ROI, and skin ROI).
- **Specificity vs ProSeg and unstained tissues:** On marker co-expression, ProSeg remains lower than SEPTUM on most tissues (at lower cytoplasm F1 and 3.0×–17× slower CPU runtime). On unstained Breast Rep1 and Mouse Brain, version 0.3.0 assigns fewer transcripts and has higher MECR/hybrid rate than 0.2.0 (see table above), and assigned UMI on the tiny 32k-row Visium HD patch drops from 36.0% to 19.8%.
- **Stain-free edge cases:** Supply nuclear priors whenever available. Without nuclei, real stained ROI cytoplasm F1 is 0.37–0.42 (up from 0.06–0.30 in 0.2.0), but adjacent noise beside tissue can over-split the tissue side (93–116 cells for 60 true, ARI 0.65–0.78), coarsely binned 2-unit grids recover 0–3/60 cells (13–34/60 in 0.2.0), sparse/dense CosMx can under-assign or over-split, and very dense synthetic cells (700–1,500 tx/cell) over-split (prior mode is 42–44/40, F1 0.98–0.99).
- **Small gene panels and editable fallback:** Very small panels (G = 5 or 10) trigger roughly 1/20 Poisson null seeds at under 2% assigned. With `SEPTUM_ALLOW_PURE_PYTHON=1` and a missing compiler, wheel builds succeed while editable (`pip install -e`) builds still expect the compiled extension.
- **Open constants:** Seventeen constants are classified as open `CLIFF/HEURISTIC` rows under a uniform 0.02 perturbation threshold (including the additive `surface_offset = 1.0` in the cytoplasmic shell term); see [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md) for the full perturbation sweep.

## Documentation

- [METHOD.md](METHOD.md) — Complete 1-to-1 mathematical specification and surviving-constants table.
- [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md) — Empirical 0.5×/2× constant-cliff perturbation audit.
- [CLAIM.md](CLAIM.md) — Input/output contracts, determinism guarantees, trusted base, and explicit non-claims.
- [CHANGELOG.md](CHANGELOG.md) — Release history.

## License and citation

Licensed under the [Apache-2.0](LICENSE) license. See [CITATION.cff](CITATION.cff) for citation metadata.
