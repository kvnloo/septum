# SEPTUM

**SEPTUM** is a zero-tuning-knob spatial transcript-to-cell segmentation engine for 2D and 3D subcellular spatial transcriptomics (Xenium, CosMx SMI, MERFISH, and sparse 2 µm binned Visium HD).

Version 0.5.0 replaces 0.4.0's fixed ln 2 confinement offset with a median-cell moment-matched truncated 2D Steiner-shell decay (with per-cell normalization), adds local Lepski boundary spacing, and partitions non-nuclear transcripts away from unanchored density peaks. (Version 0.4.0 was held off PyPI after a sealed-tier purity regression, so 0.5.0 ships directly over 0.3.1.)

On the independent five-tissue unseen evaluation, 0.5.0 reaches 0.5462 ± 0.0986 strict 1:1 cytoplasm F1 (+0.0171 ± 0.0079 vs. 0.3.0) and 0.6647 ± 0.0591 median IoU (+0.0219 ± 0.0092 vs. 0.3.0), while reversing held 0.4.0's depth-matched purity drop (+0.0084 ± 0.0038 cleaner than 0.4.0; tied with 0.3.0 at 0.0013 ± 0.0029 higher, under 0.45 SE).

*(On the same five unseen tissues, 0.5.0 also leads 0.2.0 by +0.0692, ProSeg 3.2.0 by +0.1210 ± 0.0317, and Baysor 0.9.0 by +0.2487 in 1:1 cytoplasm F1, while trailing plain 5 µm expansion by 0.0433 at much cleaner depth-matched purity. Mean runtime matches 0.3.0 at 14.12 s vs. 14.22 s with 54.7% lower mean peak RSS: 1742.7 vs. 3844.9 MiB. Positive ordering over both 0.3.0 and held 0.4.0 also holds across the pooled six-dataset sensitivity check.)*

In version 0.3.0's sealed evaluation, marker co-expression and hybrid-cell share were worse on 4 of 5 tissues vs. 0.2.0, with 1 tie; matching cells 1:1 to shared nuclei and equalizing transcript depth shows most of the rise (~82% of the raw sealed gap) reflects 0.2.0's smaller, more numerous cells, while a small real loss remains. Version 0.3.0 also cut stain-free duplicate-detection false cells at 400,000 transcripts to zero.

On the version 0.3.0 four-tissue holdout below, cytoplasm F1 tied or trailed a plain 5 µm nuclear expansion by 0.1 to 5.5 points, while leading on membrane-only boundary F1 (3 of 3), cell IoU (3 of 4), and marker co-expression (4 of 4).

Beating plain 5 µm expansion in raw 1:1 cytoplasm F1 on unseen tissues (0.5462 vs. 0.5895) remains our open target, alongside closing the marker-co-expression gap against ProSeg and canonicalizing the 20 open internal constants.

Version 0.5.0 runs a deterministic C++20/OpenMP solver with optional nuclear priors and an optional FP64 CUDA backend, with zero user-facing tuning knobs. Every internal constant is audited in [METHOD.md](METHOD.md) and [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md) under a uniform 0.02 perturbation threshold (20 open cliff constants remain, none closed as kept; up from 18 in 0.3.1).


## What's new in 0.5.0

- **Truncated Steiner-shell extent & moment-matched normalization:** Computes a fixed per-nucleus disk-annulus reach from local unique-site areas (exact co-located deduplication with site-level area capping) and fits a constrained non-negative decay rate per dataset with exact truncated-shell normalization (deleting 0.4.0's ln 2 offset and restoring the 1.0 baseline contour).
- **Local spacing & missing-nucleus partitioning:** Pools per-nucleus boundary spacing locally through the existing multi-scale Lepski window and excludes non-nuclear transcripts closer to an unanchored density peak than to their owning nuclear centroid, stopping missing-nucleus cells from inflating anchored reach.
- **Clipped 2D nuclear hulls:** Replaces nearest-anchor distance with exact 2D convex-hull distance (combining centroid z offset in 3D), falling back to discrete anchors whenever a foreign nucleus falls inside a hull (validated via a symmetric `2 * r_i` query in O(C) memory for isolated slide-spanning outliers; still O(C^2) if many or all nucleus IDs span the slide, such as un-offset per-FOV IDs), and refreshing whenever candidate sets change.
- **Overlap-weighted axial scaling & weighted `f_cov`:** Weights between-nucleus z variance by Gaussian XY-footprint overlap so tilted monolayers stay 2D while stacked 3D nuclei retain calibrated axial scaling, and weights candidate maxima by `s_loc,m` inside `f_cov` so distant noise maxima do not dilute tissue coverage.
- **Contraharmonic-depletion gene weights:** Replaces plug-in gene reliability with a Dirichlet-Multinomial spike-and-slab posterior weighted by the contraharmonic mean of per-type depletion.

### Open-tier paired evaluation (0.3.1 vs. 0.5.0, development tier)

Measured from isolated prebuilt wheels on 16 CPU threads (development tier; independent five-tissue unseen results are summarized in the table below). Against 5 µm nuclear expansion, 0.5.0 leads on all four stain-referenced sections (+0.45 to +5.14 pp), while trailing 3 µm expansion by 0.0092 mean F1 at cleaner depth-matched purity on all six open sections.

| Dataset (reference type) | v0.3.1 F1 | v0.5.0 F1 | v0.5.0 AF | 2 µm | 3 µm | 5 µm | 10 µm | dMECR vs 0.3.1 | dMECR vs 5 µm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Xenium lung cancer (stain) | 0.6420 | 0.6424 | 0.8907 | 0.5878 | 0.6382 | 0.6379 | 0.6228 | -0.00351 | -0.00580 |
| CosMx lung 6 (stain) | 0.6554 | 0.7131 | 0.8380 | 0.7246 | 0.7279 | 0.6617 | 0.6137 | +0.00230 | -0.00409 |
| CosMx lung 9 (stain) | 0.6107 | 0.6409 | 0.7662 | 0.5982 | 0.6555 | 0.6204 | 0.5692 | -0.00117 | -0.00473 |
| CosMx lung 12 (stain) | 0.6437 | 0.6534 | 0.7591 | 0.6077 | 0.6648 | 0.6481 | 0.5850 | +0.00040 | -0.00354 |
| Xenium healthy kidney (exp) | 0.5590 | 0.6055 | 0.6568 | 0.3912 | 0.5377 | 0.6933 | 0.8598 | -0.00273 | -0.00110 |
| Xenium kidney cancer (exp) | 0.7445 | 0.7419 | 0.8407 | 0.5626 | 0.6961 | 0.8376 | 0.9359 | -0.00143 | -0.00626 |

*(Negative dMECR means cleaner co-expression purity after 1:1 cell matching and equalizing transcript depth. Against 3 µm expansion, dMECR is cleaner on all 6 open sections; against Baysor 0.9.0, cleaner on 3 of 6: healthy kidney (-0.00268), kidney cancer (-0.00049), and CosMx lung 6 (-0.00020).)*

### Independent five-tissue unseen evaluation (n = 5, prior mode)

Two of the five unseen tissues derive nuclear priors from inner 45% radial cores of reference cells (held identical across all versions and comparators). Including the excluded tiny fixture in a pooled n = 6 check preserves 0.5.0's positive cytoplasm F1 lead over both 0.3.0 and held 0.4.0.

| Method | 1:1 cyto F1 | Median IoU | Raw MECR | Hybrid frac | Wall (s) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| SEPTUM 0.5.0 | 0.5462 ± 0.0986 | 0.6647 ± 0.0591 | 0.0929 ± 0.0262 | 0.2709 ± 0.0992 | 14.12 | 1742.7 ± 394.3 |
| SEPTUM 0.4.0 (held) | 0.5384 ± 0.0990 | 0.6491 ± 0.0641 | 0.1061 ± 0.0292 | 0.3017 ± 0.1044 | 13.22 | 1689.3 ± 366.1 |
| SEPTUM 0.3.0 | 0.5291 ± 0.1014 | 0.6428 ± 0.0662 | 0.0977 ± 0.0293 | 0.2818 ± 0.1068 | 14.22 | 3844.9 ± 1098.1 |
| SEPTUM 0.2.0 | 0.4769 ± 0.1007 | 0.6863 ± 0.0458 | 0.0603 ± 0.0126 | 0.1743 ± 0.0489 | 15.54 | 3155.0 ± 880.1 |
| ProSeg 3.2.0 | 0.4252 ± 0.0813 | 0.4403 ± 0.0611 | 0.0863 ± 0.0270 | 0.2657 ± 0.0994 | 52.19 | — |
| Baysor 0.9.0 | 0.2975 ± 0.0657 | 0.6449 ± 0.0407 | 0.0528 ± 0.0147 | 0.1034 ± 0.0416 | 38.78 | — |
| Voronoi 5 µm | 0.5895 ± 0.0778 | 0.6686 ± 0.0429 | 0.1123 ± 0.0263 | 0.3624 ± 0.1017 | 0.25 | — |

*(Matched-depth 1:1 MECR on the five unseen tissues: 0.5.0 is cleaner by 0.0084 ± 0.0038 vs. held 0.4.0 and 0.0121 vs. 5 µm expansion, within tolerance of 3 µm expansion (0.0031 lower), and statistically tied with 0.3.0 (0.0013 ± 0.0029 higher). Unseen null checks returned 0/17 prior fake-nucleus failures across 40k–1.6M transcripts, 0/6 on 400k duplicate/triplet re-detection nulls, and 0/2 on tiled 1.6M stain-free nulls.)*

### Development, synthetic, null, and runtime summary (0.3.1 vs. 0.5.0)

| Check | v0.3.1 | v0.5.0 | Notes |
|---|---:|---:|---|
| Breast 2-FOV ROI F1 | 0.6843 | 0.6913 | Assigned fraction 0.9469 (beats 3 µm Voronoi 0.6902) |
| Ovary tiny multimodal F1 | 0.7431 | 0.7221 | Stain-free 0.4141 |
| Breast rep1 ROI F1 (exp) | 0.6220 | 0.6345 | Assigned fraction 0.6636 |
| Pancreas ROI F1 | 0.6187 | 0.6227 | Assigned fraction 0.8604 |
| Brain ROI F1 (exp) | 0.6378 | 0.6042 | Assigned fraction 0.6608 |
| S4 packed prior F1 | 0.9676 | 0.9583 | ARI 0.9150 (was 0.9727); bg recall 0.8308 |
| S4 packed stain-free bg recall | 0.7912 | 0.8123 | Macro F1 0.9704, ARI 0.9766 (was 0.9871) |
| S5 corrupted-prior ARI | 0.9268 | 0.9286 | Macro F1 0.9176 |
| S6 3D stacked F1 | 0.9911 | 0.9912 | ARI 0.9960, w_z 2.9368 |
| Low-depth 20-tx/cell cyto AF | 0.9557 | 0.9457 | 576/576 cells, W 2.9705 |
| Held-out 600-cell SF assigned | 0.9865 | 0.9869 | Two seeds: 0.9854, 0.9884 (573, 570 cells) |
| Held-out prior bg recall | 0.807233 | 0.8114 | Mean over 60/240/600-cell tissues (2 seeds each) |
| Tile-50 checkerboard SF fails | 1 | 1 | Out of 13 seeds (max 6 cells); tile-35 2/3 (s31 AF 0.5479 vs 0.4855) |
| Uniform nulls 40k-3.2M (prior) | 0 | 0 | 28/28 runs (plus 27/27 stain-free 40k-1.6M) |
| 1.04M breast wall time (s) | 10.4832 | 12.60455 | 10x interleaved AB/BA 16t (+2.12 s; 9 outer iters each) |
| 1.04M breast peak RSS (MB) | 2088.95 | 2172.55 | VmHWM (+83.6 MB, +4.0%; AF 0.9023 vs 0.9154) |

*(Memory-figure note: the 5,099 MB `v0.3.1` figure in the historical 0.3.1 table below was recorded before PR #4's chunked k-NN memory reduction using `ru_maxrss` on commit `6eed392`; the paired 2088.95 MB figure above is `v0.3.1` after PR #4 on `4a446d1f` measured via `/proc/self/status` `VmHWM`.)*

## Known issues (0.5.0)

- **Held 0.4.0 release:** Version 0.4.0 was held off PyPI after its five-tissue unseen evaluation showed a depth-matched purity drop (0.0104 ± 0.0063 vs. 0.3.0). Version 0.5.0 resolves that drop and ships directly over 0.3.1.
- **Brain and ovary F1:** Mouse brain ROI F1 drops from 0.6378 to 0.6042 (unanchored neuropil peaks plus the 1.0 baseline offset), and ovary tiny multimodal F1 drops from 0.7431 to 0.7221 (stain-free 0.4181 to 0.4141).
- **Polarized kidney cells:** Healthy kidney F1 rises to 0.6055 (vs. 0.5590 in 0.3.1, 0.5875 in 0.2.0), but apical markers remain 66.6%–78.1% unassigned (vs. 73.8%–85.5% in 0.3.1, 33.5%–43.9% in 0.2.0): GATM 73.3%, RIDA 78.1%, GLYATL1 66.6%, BBOX1 69.2%, RBP5 67.3%, S100A1 75.2%.
- **Kidney cancer & synthetic apical fixture:** Kidney cancer F1 is 0.7419 (vs. 0.7445 in 0.3.1, 0.7673 in 0.2.0). On the synthetic detached-apical fixture, peak partitioning yields apical recovery 0.290 vs. 0.339 in 0.3.1 (see CLAIM.md).
- **Synthetic in-cell ARI:** S4 prior ARI drops from 0.9727 to 0.9150 (background recall rises 0.7804 to 0.8308), and prior-mode enclosed pockets tissue-side ARI drops from 0.940/0.914 to 0.819/0.831.
- **Adjacent noise & low-depth AF:** Adjacent-noise prior tissue-side ARI moves 0.921–0.990 to 0.857–0.968 (false cells on the 9x field drop 4 to 0). Stain-free pockets ARI moves 0.958/0.963 to 0.952/0.958 (r=45: 62 to 64), and low-depth 20-tx/cell AF moves 0.9557 to 0.9457.
- **Assigned fractions & runtime:** Assigned fractions drop on Xenium lung (0.9250 to 0.8907), CosMx lung 6 (0.9159 to 0.8380), lung 9 (0.8760 to 0.7662), lung 12 (0.7869 to 0.7591), and 1.04M breast (0.9154 to 0.9023). The 1.04M breast run adds +2.12 s and +83.6 MB VmHWM vs. 0.3.1.
- **Control-probe enrichment:** On the 283k breast ROI, enrichment moves from 8.87x (31/162, 2.16% real unassigned) to 3.03x (26/162, 5.30%). Open-section enrichment is lower on 4 of 6 sections (higher on both kidney sections).
- **Matched-depth purity:** On open sections, MECR is higher than 0.3.1 on CosMx lung 6 (+0.00230) and lung 12 (+0.00040), higher than Baysor on 3 of 6, and higher than 0.2.0 on 4 of 6. On unseen tissues, 0.5.0 is slightly higher than 0.3.0 (0.0013 ± 0.0029, under 0.45 SE) and 0.2.0 (0.0082).
- **4-way transcript decomposition:** Across the six open sections, wrong falls on 5 of 6 (healthy kidney 0.0545 to 0.0577), extra falls on 5 of 6 (0.0041 to 0.0052), right falls on 5 of 6, miss rises on 5 of 6 (Xenium lung 0.0608 to 0.0997), and out falls on 1, ties on 1 (0.0192), and rises on 4.
- **Rising-depth null gap (prior mode):** Under 1x to 10x thinning with redrawn genes (3 seeds), the 283k breast gap narrows from 1.95 pp (0.3.1) to 1.26 pp (95.0%–95.3% vs. 96.4%–96.5%), and Xenium lung narrows from 7.37 pp to 5.27 pp (independent eval: 7.40 to 5.16 pp).
- **Prior-mode fake-nucleus limits:** Retaining 64-nucleus local DM testing raises false-assigned share on 15 of 28 held-out N2–N5 rows by up to +6.3 pp (N3_checker100_r8.0_s31: 0.3441 to 0.4072). On the independent N3_checker50_r8 probe (200k tx), 0.5.0 calls 1008/1000 false cells at 40.57%/38.43% vs. 0.3.1 at 30.45%/29.26% (+10.12/+9.18 pp).
- **Jittered duplicates & tied grids:** Non-zero-jitter duplicate collapse remains omitted (exact co-located collapse only; see CLAIM.md). Tied-coordinate 2 µm binned row-shuffle ARI is 0.999015 (max posterior shift 0.0407).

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
- **Zero false cells across 0.3.0's 150 tested noise-only inputs (plus 0/28 prior and 0/27 stain-free constant-density runs across 40k–3.2M in 0.5.0):** Plate 1 shows 148 of 148 (20 standard/extended, 14 duplicate/re-detection up to 400k transcripts and 10% triplets, 23 depth and square-lattice, 1 wide 20,000-gene panel, and 90 small-N runs), plus 2 tiled 1M-transcript Gaussian and disc nulls (150 total).
- **Control-probe rejection (0.5.0 vs. 0.3.1):** On the 283k breast region, version 0.5.0 leaves 26 of 162 negative-control probes unassigned (16.0% vs 5.3% real unassigned, 3.03x enrichment), compared with 31 of 162 (19.1% vs 2.2%, 8.87x) in 0.3.0/0.3.1.
- **Fast, deterministic, and megascale-ready:** Version 0.5.0 segments 1.04M breast transcripts in 12.60 s and 2173 MB peak RSS (VmHWM) on 16 CPU threads (paired 0.3.1 wheel: 10.48 s, 2089 MB). *(In 0.3.0 on the earlier host: 8.9 s, 4.2x faster than Baysor 0.9.0, 11.3x faster than ProSeg 3.2.0; up to 63.1M transcripts in 12.6 min, 457/457 tiled runs converged.)*
- **Exact symmetries and explicit packaging:** Bit-identical across thread counts (1t vs 16t), 9-orientation O(2) ARI 1.000000 on 283k breast transcripts, and 0 RNG calls. Defines the `polygons` extra and fails loudly at build time if no C++20 compiler is available unless `SEPTUM_ALLOW_PURE_PYTHON=1` is set.

![SEPTUM 0.3.0 benchmark overview](figures/plate1_benchmark_overview.png)

*Historical version 0.3.0 figure; see the version 0.5.0 tables above for current numbers.*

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

### Four-tissue holdout (version 0.3.0)

These four tissues were run on 16 CPU threads and first scored once on an earlier unreleased 0.3.0 draft (never read during design of this release, so reported as a second evaluation rather than an untouched blind set). Version 0.3.0 improves cytoplasm F1 over 0.2.0 on 4 of 4 tissues (+1.3 to +6.8 pp) and beats Voronoi 5 µm on membrane-only F1 (3 of 3), IoU (3 of 4), and MECR (4 of 4).

| Tissue | Tx | SEPTUM F1 | SEPTUM Mem | SEPTUM IoU | SEPTUM MECR | Holdout time | v0.2 F1 | Voronoi F1 (Mem) | ProSeg F1 | Baysor F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CosMx lung FOV 20–22 | 2.8M | 0.559 | — | 0.747 | 0.0811 | 33.2 s | 0.491 | 0.614 (—) | 0.418 | — |
| Prime lymph node A | 1.45M | 0.701 | 0.643 | 0.772 | 0.0375 | 14.6 s | 0.679 | 0.707 (0.631) | 0.434 | 0.357 |
| Prime lymph node B | 1.77M | 0.697 | 0.657 | 0.775 | 0.0300 | 19.9 s | 0.685 | 0.700 (0.645) | 0.420 | — |
| Prime ovary 5k | 846k | 0.678 | 0.550 | 0.749 | 0.0231 | 7.6 s | 0.654 | 0.679 (0.511) | 0.449 | 0.279 |

### Development, regression, and full-slide benchmarks (version 0.3.0, 15 stained datasets)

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

![SEPTUM 0.3.0 holdout, megascale, and downstream biology](figures/plate2_scale_blind_and_biology.png)

*Historical version 0.3.0 figure; see the version 0.5.0 tables above for current numbers.*

### Null calibration and stress tests

- **Noise-only fields (0.3.0 baseline: 150 of 150 = 0 cells; 0.5.0 verified: 0/28 prior 40k–3.2M and 0/27 stain-free 40k–1.6M):** Plate 1 shows 148 of 148 — 20 standard and extended nulls (2D/3D Poisson, ramps, Gaussian/t₃ clouds, flat zones, checkerboards, 1× to 4× steps, sinusoidal stripes, 1.4M Poisson), 14 duplicate/re-detection nulls (including 10% same-gene duplicates at 400k transcripts across seeds 0, 1, 42: 0 vs 6,700–6,744 false cells in 0.2.0, and 10% random-label triplets: 0 vs 7,098), 23 depth-preserving, rising-depth, and square-lattice nulls, 1 wide 20,000-gene panel null, and 90 small-N runs — plus 2 tiled 1M-transcript Gaussian and disc nulls (150 total).
- **Synthetic accuracy and invariances (0.5.0):** On 60 packed mixed-shape cells, version 0.5.0 scores macro F1 0.9583 prior (ARI 0.9150, background recall 0.8308; 0.3.0/0.3.1: 0.9676 / 0.9727 / 0.7804) and 0.9704 stain-free (ARI 0.9766, background recall 0.8123, 60/60 exact cells). Corrupted-prior in-cell ARI is 0.9286 (0.3.1: 0.9268), 3D stacked ARI is 0.9960 (F1 0.9912, w_z 2.9368), all 9 O(2) orientations on the 283k breast ROI yield ARI 1.000000, and all 8 dihedral O(2) orientations on the 50%-missing-nucleus crop yield ARI 1.000000.
- **Adjacent noise and enclosed pockets (0.5.0 vs. 0.3.1):** Pure noise beside tissue assigns 0.0%–0.2% with nuclei (0–3 false cells vs 0–4 in 0.3.1; 9x field drops 4 to 0; tissue ARI 0.857–0.968 vs 0.921–0.990 in 0.3.1) and 1.2%–6.1% without nuclei (6–31 false cells vs 6–31; tissue ARI 0.650–0.784 vs 0.649–0.783). Enclosed noise pockets (radius 30–45) assign 0.6%–1.5% with nuclei (11–13 false cells; tissue ARI 0.819–0.831 vs 0.914–0.940) and 76.1%–77.6% without nuclei (25–64 false cells vs 27–62; tissue ARI 0.952–0.958 vs 0.958–0.963).

## Known limitations

- **Cytoplasm F1, IoU, and MECR vs 5 µm Voronoi:** On all-cell cytoplasm F1, plain 5 µm expansion still ties or leads on most datasets (by 0.1–5.5 pp on the 4-tissue holdout and 2.8 pp median on the 5 sealed datasets). SEPTUM leads on membrane-only F1 on 5 of 6 development/regression and 3 of 3 holdout tissues, on IoU on 10 of 15 development/regression and 3 of 4 holdout tissues (lower on 4 of 15, tied on 1, and lower on sealed median 0.593 vs 0.673), and on hybrid rate on 14 of 15 development/regression and 4 of 4 holdout tissues (MECR is higher than 5 µm expansion on breast full, prostate ROI, and skin ROI).
- **Specificity vs ProSeg and unstained tissues:** On marker co-expression, ProSeg remains lower than SEPTUM on most tissues (at lower cytoplasm F1 and 3.0×–17× slower CPU runtime). On unstained Breast Rep1 and Mouse Brain, version 0.3.0 assigns fewer transcripts and has higher MECR/hybrid rate than 0.2.0 (see table above), and assigned UMI on the tiny 32k-row Visium HD patch drops from 36.0% to 19.8%.
- **Stain-free edge cases:** Supply nuclear priors whenever available. Without nuclei, real stained ROI cytoplasm F1 is 0.37–0.42 (up from 0.06–0.30 in 0.2.0), but adjacent noise beside tissue can over-split the tissue side (93–116 cells for 60 true, ARI 0.65–0.78), coarsely binned 2-unit grids recover 0–3/60 cells (13–34/60 in 0.2.0), sparse/dense CosMx can under-assign or over-split, and very dense synthetic cells (700–1,500 tx/cell) over-split (prior mode is 42–44/40, F1 0.98–0.99).
- **Small gene panels and editable fallback:** Very small panels (G = 5 or 10) trigger roughly 1/20 Poisson null seeds at under 2% assigned. With `SEPTUM_ALLOW_PURE_PYTHON=1` and a missing compiler, wheel builds succeed while editable (`pip install -e`) builds still expect the compiled extension.
- **Open constants:** Twenty constants are classified as open `CLIFF/HEURISTIC` rows under a uniform 0.02 perturbation threshold (up from 18 in 0.3.1 and 19 in held 0.4.0: deleted `log2_offset = ln 2`, restored `surface_offset = 1.0`, promoted `sigma_surf_0 = 0.75` and `a_np_cap_mult = 1.0`; 22 counting the two zero-constant derived multipliers `W_c_mult` and `h_c_mult`); see [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md) for the full sweep.

## Documentation

- [METHOD.md](METHOD.md) — Complete 1-to-1 mathematical specification and surviving-constants table.
- [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md) — Empirical 0.5×/2× constant-cliff perturbation audit.
- [CLAIM.md](CLAIM.md) — Input/output contracts, determinism guarantees, trusted base, and explicit non-claims.
- [CHANGELOG.md](CHANGELOG.md) — Release history.

## License and citation

Licensed under the [Apache-2.0](LICENSE) license. See [CITATION.cff](CITATION.cff) for citation metadata.
