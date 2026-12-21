# SEPTUM

**SEPTUM** is a zero-tuning-knob spatial transcript-to-cell segmentation engine for 2D and 3D subcellular spatial transcriptomics (Xenium, CosMx SMI, MERFISH, and sparse 2 µm binned Visium HD).

Version 0.6.0 fixes the wide-cytoplasm normalization dilution in 0.5.0 by evaluating the unconfined Steiner-shell reference at the mid-shell radius (R + 0.5 W), adds deterministic C++20/OpenMP cell-type-aware Lepski reach pooling, and mass-filters unanchored peaks before partitioning. On the independent 15-dataset unseen evaluation (8 Xenium, 4 MERSCOPE, 3 CosMx), 0.6.0 lifts prior-guided 1:1 cytoplasm F1 from 0.6905 to 0.7133 (+0.0227, 95% CI [+0.0059, +0.0442], 12/0/3 win) at tied matched-depth purity (+0.0001 vs. 0.5.0, 95% CI [-0.0005, +0.0007]).

On the earlier independent five-tissue unseen evaluation, 0.5.0 reached 0.5462 ± 0.0986 strict 1:1 cytoplasm F1 (+0.0171 ± 0.0079 vs. 0.3.0) and 0.6647 ± 0.0591 median IoU (+0.0219 ± 0.0092 vs. 0.3.0), while reversing held 0.4.0's depth-matched purity drop (+0.0084 ± 0.0038 cleaner than 0.4.0; tied with 0.3.0 at 0.0013 ± 0.0029 higher, under 0.45 SE).

*(On the same five unseen tissues, 0.5.0 also leads 0.2.0 by +0.0692, ProSeg 3.2.0 by +0.1210 ± 0.0317, and Baysor 0.9.0 by +0.2487 in 1:1 cytoplasm F1, while trailing plain 5 µm expansion by 0.0433 at much cleaner depth-matched purity. Mean runtime matches 0.3.0 at 14.12 s vs. 14.22 s with 54.7% lower mean peak RSS: 1742.7 vs. 3844.9 MiB. Positive ordering over both 0.3.0 and held 0.4.0 also holds across the pooled six-dataset sensitivity check.)*

In version 0.3.0's sealed evaluation, marker co-expression and hybrid-cell share were worse on 4 of 5 tissues vs. 0.2.0, with 1 tie; matching cells 1:1 to shared nuclei and equalizing transcript depth shows most of the rise (~82% of the raw sealed gap) reflects 0.2.0's smaller, more numerous cells, while a small real loss remains. Version 0.3.0 also cut stain-free duplicate-detection false cells at 400,000 transcripts to zero.

On the version 0.3.0 four-tissue holdout below, cytoplasm F1 tied or trailed a plain 5 µm nuclear expansion by 0.1 to 5.5 points, while leading on membrane-only boundary F1 (3 of 3), cell IoU (3 of 4), and marker co-expression (4 of 4).

On those 15 unseen datasets, 0.6.0 leads ProSeg 3.2.0 by +0.2211 (15/0/0) and Baysor 0.9.0 by +0.2706 (14/0/1), and ties both 3 µm (0.6509, +0.0624, 95% CI [-0.0176, +0.1527]) and 5 µm expansion (0.7270, -0.0137, 95% CI [-0.0710, +0.0485], closing 62% of 0.5.0's -0.0365 gap) within CI. Closing the remaining gap to 5 µm and 10 µm expansion and canonicalizing the 22 open internal constants remain our targets.

Version 0.6.0 runs a deterministic C++20/OpenMP solver with optional nuclear priors and an optional FP64 CUDA backend, with zero user-facing tuning knobs. Every internal constant is audited in [METHOD.md](METHOD.md) and [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md) under a uniform 0.02 perturbation threshold (22 open cliff constants remain, none closed as kept; 24 counting two derived multipliers).


## What's new in 0.6.0

- **Mid-shell Steiner normalization:** Evaluates the unconfined reference at the arithmetic mid-shell radius (R + 0.5 W) instead of R, eliminating the density dilution on wide-cytoplasm and shrunk-nucleus cells (+2.86 pp across six inner-45% shrunk-prior proxies, raw MECR up 6/6; +6.21 pp on combined inner-45% and 50%-missing-nucleus CosMx lung 6, raw MECR 0.0261 to 0.0356).
- **Cell-type-aware Lepski reach (C++20/OpenMP):** Repools fixed upfront per-nucleus areas using cosine type-posterior weights once initial cell types form, restoring cytoplasm recall on a 1/6 minority large cell type from 0.699 to 0.911 (+21.2 pp) (background recall 0.777 to 0.703), with bit-identical thread parity (0.0, 1t vs. 4t/8t) and NumPy fallback parity (<= 1.78e-15).
- **Mass-filtered peak partitioning & median-floor area cap:** Retains unanchored density peaks for Voronoi partitioning only when their unique-site mass reaches at least max(k_d, median(U_nuc)), excludes zero-cytoplasm nuclei from log-space medians without warnings, and adds a median-nucleus floor to the site-level area cap (flattening a_np_cap_mult from 0.0431 to 0.0071).

### Open-tier paired evaluation (0.5.0 vs. 0.6.0, development tier)

Measured from isolated prebuilt wheels on 16 CPU threads (development tier; independent 15-dataset unseen results are summarized in the table below). Against 5 µm expansion, 0.6.0 leads on all four stain-referenced sections (+0.52 to +5.03 pp) and trails 3 µm expansion by 0.0076 mean F1 across those four stain-referenced sections (leading by +0.0236 across all six; all-6 mean rises 0.6662 to 0.6770, +1.08 pp).

| Dataset (reference type) | v0.5.0 F1 | v0.6.0 F1 | v0.6.0 AF | 2 µm | 3 µm | 5 µm | 10 µm | dMECR vs 0.3.1 | dMECR vs 5 µm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Xenium lung cancer (stain) | 0.6424 | 0.6431 | 0.9020 | 0.5878 | 0.6382 | 0.6379 | 0.6228 | -0.00311 | -0.00589 |
| CosMx lung 6 (stain) | 0.7131 | 0.7120 | 0.8433 | 0.7246 | 0.7279 | 0.6617 | 0.6137 | +0.00254 | -0.00350 |
| CosMx lung 9 (stain) | 0.6409 | 0.6432 | 0.7758 | 0.5982 | 0.6555 | 0.6205 | 0.5692 | -0.00093 | -0.00433 |
| CosMx lung 12 (stain) | 0.6534 | 0.6576 | 0.7726 | 0.6077 | 0.6648 | 0.6480 | 0.5850 | +0.00184 | -0.00211 |
| Xenium healthy kidney (exp) | 0.6055 | 0.6359 | 0.6861 | 0.3912 | 0.5377 | 0.6933 | 0.8598 | -0.00146 | -0.00035 |
| Xenium kidney cancer (exp) | 0.7419 | 0.7702 | 0.8627 | 0.5626 | 0.6961 | 0.8376 | 0.9359 | -0.00242 | -0.00521 |

*(Negative dMECR means cleaner co-expression purity after 1:1 cell matching and equalizing transcript depth. Against 5 µm expansion, dMECR is cleaner on all 6 open sections; against 3 µm, cleaner on 4 of 6 (healthy kidney +0.00050, lung 12 +0.00017); against Baysor 0.9.0, cleaner on 1 of 6 (healthy kidney -0.00046), tied on 1 (kidney cancer 0.00000), and higher on 4 (CosMx lung 6 +0.00051).)*
### Independent 15-dataset unseen evaluation (n = 15, prior & stain-free)

Evaluated across 8 Xenium, 4 MERSCOPE (nuclear priors derived from inner 45% radial cores of reference cells, held identical across all methods), and 3 CosMx datasets (13 human, 2 mouse; 16 CPU threads, 4-decimal bootstrap over 5,000 resamples). All three platforms improve over 0.5.0: Xenium 0.6527 to 0.6927 (+0.0400), MERSCOPE 0.7506 to 0.7540 (+0.0034), CosMx 0.7114 to 0.7140 (+0.0025), real-nuclear-prior subset (n = 11) 0.6687 to 0.6985 (+0.0298), and membrane-only F1 (n = 3 CosMx) 0.7772 to 0.7819 (+0.0047).

| Method | 1:1 cyto F1 mean [95% CI] | Raw MECR mean [95% CI] | fg ARI | Both-asgn. ARI | Median IoU | Neg-ctrl unass. (n = 13) | Wall med (s)* | RSS med (MB)* |
|---|---|---|---:|---:|---:|---:|---:|---:|
| SEPTUM 0.6.0 (prior) | 0.7133 [0.6612, 0.7613] | 0.0341 [0.0232, 0.0463] | 0.1661 | 0.8945 | 0.7359 | 0.3386 | 6.76 | 1108.4 |
| SEPTUM 0.5.0 (prior) | 0.6905 [0.6285, 0.7438] | 0.0334 [0.0226, 0.0457] | 0.1184 | 0.8982 | 0.7144 | 0.3577 | 5.99 | 1102.9 |
| ProSeg 3.2.0 | 0.4921 [0.4214, 0.5618] | 0.0265 [0.0162, 0.0383] | 0.0481 | 0.6988 | 0.3985 | 0.6387 | 53.76 | 326.3 |
| Baysor 0.9.0 (prior) | 0.4427 [0.3849, 0.4968] | 0.0243 [0.0174, 0.0321] | 0.5542 | 0.6080 | 0.5720 | 0.0879 | 24.72 | 371.7 |
| Voronoi 3 µm | 0.6509 [0.5512, 0.7346] | 0.0329 [0.0213, 0.0463] | 0.1027 | 0.9317 | 0.6924 | 0.3874 | 0.08 | 437.5 |
| Voronoi 5 µm | 0.7270 [0.6502, 0.7933] | 0.0370 [0.0243, 0.0515] | 0.4503 | 0.9108 | 0.7380 | 0.2771 | 0.08 | 320.2 |
| Voronoi 10 µm | 0.7637 [0.7174, 0.8082] | 0.0411 [0.0274, 0.0564] | 0.6655 | 0.8969 | 0.7735 | 0.1575 | 0.08 | 438.6 |
| SEPTUM 0.6.0 (stain-free) | 0.3204 [0.2564, 0.3821] | 0.0310 [0.0223, 0.0398] | 0.0104 | 0.5282 | 0.2393 | 0.5399 | 7.45 | 947.2 |
| SEPTUM 0.5.0 (stain-free) | 0.3204 [0.2564, 0.3821] | 0.0310 [0.0223, 0.0398] | 0.0104 | 0.5282 | 0.2393 | 0.5399 | 7.80 | 945.2 |
| Baysor 0.9.0 (stain-free) | 0.4170 [0.3759, 0.4608] | 0.0323 [0.0227, 0.0426] | 0.4460 | 0.4794 | 0.3579 | 0.0901 | 23.22 | 368.3 |

*Wall and RSS scope: SEPTUM and Voronoi rows report in-process segmentation wall time and full Python-worker peak RSS (320.2 MB Voronoi 5 µm floor in the matched 0.6.0/0.5.0 container vs. 437.5–438.6 MB in the baseline container); ProSeg 3.2.0 and Baysor 0.9.0 report standalone CLI wall time (with CSV I/O) and native-binary RSS. Full-worker median wall time (load + method + scoring) is 9.15 s for 0.6.0 vs. 9.49 s for 0.5.0 (median ratio 0.9782x), 59.77 s for ProSeg 3.2.0, and 29.97 s for Baysor 0.9.0. Matched-container 0.6.0 vs. 0.5.0 median ratios are 1.0339x in-process wall and 1.0061x peak RSS.

*(Paired 0.6.0 vs. 0.5.0 prior: fg ARI +0.0478 [15/0/0 win], median IoU +0.0215 [11/2/2 win], raw unthinned MECR +0.0006 [95% CI [+0.0001, +0.0013], 5/0/10 loss], both-assigned ARI -0.0037 [1/0/14 loss], neg-ctrl unassigned -0.0191 [0/4/9 loss], hybrid frac +0.0040 [2/0/13 loss]. Against Voronoi 10 µm, cyto F1 is -0.0504 [95% CI [-0.1039, -0.0037], 8/0/7 loss]. Optional non-headline diagnostics: cytoplasmic RIGHT/WRONG_CELL/BG is 0.6808/0.1070/0.2121 vs. 0.5.0's 0.6453/0.1008/0.2539 [RIGHT +0.0355 15/0/0, WRONG_CELL +0.0062 loss, BG -0.0417]; analytic exact matched-depth 1:1 MECR is tied within CI vs. 0.5.0 [+0.0001, 95% CI [-0.0005, +0.0007], 8/0/7] and cleaner vs. Voronoi 5 µm [-0.0025, 95% CI [-0.0044, -0.0008], 10/0/5 win]. Note: independent unseen F1 gain +0.0227 exceeds open-tier all-6 +0.0108 and stain-4 +0.0015. All 32/32 null and invariance runs completed with 0 false cells across structureless 50k–1.6M scaling [tiled and untiled], 3x depth gradient, mixed real+noise [6/6], and 400k duplicate/triplet re-detection [6/6]; 6/6 zero-flip row/gene permutation and thread/ordering determinism; 200/200 planted cells recovered.)*

### Independent five-tissue unseen evaluation (n = 5, prior mode, earlier suite)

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

### Development, synthetic, null, and runtime summary (0.5.0 vs. 0.6.0)

| Check | v0.5.0 | v0.6.0 | Notes |
|---|---:|---:|---|
| Breast 2-FOV ROI F1 | 0.6913 | 0.6903 | Assigned fraction 0.9530 (ties 3 µm Voronoi 0.6902) |
| Ovary tiny multimodal F1 | 0.7221 | 0.7262 | Stain-free 0.4141 |
| Breast rep1 ROI F1 (exp) | 0.6345 | 0.6733 | Assigned fraction 0.6949 (+3.88 pp) |
| Pancreas ROI F1 | 0.6227 | 0.6188 | Assigned fraction 0.8869 |
| Brain ROI F1 (exp) | 0.6042 | 0.6418 | Assigned fraction 0.6882 (+3.76 pp) |
| S4 packed prior F1 | 0.9583 | 0.9596 | ARI 0.9417 (was 0.9150); bg recall 0.7777 |
| S4 packed stain-free bg recall | 0.8123 | 0.8123 | Macro F1 0.9704, ARI 0.9766 |
| S5 corrupted-prior ARI | 0.9286 | 0.9396 | Macro F1 0.9194 (+1.10 pp) |
| S6 3D stacked F1 | 0.9912 | 0.9903 | ARI 0.9972, w_z 2.9368 |
| Low-depth 20-tx/cell cyto AF | 0.9457 | 0.9515 | 576/576 cells, W 2.9705 |
| Held-out 600-cell SF assigned | 0.9869 | 0.9869 | Two seeds: 0.9854, 0.9884 (573, 570 cells) |
| Held-out prior bg recall | 0.8114 | 0.7884 | Mean over 60/240/600-cell tissues (2 seeds each) |
| Tile-50 checkerboard SF fails | 1 | 1 | Out of 13 seeds (max 6 cells); tile-35 2/3 (s31 AF 0.5479) |
| Uniform nulls 40k-3.2M (prior) | 0 | 0 | 28/28 prior, 27/27 SF, plus 0/20 transcript-centered 400k |
| 1.04M breast wall time (s) | 12.19555 | 12.5645 | 10x interleaved AB/BA 16t (+0.37 s; paired +0.3103 s) |
| 1.04M breast peak RSS (MB) | 2172.25 | 2169.05 | VmHWM (-3.20 MB; AF 0.9155 vs 0.9023) |

*(Memory-figure note: the 5,099 MB `v0.3.1` figure in the historical 0.3.1 table below was recorded before PR #4's chunked k-NN memory reduction using `ru_maxrss` on commit `6eed392`; the paired 2172.25 MB (`v0.5.0`) and 2169.05 MB (`v0.6.0`) figures above reflect PR #4's chunked k-NN memory reduction measured via `/proc/self/status` `VmHWM` (paired `v0.3.1` on `4a446d1f` was 2088.95 MB).)*

## Known issues (0.6.0)

- **Paired proxy costs:** Across six inner-45% shrunk-prior proxies, raw MECR rises on 6/6 (e.g., CosMx lung 12 0.0989 to 0.1106; combined inner-45% + drop50 lung 6 0.0261 to 0.0356). Drop-50% right_frac dips on 3/3 (33.5%->32.0%, 29.0%->27.9%, 43.6%->42.8%); the 1/6 minority fixture's background recall moves 0.777 to 0.703.
- **Background recall & tiny F1 dips:** S4 prior background recall moves 0.8308 to 0.7777 (ARI rises 0.9150 to 0.9417), and held-out prior background recall moves 0.8114 to 0.7884. Breast 2-FOV F1 moves 0.6913 to 0.6903, pancreas 0.6227 to 0.6188, and CosMx lung 6 0.7131 to 0.7120.
- **Polarized kidney cells:** Healthy kidney F1 rises 0.6055 to 0.6359, and apical markers drop to 61.1%–72.1% unassigned (vs. 66.6%–78.1% in 0.5.0, 73.8%–85.5% in 0.3.1, 33.5%–43.9% in 0.2.0): GATM 67.7%, RIDA 72.1%, GLYATL1 61.1%, BBOX1 62.9%, RBP5 64.4%, S100A1 70.1%.
- **Matched-depth purity:** Against 0.3.1, mean open-6 dMECR is -0.00059 (4/6 cleaner; lung 6 +0.00254, lung 12 +0.00184). Against 3 µm expansion, 4/6 are cleaner (healthy kidney +0.00050, lung 12 +0.00017); against Baysor 0.9.0, 1/6 is cleaner and 1/6 tied (lung 6 +0.00051).
- **4-way transcript decomposition (0.5.0 to 0.6.0):** Across all 6 open sections, right rises on 6/6, miss falls on 6/6, and out falls on 5/6 (kidney cancer flat at 0.0192), while wrong rises on 6/6 (+0.0011 to +0.0065) and extra rises on 6/6 (+0.0001 to +0.0120).
- **Control-probe enrichment:** On the 283k breast ROI, enrichment rises from 3.03x (26/162, 5.3% real unassigned) to 3.43x (26/162, 4.7%). Across the six open sections, enrichment drops on 3, ties on 2, and rises on 1 (kidney cancer 1.41x to 1.46x).
- **Runtime & peak RSS:** On the 1.04M breast run (10x interleaved AB/BA, 16t), median wall time rises from 12.20 s to 12.56 s (+0.37 s; paired +0.31 s, 95% CI [+0.22, +0.48] s), while peak VmHWM drops from 2172.3 MB to 2169.1 MB (-3.2 MB). Held-out 62-row wall sum drops 88.1 s to 71.8 s.
- **Rising-depth null gap (prior mode):** Under 1x to 10x thinning with redrawn genes (3 seeds), the 283k breast gap narrows from 1.26 pp to 0.83 pp (96.0%–96.1% vs. 96.9%), and Xenium lung narrows from 5.27 pp to 3.59 pp (88.8%–88.9% vs. 92.4%–92.5%).
- **Prior-mode fake-nucleus limits:** With the 64-nucleus local DM test unchanged from 0.3.1, the wider 0.6.0 extent raises false-assigned share on 14 of 28 held-out N2–N5 rows by up to +3.99 pp (N3_checker50_r8.0_s31: 0.3804 to 0.4203; s32: 0.3651 to 0.3988). On the independent N3_checker50_r8 probe: 1008 (0.4310) and 1000 (0.4071) vs. 0.4057 and 0.3843 in 0.5.0.
- **Unseen 15-dataset paired caveats:** Raw unthinned MECR rises 0.0334 to 0.0341 (+0.0006, 5/0/10), both-assigned ARI moves 0.8982 to 0.8945 (-0.0037, 1/0/14), neg-ctrl unassigned drops 0.3577 to 0.3386 (-0.0191, 0/4/9), WRONG_CELL rises +0.0062, and stain-free cyto F1 stays unchanged at 0.3204 (vs. Baysor 0.4170).
- **Unseen stress-test limits (targeted next):** Appended noise beside real tissue gives 0 false cells in noise (6/6) but cuts stain-free real-region cell counts up to -69.52% (prior max 0.51%). Structured 50/50 3x thinning gives prior mean left/right ARI 0.7394/0.5597 (worst right 0.1647 vs. 0.1782 in 0.5.0; stain-free 0.4268/0.2480).
- **Unseen coordinate-symmetry & float32 worst ARI:** Prior rot90 / mirror / float32 worst ARI is 0.9995 / 0.9958 / 0.9958 (0.5.0: 0.9999 / 0.9964 / 0.9967); stain-free is 0.9949 / 0.9684 / 0.8426 (unchanged from 0.5.0; 2/3 float32 reps below 0.95). Open-tier 283k breast O(2) (9/9) and drop50 (8/8) remain 1.000000.
- **Enclosed pockets & adjacent noise:** Enclosed noise pockets (radius 30–45) prior-mode tissue ARI rises 0.819/0.831 to 0.899/0.903, while pocket assigned fraction moves 0.015/0.006 to 0.023/0.007. Adjacent-noise prior tissue ARI rises 0.857–0.968 to 0.900–0.971 (100% noise AF 0.002 to 0.003).
- **Disconnected noise-box shift (M1):** Under a 4x-area distant noise box (0 false cells in noise, W drift <= 2%), tissue-side ARI is 0.9426 (test floor updated from 0.955 to 0.94, reflecting global background-prior dilution; see CLAIM.md).
- **Jittered duplicates & same-type minorities:** Non-zero-jitter duplicate collapse remains omitted (exact co-located collapse only). Type-aware reach fixes distinct minority types (+21.2 pp), while large cells sharing the exact same cell type as compact neighbors still pool toward their median.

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
- **Zero false cells across 0.3.0's 150 tested noise-only inputs (plus 0/28 prior, 0/27 stain-free 40k–3.2M, and 0/20 transcript-centered 400k runs in 0.6.0):** Plate 1 shows 148 of 148 (20 standard/extended, 14 duplicate/re-detection up to 400k transcripts and 10% triplets, 23 depth and square-lattice, 1 wide 20,000-gene panel, and 90 small-N runs), plus 2 tiled 1M-transcript Gaussian and disc nulls (150 total).
- **Control-probe rejection (0.6.0 vs. 0.5.0):** On the 283k breast region, version 0.6.0 leaves 26 of 162 negative-control probes unassigned (16.0% vs 4.7% real unassigned, 3.43x enrichment), up from 3.03x (26/162, 5.3%) in 0.5.0 (0.3.1: 31/162, 2.2%, 8.87x).
- **Fast, deterministic, and megascale-ready:** Version 0.6.0 segments 1.04M breast transcripts in 12.56 s and 2169 MB peak RSS (VmHWM) on 16 CPU threads (paired 0.5.0 wheel: 12.20 s, 2172 MB). *(In 0.3.0 on the earlier host: 8.9 s, 4.2x faster than Baysor 0.9.0, 11.3x faster than ProSeg 3.2.0; up to 63.1M transcripts in 12.6 min, 457/457 tiled runs converged.)*
- **Exact symmetries and explicit packaging:** Bit-identical across thread counts (1t vs 16t), 9-orientation O(2) ARI 1.000000 on 283k breast transcripts, and 0 RNG calls. Defines the `polygons` extra and fails loudly at build time if no C++20 compiler is available unless `SEPTUM_ALLOW_PURE_PYTHON=1` is set.

![SEPTUM 0.3.0 benchmark overview](figures/plate1_benchmark_overview.png)

*Historical version 0.3.0 figure; see the version 0.6.0 tables above for current numbers.*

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

*Historical version 0.3.0 figure; see the version 0.6.0 tables above for current numbers.*

### Null calibration and stress tests

- **Noise-only fields (0.3.0 baseline: 150 of 150 = 0 cells; 0.6.0 verified: 0/28 prior 40k–3.2M, 0/27 stain-free 40k–1.6M, and 0/20 transcript-centered 400k):** Plate 1 shows 148 of 148 — 20 standard and extended nulls (2D/3D Poisson, ramps, Gaussian/t₃ clouds, flat zones, checkerboards, 1× to 4× steps, sinusoidal stripes, 1.4M Poisson), 14 duplicate/re-detection nulls (including 10% same-gene duplicates at 400k transcripts across seeds 0, 1, 42: 0 vs 6,700–6,744 false cells in 0.2.0, and 10% random-label triplets: 0 vs 7,098), 23 depth-preserving, rising-depth, and square-lattice nulls, 1 wide 20,000-gene panel null, and 90 small-N runs — plus 2 tiled 1M-transcript Gaussian and disc nulls (150 total).
- **Synthetic accuracy and invariances (0.6.0):** On 60 packed mixed-shape cells, version 0.6.0 scores macro F1 0.9596 prior (ARI 0.9417, background recall 0.7777; 0.5.0: 0.9583 / 0.9150 / 0.8308) and 0.9704 stain-free (ARI 0.9766, background recall 0.8123, 60/60 exact cells). Corrupted-prior in-cell ARI is 0.9396 (0.5.0: 0.9286), 3D stacked ARI is 0.9972 (F1 0.9903, w_z 2.9368), and O(2) (9/9 breast, 8/8 drop50), gene-ID permutation, and 7.3× coordinate scaling all yield ARI 1.000000.
- **Adjacent noise and enclosed pockets (0.6.0 vs. 0.5.0):** Pure noise beside tissue assigns 0.0%–0.3% with nuclei (0–3 false cells; tissue ARI 0.900–0.971 vs 0.857–0.968 in 0.5.0) and 1.2%–6.1% without nuclei (6–31 false cells; tissue ARI 0.650–0.784). Enclosed noise pockets (radius 30–45) assign 0.7%–2.3% with nuclei (11–13 false cells; tissue ARI 0.899–0.903 vs 0.819–0.831) and 76.1%–77.6% without nuclei (25–64 false cells; tissue ARI 0.952–0.958).

## Known limitations

- **Cytoplasm F1, IoU, and MECR vs 5 µm Voronoi:** On all-cell cytoplasm F1, plain 5 µm expansion still ties or leads on most datasets (by 0.1–5.5 pp on the 4-tissue holdout and 2.8 pp median on the 5 sealed datasets). SEPTUM leads on membrane-only F1 on 5 of 6 development/regression and 3 of 3 holdout tissues, on IoU on 10 of 15 development/regression and 3 of 4 holdout tissues (lower on 4 of 15, tied on 1, and lower on sealed median 0.593 vs 0.673), and on hybrid rate on 14 of 15 development/regression and 4 of 4 holdout tissues (MECR is higher than 5 µm expansion on breast full, prostate ROI, and skin ROI).
- **Specificity vs ProSeg and unstained tissues:** On marker co-expression, ProSeg remains lower than SEPTUM on most tissues (at lower cytoplasm F1 and 3.0×–17× slower CPU runtime). On unstained Breast Rep1 and Mouse Brain, version 0.3.0 assigns fewer transcripts and has higher MECR/hybrid rate than 0.2.0 (see table above), and assigned UMI on the tiny 32k-row Visium HD patch drops from 36.0% to 19.8%.
- **Stain-free edge cases:** Supply nuclear priors whenever available. Without nuclei, real stained ROI cytoplasm F1 is 0.37–0.42 (up from 0.06–0.30 in 0.2.0), but adjacent noise beside tissue can over-split the tissue side (93–116 cells for 60 true, ARI 0.65–0.78), coarsely binned 2-unit grids recover 0–3/60 cells (13–34/60 in 0.2.0), sparse/dense CosMx can under-assign or over-split, and very dense synthetic cells (700–1,500 tx/cell) over-split (prior mode is 42–44/40, F1 0.98–0.99).
- **Small gene panels and editable fallback:** Very small panels (G = 5 or 10) trigger roughly 1/20 Poisson null seeds at under 2% assigned. With `SEPTUM_ALLOW_PURE_PYTHON=1` and a missing compiler, wheel builds succeed while editable (`pip install -e`) builds still expect the compiled extension.
- **Open constants:** Twenty-two constants are classified as open `CLIFF/HEURISTIC` rows under a uniform 0.02 perturbation threshold (up from 20 in 0.5.0: flattened `a_np_cap_mult` via the median-nucleus floor, added `rcell_mid_frac = 0.5` and `cent_far_mass_mult = 1.0`, promoted `lepski_k_min = 12`; `sigma_surf_0 = 0.75` stays open despite falling to 0.0187; 24 counting derived `h_c_mult` and `d_ac_vs_du_mult`); see [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md) for the full sweep.

## Documentation

- [METHOD.md](METHOD.md) — Complete 1-to-1 mathematical specification and surviving-constants table.
- [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md) — Empirical 0.5×/2× constant-cliff perturbation audit.
- [CLAIM.md](CLAIM.md) — Input/output contracts, determinism guarantees, trusted base, and explicit non-claims.
- [CHANGELOG.md](CHANGELOG.md) — Release history.

## License and citation

Licensed under the [Apache-2.0](LICENSE) license. See [CITATION.cff](CITATION.cff) for citation metadata.
