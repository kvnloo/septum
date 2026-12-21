# SEPTUM

**SEPTUM** is a zero-tuning-knob spatial transcript-to-cell segmentation engine for 2D and 3D subcellular spatial transcriptomics (Xenium, CosMx SMI, MERFISH, and sparse 2 µm binned Visium HD).

Version 0.7.0 decouples global tissue scales from empty noise regions via signal-weighted quantiles, scales local background intensity by regional mesoscale density, and removes the one-sided background ratchet from spatial KDE voting.

On the independent 15-dataset unseen evaluation (8 Xenium, 4 MERSCOPE, 3 CosMx), 0.7.0 lifts prior 1:1 cytoplasm F1 from 0.7133 to 0.7304 (+0.0172, 95% CI [+0.0025, +0.0400], 10/0/5 win) and stain-free F1 from 0.3205 to 0.3488 (+0.0284, 13/0/2 win), at tied matched-depth purity vs. 0.6.0 (+0.0002).

On the earlier independent five-tissue unseen evaluation, 0.5.0 reached 0.5462 ± 0.0986 strict 1:1 cytoplasm F1 (+0.0171 ± 0.0079 vs. 0.3.0) and 0.6647 ± 0.0591 median IoU (+0.0219 ± 0.0092 vs. 0.3.0), while reversing held 0.4.0's depth-matched purity drop (+0.0084 ± 0.0038 cleaner than 0.4.0; tied with 0.3.0 at 0.0013 ± 0.0029 higher, under 0.45 SE).

*(On the same five unseen tissues, 0.5.0 also leads 0.2.0 by +0.0692, ProSeg 3.2.0 by +0.1210 ± 0.0317, and Baysor 0.9.0 by +0.2487 in 1:1 cytoplasm F1, while trailing plain 5 µm expansion by 0.0433 at much cleaner depth-matched purity. Mean runtime matches 0.3.0 at 14.12 s vs. 14.22 s with 54.7% lower mean peak RSS: 1742.7 vs. 3844.9 MiB. Positive ordering over both 0.3.0 and held 0.4.0 also holds across the pooled six-dataset sensitivity check.)*

In version 0.3.0's sealed evaluation, marker co-expression and hybrid-cell share were worse on 4 of 5 tissues vs. 0.2.0, with 1 tie; matching cells 1:1 to shared nuclei and equalizing transcript depth shows most of the rise (~82% of the raw sealed gap) reflects 0.2.0's smaller, more numerous cells, while a small real loss remains. Version 0.3.0 also cut stain-free duplicate-detection false cells at 400,000 transcripts to zero.

On the version 0.3.0 four-tissue holdout below, cytoplasm F1 tied or trailed a plain 5 µm nuclear expansion by 0.1 to 5.5 points, while leading on membrane-only boundary F1 (3 of 3), cell IoU (3 of 4), and marker co-expression (4 of 4).

On those 15 unseen datasets, 0.7.0 is undefeated against ProSeg 3.2.0 (+0.2383, 15/0/0 win) and Baysor 0.9.0 (+0.2878, 15/0/0 win), posts a positive mean delta over 5 µm expansion (0.7270, +0.0034, 6/0/9, tied within CI), and ties 10 µm expansion (0.7637, -0.0332, 8/0/7, tied within CI). Canonicalizing the 22 open internal constants remains a standing target.

Version 0.7.0 runs a deterministic C++20/OpenMP solver with optional nuclear priors and an optional FP64 CUDA backend, with zero user-facing tuning knobs. Twenty-two internal cliff constants remain open in [METHOD.md](METHOD.md) and [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md) (none closed as kept; 25 counting three derived multipliers).


## What's new in 0.7.0

- **Signal-weighted global scales (`O(n)` deterministic quickselect):** Weights `r0`, capped area, `lam_ref`, `r_dens`, `p_global`, `log_lam_med`, `h_kde`, `h_mode_sf`, and EM background pools by local signal (`s_loc_i`/`s_eff_i`). Stain-free 4x noise-box cell-count drift drops from -26.8%/-34.1%/-61.3% to +2.1%/+6.3%/-3.6% (0 false calls in noise), and M1 ARI restores above 0.955 (0.9873).
- **Regional mesoscale background rate:** Scales per-transcript background intensity continuously as `lam_bg * (lam_meso_i / lam_ref) ** r_dens`, lifting 50/50 3x-thinning unthinned-half prior ARI from 0.8255/0.8129 to 0.9155/0.8942 and narrowing rising-depth null gaps to -0.81 / -0.72 pp.
- **Cell-vs-cell spatial KDE & I/O cleanup:** Normalizes spatial KDE voting across competing foreground cells (`kdefg_max = max_s kdefg`, deleting dead `kde0` across CPU/reference/CUDA), lifting open-6 F1 (+0.71 pp), fg ARI on 6/6, D3 (+1.59 pp), D5 (+2.67 pp), and inner-45%+drop50 F1 (+5.42 pp to 0.5104). Frees temp string arrays in `io.py` (`del ov_str, ov_na`).

### Open-tier paired evaluation (0.6.0 vs. 0.7.0, development tier)

Measured from isolated prebuilt wheels on 16 CPU threads (development tier; independent 15-dataset unseen evaluation for 0.7.0 is reported below). Against 5 µm expansion, 0.7.0 leads on all 4 stain-referenced sections (+0.50 to +4.61 pp) and trails 3 µm by 0.0093 mean F1 there (+0.0307 across all 6; all-6 mean 0.6770 to 0.6841; fg ARI 0.0893 to 0.1037, up 6/6).

| Dataset (reference type) | v0.6.0 F1 | v0.7.0 F1 | v0.7.0 AF | 2 µm | 3 µm | 5 µm | 10 µm | dMECR vs 0.3.1 | dMECR vs 5 µm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Xenium lung cancer (stain) | 0.6431 | 0.6429 | 0.9100 | 0.5878 | 0.6382 | 0.6379 | 0.6228 | -0.00219 | -0.00486 |
| CosMx lung 6 (stain) | 0.7120 | 0.7078 | 0.8508 | 0.7246 | 0.7279 | 0.6617 | 0.6137 | +0.00265 | -0.00388 |
| CosMx lung 9 (stain) | 0.6432 | 0.6432 | 0.7915 | 0.5982 | 0.6555 | 0.6205 | 0.5692 | -0.00175 | -0.00479 |
| CosMx lung 12 (stain) | 0.6576 | 0.6557 | 0.7836 | 0.6077 | 0.6648 | 0.6480 | 0.5850 | +0.00155 | -0.00304 |
| Xenium healthy kidney (exp) | 0.6359 | 0.6690 | 0.7204 | 0.3912 | 0.5377 | 0.6933 | 0.8598 | -0.00118 | -0.00016 |
| Xenium kidney cancer (exp) | 0.7702 | 0.7862 | 0.8765 | 0.5626 | 0.6961 | 0.8376 | 0.9359 | -0.00191 | -0.00486 |

*(Negative dMECR means cleaner co-expression purity after 1:1 matching and depth equalization. Cleaner on 6/6 vs. 5 µm, 5/6 vs. 3 µm (healthy kidney +0.00024), 4/6 vs. 0.3.1 (mean -0.00047), and 1/6 vs. Baysor (healthy kidney -0.00090). Open-6 stain-free mean F1 rises 0.3308 to 0.3456 (+1.48 pp).)*

### Independent 15-dataset unseen evaluation (n = 15, prior & stain-free)

Evaluated across 8 Xenium, 4 MERSCOPE (nuclear priors derived from inner 45% radial cores of reference cells, held identical across all methods), and 3 CosMx datasets (13 human, 2 mouse; 16 CPU threads, 5,000 resamples).

Prior F1 means by stratum (0.6.0 to 0.7.0; Voronoi 5 µm in parentheses): Xenium (n = 8) 0.6927 to 0.7243 (0.6973), MERSCOPE (n = 4) 0.7540 to 0.7571 (0.7857), CosMx (n = 3) 0.7140 to 0.7114 (0.7280), real-nuclear-only (n = 11) 0.6985 to 0.7207 (0.7057), and membrane-only F1 (n = 3 CosMx) 0.7819 to 0.7855 (0.7891).

| Method | 1:1 cyto F1 mean [95% CI] | Raw MECR mean [95% CI] | fg ARI | Both-asgn. ARI | Median IoU | Hybrid frac | Neg-ctrl unass. (n = 13) | Wall med (s)* | RSS med (MB)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SEPTUM 0.7.0 (prior) | 0.7304 [0.6888, 0.7715] | 0.0349 [0.0242, 0.0471] | 0.2068 | 0.8940 | 0.7552 | 0.0845 | 0.2973 | 6.47 | 1120.5 |
| SEPTUM 0.6.0 (prior) | 0.7133 [0.6612, 0.7613] | 0.0341 [0.0232, 0.0463] | 0.1661 | 0.8945 | 0.7359 | 0.0804 | 0.3386 | 6.84 | 1111.5 |
| SEPTUM 0.5.0 (prior) | 0.6905 [0.6285, 0.7438] | 0.0334 [0.0226, 0.0457] | 0.1184 | 0.8982 | 0.7144 | 0.0765 | 0.3577 | 5.99 | 1102.9 |
| ProSeg 3.2.0 | 0.4921 [0.4214, 0.5618] | 0.0265 [0.0162, 0.0383] | 0.0481 | 0.6988 | 0.3985 | 0.0521 | 0.6387 | 53.76 | 326.3 |
| Baysor 0.9.0 (prior) | 0.4427 [0.3849, 0.4968] | 0.0243 [0.0174, 0.0321] | 0.5542 | 0.6080 | 0.5720 | 0.0502 | 0.0879 | 24.72 | 371.7 |
| Voronoi 3 µm | 0.6509 [0.5512, 0.7346] | 0.0329 [0.0213, 0.0463] | 0.1027 | 0.9317 | 0.6924 | 0.0785 | 0.3874 | 0.08 | 437.5 |
| Voronoi 5 µm | 0.7270 [0.6502, 0.7933] | 0.0370 [0.0243, 0.0515] | 0.4503 | 0.9108 | 0.7380 | 0.0919 | 0.2771 | 0.09 | 319.3 |
| Voronoi 10 µm | 0.7637 [0.7174, 0.8082] | 0.0411 [0.0274, 0.0564] | 0.6655 | 0.8969 | 0.7735 | 0.1074 | 0.1575 | 0.08 | 438.6 |
| SEPTUM 0.7.0 (stain-free) | 0.3488 [0.2852, 0.4110] | 0.0408 [0.0283, 0.0535] | 0.0274 | 0.5239 | 0.2505 | 0.1198 | 0.4847 | 9.18 | 977.3 |
| SEPTUM 0.6.0 (stain-free) | 0.3205 [0.2564, 0.3822] | 0.0310 [0.0223, 0.0398] | 0.0104 | 0.5282 | 0.2393 | 0.0848 | 0.5399 | 8.12 | 948.6 |
| SEPTUM 0.5.0 (stain-free) | 0.3204 [0.2564, 0.3821] | 0.0310 [0.0223, 0.0398] | 0.0104 | 0.5282 | 0.2393 | 0.0848 | 0.5399 | 7.80 | 945.2 |
| Baysor 0.9.0 (stain-free) | 0.4170 [0.3759, 0.4608] | 0.0323 [0.0227, 0.0426] | 0.4460 | 0.4794 | 0.3579 | 0.0789 | 0.0901 | 23.22 | 368.3 |

*Wall and RSS scope: SEPTUM and Voronoi report in-process wall time and isolated full-process peak RSS (319.3 MB Voronoi 5 µm floor in the matched container); ProSeg and Baysor report CLI wall time and binary RSS.*

*Runtime and RSS medians: full-worker 8.74 s (0.7.0) vs. 9.68 s (0.6.0), 59.77 s ProSeg, 29.97 s Baysor. Medians of per-dataset 0.7.0/0.6.0 ratios: prior 1.0269x wall, 0.9790x full-worker, 1.0067x RSS; stain-free 1.0768x wall, 1.0169x RSS.*

*Paired 0.7.0 vs. 0.6.0 prior: cyto F1 +0.0172 [+0.0025, +0.0400] (10/0/5 win), fg ARI +0.0406 (13/0/2 win), median IoU +0.0193 (11/1/3 win), raw MECR +0.0008 (5/1/9 tied within CI), both-assigned ARI -0.0005 (5/0/10 tied within CI), hybrid frac +0.0040 (4/0/11 loss), neg-ctrl unassigned -0.0413 (0/4/9 loss; still above Voronoi 5 µm 0.2771).*

*Paired prior comparators: vs. ProSeg +0.2383 (15/0/0 win), Baysor +0.2878 (15/0/0 win), Voronoi 3 µm +0.0795 (9/0/6 tied within CI), Voronoi 5 µm +0.0034 (6/0/9 tied within CI), Voronoi 10 µm -0.0332 (8/0/7 tied within CI).*

*Paired stain-free (0.7.0 vs. 0.6.0): F1 +0.0284 [+0.0133, +0.0431] (13/0/2 win; vs. Baysor -0.0682, 3/0/12 loss), fg ARI +0.0170 (15/0/0 win), raw MECR +0.0098 (0/1/14 loss), hybrid frac +0.0350 (0/1/14 loss), neg-ctrl unassigned -0.0553 (4/0/9 loss).*

*Non-headline diagnostics: cytoplasmic RIGHT/WRONG_CELL/BG is 0.7105/0.1115/0.1781 vs. 0.6.0 0.6809/0.1070/0.2121 (RIGHT +0.0296 win, WRONG_CELL +0.0044 loss, BG -0.0341 win). Analytic exact matched-depth 1:1 MECR is +0.0002 [-0.0002, +0.0008] vs. 0.6.0 (7/0/8 tied within CI) and -0.0023 [-0.0043, -0.0003] vs. Voronoi 5 µm (11/0/4 win).*

*Null and invariance runs: all 34/34 completed with 0 false cells across all hard gates (50k–1.6M scaling, 3x gradient, 6/6 mixed-noise halves, 400k dup/triplets, 20/20 transcript-centered 400k, 6/6 zero-flip perm/det, 200/200 planted).*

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

### Development, synthetic, null, and runtime summary (0.6.0 vs. 0.7.0)

| Check | v0.6.0 | v0.7.0 | Notes |
|---|---:|---:|---|
| Breast 2-FOV ROI F1 | 0.6903 | 0.6901 | Assigned fraction 0.9566 (ties 3 µm Voronoi 0.6902) |
| Ovary tiny multimodal F1 | 0.7262 | 0.7304 | Stain-free macro F1 0.4386 (+2.45 pp vs. 0.4141) |
| Breast rep1 ROI F1 (exp) | 0.6733 | 0.6892 | Assigned fraction 0.7134 (+1.59 pp) |
| Pancreas ROI F1 | 0.6188 | 0.6139 | Assigned fraction 0.9009 |
| Brain ROI F1 (exp) | 0.6418 | 0.6685 | Assigned fraction 0.7164 (+2.67 pp) |
| S4 packed prior F1 | 0.9596 | 0.9584 | ARI 0.9565 (was 0.9417); bg recall 0.7237 |
| S4 packed stain-free bg recall | 0.8123 | 0.7547 | Macro F1 0.9587, ARI 0.9674 |
| S5 corrupted-prior ARI | 0.9396 | 0.9546 | Macro F1 0.9264 (+1.50 pp ARI) |
| S6 3D stacked F1 | 0.9903 | 0.9893 | ARI 0.9974, w_z 2.9368 |
| Low-depth 20-tx/cell cyto AF | 0.9515 | 0.9512 | 576/576 cells, W 2.9705 |
| Held-out 600-cell SF assigned | 0.9869 | 0.9879 | Two seeds: 0.9863, 0.9894 (580, 565 cells) |
| Held-out prior bg recall | 0.7884 | 0.7632 | Mean over 60/240/600-cell tissues (2 seeds each) |
| Tile-50 checkerboard SF fails | 1 | 1 | Out of 13 seeds (max 6 cells); tile-35 2/3 |
| Uniform nulls 40k-3.2M (prior) | 0 | 0 | 28/28 prior, 27/27 SF, plus 0/20 transcript-centered 400k |
| 1.04M breast wall time (s) | 13.02715 | 14.41045 | 10x AB/BA 16t (+1.38 s; paired +1.4442 s) |
| 1.04M breast peak RSS (MB) | 2168.95 | 2216.55 | VmHWM (+47.60 MB; AF 0.9248 vs. 0.9155) |

*(Memory note: 5,099 MB v0.3.1 below predates chunked k-NN; paired 1.04M VmHWM above reflects chunked k-NN. On 10x AB/BA 1M string-overlaps_nucleus parquet, `del ov_str, ov_na` moves median RSS 599.10 to 594.02 MB [-5.08 MB, within 10-run IQR 19.2/22.3 MB; paired -10.10 MB, 95% CI [-24.18, +12.91] MB].)*

## Known issues (0.7.0)

- **Background recall & small F1 dips:** Removing the KDE background ratchet and regionalizing background lowers S4 prior/SF bg recall (0.7777 to 0.7237 / 0.8123 to 0.7547), held-out prior bg recall (0.7884 to 0.7632), minority-fixture bg recall (0.703 to 0.655), CosMx lung 6 (0.7120 to 0.7078), D4 (0.6188 to 0.6139), and tinyC (0.6643 to 0.6591).
- **Inner-45% proxy costs:** Across six inner-45% proxies, F1 rises 6/6 (mean 0.7702 to 0.7789; combined inner-45%+drop50 lung 6 0.4562 to 0.5104) while raw MECR rises 6/6 (lung 12 0.1106 to 0.1116; combined 0.0356 to 0.0377).
- **50%-missing-nucleus proxy costs:** F1 rises on lung 12 (0.4883 to 0.4981) and lung 6 (0.2725 to 0.2763; hlung 0.3217 to 0.3222 within tie variation), while raw MECR rises 3/3 (lung 12 0.1463 to 0.1512) and right_frac dips 3/3.
- **4-way transcript decomposition (0.6.0 to 0.7.0):** Across all 6 open sections, right rises 6/6 (+0.0029 to +0.0409), miss falls 6/6 (-0.0048 to -0.0476), and out falls 6/6 (-0.0007 to -0.0139), while wrong rises 6/6 (+0.0016 to +0.0067) and extra rises 6/6 (+0.0007 to +0.0139).
- **Matched-depth purity & control probes:** Against 0.3.1, mean open-6 dMECR is -0.00047 (4/6 cleaner; lung 6 +0.00265, lung 12 +0.00155); cleaner 5/6 vs. 3 µm and 6/6 vs. 5 µm. On 283k breast, control enrichment rises 3.43x (26/162) to 3.59x (25/162); across open-6, 3 rise, 2 tie, and 1 dips 0.01 (lung 12 1.60 to 1.59).
- **Polarized kidney cells:** Healthy kidney F1 rises 0.6359 to 0.6690 and kidney cancer F1 rises 0.7702 to 0.7862, while healthy apical markers fall to 51.2%–66.2% unassigned (vs. 61.1%–72.1% in 0.6.0).
- **Prior-mode fake-nucleus limits:** With the 64-nucleus local DM test unchanged, removing the KDE background ratchet raises false-assigned share on prior-mode N2–N5 rows (N3_checker50_r8_s31/s32: 42.0%/39.9% to 51.3%/47.2%), step_400k (71/32 to 97/48), dup5pct (251 to 273), and flat_2zone (207 to 212).
- **Enclosed pockets:** Prior-mode tissue ARI on radius 30/45 pockets rises 0.899/0.903 to 0.924/0.920, while pocket noise assigned rises (prior 0.023/0.007 to 0.044/0.013, r45 cells 11 to 12; SF 0.776/0.761 to 0.944/0.912, r30 cells 25 to 31).
- **Adjacent noise (SF):** Noise assigned/cells rise on mixed_d100 (0.029 to 0.080, 17 to 22, ARI 0.784 to 0.666), mixed_d50 (0.049 to 0.124, ARI 0.725 to 0.705), mixed_d25 (0.061 to 0.100), and mixed_d25_9x (0.012 to 0.046, 6 to 12, ARI 0.650 to 0.955).
- **Adjacent noise (prior):** mixed_d100 moves 0.003/3 to 0.008/5 (ARI 0.900 to 0.938), mixed_d50 moves 0 to 1 false cell (0.002 assigned), and mixed_d25_9x keeps 0/0 false calls while tissue ARI moves 0.971 to 0.949.
- **Runtime & peak RSS:** On the 1.04M breast run (10x AB/BA, 16t), median wall time rises 13.03 to 14.41 s (+1.38 s; paired +1.44 s, 95% CI [+1.10, +1.52] s) and VmHWM rises 2168.95 to 2216.55 MB (+47.60 MB); 62-row held-out wall sum rises 72.3 to 102.3 s.
- **Stress-test residuals:** Stain-free float32 (offset 10,000) D1 ARI moves 0.6819 to 0.6210 (both-assigned 0.8536 to 0.8305) from strided probe sampling. Under 50/50 3x thinning, SF ari_all rises 3/3 and prior D1/hl rise +8.2–9.0 pp, while prior l6 dips 0.9114 to 0.8816 and SF ari_fg0 dips on D1/hl (0.683/0.658 to 0.531/0.483; l6 0.138 to 0.455).
- **Rising-depth null gap (prior mode):** Under 1x–10x thinning with redrawn genes (3 seeds), the 283k breast and 188k lung mean gaps narrow from +0.83/+3.59 pp to -0.81/-0.72 pp (slight negative overshoot from regional scaling; both halves stay > 92% assigned).
- **Unseen 15-dataset losses (0.7.0):** Prior vs. 0.6.0: hybrid frac 0.0804 to 0.0845 (+0.0040 loss), neg-ctrl unassigned 0.3386 to 0.2973 (-0.0413 loss), WRONG_CELL 0.1070 to 0.1115 (loss), CosMx F1 0.7140 to 0.7114. SF vs. 0.6.0: raw MECR +0.0098, hybrid frac +0.0350, neg-ctrl -0.0553 (all losses); SF trails Baysor 0.3488 vs. 0.4170 (loss).
- **Unseen mixed-noise & checker limits (0.7.0):** Mixed-noise SF real-region count drops up to -58.49% (mean -30.25% vs. -28.92% in 0.6.0; exact real-only -63.14%, worst 0.6.0 -69.52%; 0/6 noise calls). Adversarial N3_checker50_r8 rises 0.4310/0.4071 to 0.4816/0.4585 (1010/1000 cells).
- **Unseen thinning & symmetry limits (0.7.0):** 3x thinning prior left/right ARI is 0.8616/0.5724 (worst 0.7631/0.2130); SF right half drops 0.2480 to 0.1414 (left 0.4378, worst 0.0734). Worst rot90/mirror/float32 ARI is 0.9998/0.9947/0.9949 prior and 0.9885/0.9569/0.8201 SF (0.6.0 SF float32: 0.8426).
- **M1 restored & remaining limits:** Signal-weighted scales restore M1 4x noise-box tissue ARI from 0.9426 to 0.9873 (test floor restored >= 0.955, 0 false cells in noise). Non-zero-jitter duplicate collapse and same-type minority cell-size differences remain open.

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

*Historical version 0.3.0 figure; see the version 0.7.0 tables above for current numbers.*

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

*Historical version 0.3.0 figure; see the version 0.7.0 tables above for current numbers.*

### Null calibration and stress tests

- **Noise-only fields (0.3.0 baseline: 150 of 150 = 0 cells; 0.6.0 verified: 0/28 prior 40k–3.2M, 0/27 stain-free 40k–1.6M, and 0/20 transcript-centered 400k):** Plate 1 shows 148 of 148 — 20 standard and extended nulls (2D/3D Poisson, ramps, Gaussian/t₃ clouds, flat zones, checkerboards, 1× to 4× steps, sinusoidal stripes, 1.4M Poisson), 14 duplicate/re-detection nulls (including 10% same-gene duplicates at 400k transcripts across seeds 0, 1, 42: 0 vs 6,700–6,744 false cells in 0.2.0, and 10% random-label triplets: 0 vs 7,098), 23 depth-preserving, rising-depth, and square-lattice nulls, 1 wide 20,000-gene panel null, and 90 small-N runs — plus 2 tiled 1M-transcript Gaussian and disc nulls (150 total).
- **Synthetic accuracy and invariances (0.6.0):** On 60 packed mixed-shape cells, version 0.6.0 scores macro F1 0.9596 prior (ARI 0.9417, background recall 0.7777; 0.5.0: 0.9583 / 0.9150 / 0.8308) and 0.9704 stain-free (ARI 0.9766, background recall 0.8123, 60/60 exact cells). Corrupted-prior in-cell ARI is 0.9396 (0.5.0: 0.9286), 3D stacked ARI is 0.9972 (F1 0.9903, w_z 2.9368), and O(2) (9/9 breast, 8/8 drop50), gene-ID permutation, and 7.3× coordinate scaling all yield ARI 1.000000.
- **Adjacent noise and enclosed pockets (0.6.0 vs. 0.5.0):** Pure noise beside tissue assigns 0.0%–0.3% with nuclei (0–3 false cells; tissue ARI 0.900–0.971 vs 0.857–0.968 in 0.5.0) and 1.2%–6.1% without nuclei (6–31 false cells; tissue ARI 0.650–0.784). Enclosed noise pockets (radius 30–45) assign 0.7%–2.3% with nuclei (11–13 false cells; tissue ARI 0.899–0.903 vs 0.819–0.831) and 76.1%–77.6% without nuclei (25–64 false cells; tissue ARI 0.952–0.958).

## Known limitations

- **Cytoplasm F1, IoU, and MECR vs 5 µm Voronoi:** On all-cell cytoplasm F1, plain 5 µm expansion still ties or leads on most datasets (by 0.1–5.5 pp on the 4-tissue holdout and 2.8 pp median on the 5 sealed datasets). SEPTUM leads on membrane-only F1 on 5 of 6 development/regression and 3 of 3 holdout tissues, on IoU on 10 of 15 development/regression and 3 of 4 holdout tissues (lower on 4 of 15, tied on 1, and lower on sealed median 0.593 vs 0.673), and on hybrid rate on 14 of 15 development/regression and 4 of 4 holdout tissues (MECR is higher than 5 µm expansion on breast full, prostate ROI, and skin ROI).
- **Specificity vs ProSeg and unstained tissues:** On marker co-expression, ProSeg remains lower than SEPTUM on most tissues (at lower cytoplasm F1 and 3.0×–17× slower CPU runtime). On unstained Breast Rep1 and Mouse Brain, version 0.3.0 assigns fewer transcripts and has higher MECR/hybrid rate than 0.2.0 (see table above), and assigned UMI on the tiny 32k-row Visium HD patch drops from 36.0% to 19.8%.
- **Stain-free edge cases:** Supply nuclear priors whenever available. Without nuclei, real stained ROI cytoplasm F1 is 0.37–0.42 (up from 0.06–0.30 in 0.2.0), but adjacent noise beside tissue can over-split the tissue side (93–116 cells for 60 true, ARI 0.65–0.78), coarsely binned 2-unit grids recover 0–3/60 cells (13–34/60 in 0.2.0), sparse/dense CosMx can under-assign or over-split, and very dense synthetic cells (700–1,500 tx/cell) over-split (prior mode is 42–44/40, F1 0.98–0.99).
- **Small gene panels and editable fallback:** Very small panels (G = 5 or 10) trigger roughly 1/20 Poisson null seeds at under 2% assigned. With `SEPTUM_ALLOW_PURE_PYTHON=1` and a missing compiler, wheel builds succeed while editable (`pip install -e`) builds still expect the compiled extension.
- **Open constants:** Twenty-two constants remain open `CLIFF/HEURISTIC` rows under a 0.02 threshold (unchanged from 0.6.0: zero new heuristic literals in 0.7.0; `lepski_k_min = 12` stays open at 0.0179; 25 counting three derived multipliers). See [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md).

## Documentation

- [METHOD.md](METHOD.md) — Complete 1-to-1 mathematical specification and surviving-constants table.
- [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md) — Empirical 0.5×/2× constant-cliff perturbation audit.
- [CLAIM.md](CLAIM.md) — Input/output contracts, determinism guarantees, trusted base, and explicit non-claims.
- [CHANGELOG.md](CHANGELOG.md) — Release history.

## License and citation

Licensed under the [Apache-2.0](LICENSE) license. See [CITATION.cff](CITATION.cff) for citation metadata.
