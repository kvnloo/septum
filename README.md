# SEPTUM

**SEPTUM** is a zero-tuning-knob spatial transcript-to-cell segmentation engine for 2D and 3D subcellular spatial transcriptomics (Xenium, CosMx SMI, MERFISH, and sparse 2 µm binned Visium HD).

Version 0.10.0 adds smooth prior-trust KDE smoothing, stain-free unique-site NCV bilateral peak discovery, reliability-blended background rates, and signal-weighted gene homophily. On the 1.04M breast slide with nuclei it cuts wall time and peak RSS; on the 15 unseen tissues prior wall is level, stain-free is 8.6% slower, and median RSS edges up.

On the independent 15-dataset unseen evaluation (8 Xenium, 4 MERSCOPE, 3 CosMx), 0.10.0 reaches SEPTUM's highest prior 1:1 cytoplasm F1 at 0.7368 vs. 0.7304 in 0.7.0 (+0.0064, 95% CI [+0.0026, +0.0103], 11/0/4 win), lifting fg ARI (+0.0258, 15/0/0 win), median IoU (+0.0055, win), and matched-depth hybrid fraction (0.0856 to 0.0829, win), while prior control-probe unassigned dips (-0.0109).

On the earlier independent five-tissue unseen evaluation, 0.5.0 reached 0.5462 ± 0.0986 strict 1:1 cytoplasm F1 (+0.0171 ± 0.0079 vs. 0.3.0) and 0.6647 ± 0.0591 median IoU (+0.0219 ± 0.0092 vs. 0.3.0), while reversing held 0.4.0's depth-matched purity drop (+0.0084 ± 0.0038 cleaner than 0.4.0; tied with 0.3.0 at 0.0013 ± 0.0029 higher, under 0.45 SE).

*(On the same five unseen tissues, 0.5.0 also leads 0.2.0 by +0.0692, ProSeg 3.2.0 by +0.1210 ± 0.0317, and Baysor 0.9.0 by +0.2487 in 1:1 cytoplasm F1, while trailing plain 5 µm expansion by 0.0433 at much cleaner depth-matched purity. Mean runtime matches 0.3.0 at 14.12 s vs. 14.22 s with 54.7% lower mean peak RSS: 1742.7 vs. 3844.9 MiB. Positive ordering over both 0.3.0 and held 0.4.0 also holds across the pooled six-dataset sensitivity check.)*

In version 0.3.0's sealed evaluation, marker co-expression and hybrid-cell share were worse on 4 of 5 tissues vs. 0.2.0, with 1 tie; matching cells 1:1 to shared nuclei and equalizing transcript depth shows most of the rise (~82% of the raw sealed gap) reflects 0.2.0's smaller, more numerous cells, while a small real loss remains. Version 0.3.0 also cut stain-free duplicate-detection false cells at 400,000 transcripts to zero.

On the version 0.3.0 four-tissue holdout below, cytoplasm F1 tied or trailed a plain 5 µm nuclear expansion by 0.1 to 5.5 points, while leading on membrane-only boundary F1 (3 of 3), cell IoU (3 of 4), and marker co-expression (4 of 4).

On those 15 unseen datasets, 0.10.0 is undefeated on 1:1 cytoplasm F1 against ProSeg 3.2.0 (+0.2447, 15/0/0 win) and Baysor 0.9.0 (+0.2941, 15/0/0 win; less pure on MECR 3/0/12 vs. both), leads 5 µm expansion by +0.0098 (tied within CI; cleaner MECR -0.0025, 10/0/5 win), and ties 10 µm expansion (0.7637, -0.0269, 9/0/6). Canonicalizing the 23 open internal constants remains a standing target.

Version 0.10.0 runs a deterministic C++20/OpenMP solver with optional nuclear priors and an optional FP64 CUDA backend, with zero user-facing tuning knobs. Twenty-three internal cliff constants remain open in [METHOD.md](METHOD.md) and [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md) (zero new vs. `main`; 26 counting three derived multipliers).


## What's new in 0.10.0

- **Smooth prior-trust KDE & reliability-blended background:** Interpolates KDE smoothing as `(1 / k_d) ** (1 - kappa_prior)` and blends `p_bg` with `p_global` by `beta_g`, keeping control rejection (3.70x vs. 3.59x) while lifting open-6 F1 (+0.26 pp), fg ARI (+1.07 pp), and improving depth-matched MECR vs. 0.7.0 across all 6 comparators.
- **Stain-free unique-site NCV bilateral NMS (0 new constants):** Reuses `nn_m` with debiased TF-IDF cosine (`s_gene = 0` reduces to spatial NMS). With `p_bg` blending, open-6 SF F1 rises 0.3456 to 0.3525 (+0.69 pp on ~350-cell 1-FOV CosMx crops; full-section 0.3341 to 0.3384, +0.43 pp, 3/6 up, all 3 CosMx down) at cleaner raw MECR.
- **Signal-weighted `rho_raw`, core cleanups & seam recovery:** Computes `rho_raw` on signal-weighted unique sites (M1 ARI 0.9873 to 0.9947), smooths peak seeding, uses monotone radial probes, fixes `_wquant_1d(q >= 1.0)`, preserves PR #9 seam recovery, and cuts 1.04M breast wall (-0.53 s) and RSS (-67.30 MB).

### Open-tier paired evaluation (0.7.0 vs. 0.10.0, development tier)

Measured from isolated prebuilt wheels on 16 CPU threads (development tier; 0.10.0's independent 15-dataset unseen evaluation is reported immediately below). Against 5 µm expansion, 0.10.0 leads 4/4 stain-referenced sections (+0.44 to +4.69 pp; all-6 mean 0.6841 to 0.6867; fg ARI 0.1037 to 0.1144).

| Dataset (reference type) | v0.7.0 F1 | v0.10.0 F1 | v0.10.0 AF | 2 µm | 3 µm | 5 µm | 10 µm | dMECR vs 0.3.1 | dMECR vs 5 µm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Xenium lung cancer (stain) | 0.6429 | 0.6425 | 0.9181 | 0.5878 | 0.6382 | 0.6379 | 0.6228 | -0.00251 | -0.00559 |
| CosMx lung 6 (stain) | 0.7078 | 0.7086 | 0.8521 | 0.7246 | 0.7279 | 0.6617 | 0.6137 | +0.00298 | -0.00334 |
| CosMx lung 9 (stain) | 0.6432 | 0.6448 | 0.7942 | 0.5982 | 0.6555 | 0.6204 | 0.5692 | -0.00153 | -0.00520 |
| CosMx lung 12 (stain) | 0.6557 | 0.6525 | 0.7848 | 0.6077 | 0.6648 | 0.6481 | 0.5850 | +0.00145 | -0.00283 |
| Xenium healthy kidney (exp) | 0.6690 | 0.6815 | 0.7367 | 0.3912 | 0.5377 | 0.6933 | 0.8598 | -0.00220 | -0.00143 |
| Xenium kidney cancer (exp) | 0.7862 | 0.7903 | 0.8803 | 0.5626 | 0.6961 | 0.8376 | 0.9359 | -0.00109 | -0.00449 |

*(Negative dMECR is cleaner after 1:1 matching and depth equalization: cleaner 6/6 vs. 5 µm (-0.00381), 6/6 vs. 3 µm (-0.00153), 4/6 vs. 0.3.1 (-0.00048). Open-6 SF F1 rises 0.3456 to 0.3525 (+0.69 pp, 5/6 on ~350-cell 1-FOV CosMx crops; full-section 0.3341 to 0.3384, +0.43 pp, 3/6 up, all 3 CosMx down, baARI 0.5203 to 0.5151, raw MECR cleaner 6/6).)*

### Independent 15-dataset unseen evaluation (n = 15, prior & stain-free)

Evaluated across 8 Xenium, 4 MERSCOPE (nuclear priors derived from inner 45% radial cores of reference cells, held identical across all methods), and 3 CosMx datasets (13 human, 2 mouse; 16 CPU threads, 5,000 resamples).

Prior F1 means by stratum (0.7.0 to 0.10.0; Voronoi 5 µm in parentheses): Xenium (n = 8) 0.7243 to 0.7356 (0.6973), MERSCOPE (n = 4) 0.7571 to 0.7592 (0.7857), CosMx (n = 3) 0.7114 to 0.7103 (0.7280), real-nuclear-only (n = 11) 0.7207 to 0.7287 (0.7057), and verified membrane-only F1 (n = 3 CosMx) 0.7855 to 0.7807 (0.7891); stain-free membrane-only F1 rises 0.5179 to 0.5537.

| Method | 1:1 cyto F1 mean [95% CI] | Raw MECR mean [95% CI] | fg ARI | Both-asgn. ARI | Median IoU | Hybrid frac | Neg-ctrl unass. (n = 13) | Wall med (s)* | RSS med (MB)* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SEPTUM 0.10.0 (prior) | 0.7368 [0.6970, 0.7772] | 0.0345 [0.0243, 0.0470] | 0.2326 | 0.8945 | 0.7607 | 0.0822 | 0.2864 | 6.57 | 1133.4 |
| SEPTUM 0.7.0 (prior) | 0.7304 [0.6888, 0.7715] | 0.0349 [0.0242, 0.0471] | 0.2068 | 0.8940 | 0.7552 | 0.0845 | 0.2973 | 6.52 | 1117.3 |
| SEPTUM 0.6.0 (prior) | 0.7133 [0.6612, 0.7613] | 0.0341 [0.0232, 0.0463] | 0.1661 | 0.8945 | 0.7359 | 0.0804 | 0.3386 | 6.84 | 1111.5 |
| SEPTUM 0.5.0 (prior) | 0.6905 [0.6285, 0.7438] | 0.0334 [0.0226, 0.0457] | 0.1184 | 0.8982 | 0.7144 | 0.0765 | 0.3577 | 5.99 | 1102.9 |
| ProSeg 3.2.0 | 0.4921 [0.4214, 0.5618] | 0.0265 [0.0162, 0.0383] | 0.0481 | 0.6988 | 0.3985 | 0.0521 | 0.6387 | 53.76 | 326.3 |
| Baysor 0.9.0 (prior) | 0.4427 [0.3849, 0.4968] | 0.0243 [0.0174, 0.0321] | 0.5542 | 0.6080 | 0.5720 | 0.0502 | 0.0879 | 24.72 | 371.7 |
| Voronoi 3 µm | 0.6509 [0.5512, 0.7346] | 0.0329 [0.0213, 0.0463] | 0.1027 | 0.9317 | 0.6924 | 0.0785 | 0.3874 | 0.08 | 437.5 |
| Voronoi 5 µm | 0.7270 [0.6502, 0.7933] | 0.0370 [0.0243, 0.0515] | 0.4503 | 0.9108 | 0.7380 | 0.0919 | 0.2771 | 0.09 | 319.4 |
| Voronoi 10 µm | 0.7637 [0.7174, 0.8082] | 0.0411 [0.0274, 0.0564] | 0.6655 | 0.8969 | 0.7735 | 0.1074 | 0.1575 | 0.08 | 438.6 |
| SEPTUM 0.10.0 (stain-free) | 0.3450 [0.2822, 0.4048] | 0.0391 [0.0283, 0.0499] | 0.0338 | 0.5111 | 0.2517 | 0.1061 | 0.4568 | 9.12 | 987.1 |
| SEPTUM 0.7.0 (stain-free) | 0.3489 [0.2853, 0.4110] | 0.0408 [0.0283, 0.0535] | 0.0274 | 0.5239 | 0.2505 | 0.1198 | 0.4847 | 8.45 | 962.1 |
| SEPTUM 0.6.0 (stain-free) | 0.3205 [0.2564, 0.3822] | 0.0310 [0.0223, 0.0398] | 0.0104 | 0.5282 | 0.2393 | 0.0848 | 0.5399 | 8.12 | 948.6 |
| SEPTUM 0.5.0 (stain-free) | 0.3204 [0.2564, 0.3821] | 0.0310 [0.0223, 0.0398] | 0.0104 | 0.5282 | 0.2393 | 0.0848 | 0.5399 | 7.80 | 945.2 |
| Baysor 0.9.0 (stain-free) | 0.4170 [0.3759, 0.4608] | 0.0323 [0.0227, 0.0426] | 0.4460 | 0.4794 | 0.3579 | 0.0789 | 0.0901 | 23.22 | 368.3 |

*Wall and RSS scope: 0.10.0, 0.7.0, and Voronoi 5 µm ran in the same container (balanced alternating order, 16 CPU threads, VmHWM relay; 319.4 MB Voronoi 5 µm Python floor). ProSeg and Baysor report standalone native binary RSS; Voronoi 3/10 µm come from an earlier ~118 MB higher-floor image.*

*Paired 0.10.0 vs. 0.7.0 prior: cyto F1 +0.0064 [+0.0026, +0.0103] (11/0/4 win), fg ARI +0.0258 [+0.0123, +0.0404] (15/0/0 win), median IoU +0.0055 [+0.0004, +0.0110] (9/0/6 win), raw MECR -0.0004 (9/0/6), hybrid -0.0023 (13/0/2), both-assigned ARI +0.0005 (8/0/7), neg-ctrl -0.0109 (loss; +0.1984 > Baysor). Wall geomean 0.9981x; RSS 1117.3 to 1133.4 MB.*

*Paired prior comparators: vs. ProSeg +0.2447 (15/0/0 win), Baysor +0.2941 (15/0/0 win), Voronoi 3 µm +0.0859 (9/0/6 tie), Voronoi 5 µm +0.0098 (6/0/9 tie; cleaner MECR -0.0025, 10/0/5 win), Voronoi 10 µm -0.0269 (9/0/6 tie; cleaner MECR -0.0065, 12/0/3 win). Still trails Voronoi 5 µm on fg ARI (-0.2177) and both-assigned ARI (-0.0164).*

*Paired 0.10.0 vs. 0.7.0 stain-free: cyto F1 -0.0039 [-0.0150, +0.0047] (8/0/7 tie; vs. Baysor -0.0720, 3/0/12 loss), fg ARI +0.0064 (15/0/0 win), hybrid frac -0.0137 [-0.0281, -0.0019] (win), raw MECR -0.0017 (tie), both-assigned ARI -0.0127 (3/0/12 loss), neg-ctrl -0.0279 (loss; +0.3667 > Baysor 13/0/0); geomean wall 1.0859x (8.45 to 9.12 s), RSS 962.1 to 987.1 MB.*

*Non-headline diagnostics (0.10.0 vs. 0.7.0 prior): cytoplasmic RIGHT/WRONG_CELL/BG is 0.7218/0.1114/0.1669 vs. 0.7105/0.1115/0.1781 (RIGHT +0.0113, 13/0/2 win; BG -0.0112, 15/0/0 win). Analytic exact matched-depth 1:1 MECR is -0.0005 vs. 0.7.0 (10/0/5 tie; hybrid -0.0027 win) and -0.0026 vs. Voronoi 5 µm (10/0/5 win; hybrid -0.0098, 14/0/1 win).*

*Null & invariance runs: 38/38 core runs completed; 0 false cells across all hard gates (40k–3.2M 2D/3D/prior, 1.6M Gaussian, 3x gradient, 6/6 noise halves, 400k dup/triplets, 20/20 on-tx, stain-free checker70/100 [prior fake-nuclei checker70/100 keep 1,000 cells], 6/6 zero-flip perm/det, 0 dropped PR #9 seam cells).*

*Stress & open-slide checks: mixed-region SF cell drop improves -58.5% to -20.4% (vs. real-only baseline: -63.1% to -44.7%); open 1.04M breast (6x AB/BA) cuts wall -0.448 s (11.61 to 11.06 s) and RSS -136.5 MB (2520.9 to 2388.6 MB).*

*Coordinate symmetry & float32 (worst ARI across 3 unseen reps, 0.7.0 to 0.10.0): prior rot90 0.9998 to 0.9983, mirror 0.9947 to 0.9624, float32 0.9949 to 0.9843; stain-free rot90 0.9885 to 0.9696, mirror 0.9569 to 0.9449, float32 0.8201 to 0.8617.*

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

### Development, synthetic, null, and runtime summary (0.7.0 vs. 0.10.0)

| Check | v0.7.0 | v0.10.0 | Notes |
|---|---:|---:|---|
| Breast 2-FOV ROI F1 | 0.6901 | 0.6910 | Assigned fraction 0.9600 |
| Ovary tiny multimodal F1 | 0.7304 | 0.7323 | SF majority-aligned cyto F1 0.4545 (+1.59 pp vs. 0.4386); strict 1:1 cyto F1 0.2978 to 0.2942 (all-tx 0.3659 to 0.3634) |
| Breast rep1 ROI F1 (exp) | 0.6892 | 0.6953 | Assigned fraction 0.7202 (+0.61 pp) |
| Pancreas ROI F1 | 0.6139 | 0.6103 | Assigned fraction 0.9129 |
| Brain ROI F1 (exp) | 0.6685 | 0.6725 | Assigned fraction 0.7249 (+0.40 pp) |
| S4 packed prior F1 | 0.9584 | 0.9582 | ARI 0.9570; bg recall 0.7219 |
| S4 packed stain-free bg recall | 0.7547 | 0.7538 | Macro F1 0.9665, ARI 0.9788 (60/60 cells) |
| S5 corrupted-prior ARI | 0.9546 | 0.9517 | Macro F1 0.9328 (0.9264 in 0.7.0) |
| S6 3D stacked F1 | 0.9893 | 0.9902 | ARI 0.9974, w_z 2.9368 |
| Low-depth 20-tx/cell cyto AF | 0.9512 | 0.9625 | 576/576 cells, W 2.9705 |
| Held-out 600-cell SF assigned | 0.9878 | 0.9884 | Two seeds: 0.9886, 0.9882 (579, 568 cells) |
| Held-out prior bg recall | 0.7632 | 0.7501 | Mean over 60/240/600-cell tissues (2 seeds each) |
| Tile-50 checkerboard SF fails | 1 | 1 | Out of 13 seeds (max 6 cells); tile-35 2/3 |
| Uniform nulls 40k-3.2M (prior) | 0 | 0 | 28/28 prior, 27/27 2D SF, 3/3 3D SF (40k–400k), 0/20 on-tx |
| 1.04M breast wall time (s) | 15.0865 | 14.5143 | 10x AB/BA 16t (-0.57 s; paired -0.53 s) |
| 1.04M breast peak RSS (MB) | 2217.05 | 2149.75 | VmHWM (-67.30 MB; AF 0.9279 vs. 0.9248) |

*(Memory note: 5,099 MB v0.3.1 below predates chunked k-NN. On 10x AB/BA 1M string-overlaps_nucleus parquet, `io.py` is unchanged: median RSS 593.72 to 607.58 MB [paired +7.12 MB, 95% CI [-4.75, +18.85] MB, noise within CI].)*

## Known issues (0.10.0)

- **Small prior F1 & background-recall dips:** Smooth KDE interpolation and reliability-blended `p_bg` slightly lower CosMx lung 12 (0.6557 to 0.6525), stain-4 mean (0.6624 to 0.6621), D4 (0.6139 to 0.6103), S5 ARI (0.9546 to 0.9517), S4 bg recall (0.7237 to 0.7219), and held-out prior bg recall (0.7632 to 0.7501).
- **Stain-free accuracy & purity:** Open-6 SF F1 rises 0.3456 to 0.3525 (5/6 up on ~350-cell 1-FOV CosMx crops; full-section 0.3341 to 0.3384, 3/6 up with all 3 CosMx down and baARI 0.5203 to 0.5151); raw MECR improves 0.0601 to 0.0586 (6/6 cleaner full-section), while outside-cell bg recall (0.4708 to 0.4589) and neg-ctrl unassigned (0.5100 to 0.4628) dip.
- **Inner-45% & drop-50% proxies:** Inner-45% F1 rises 5/6 (mean 0.7789 to 0.7837; inner-45%+drop50 lung 6 0.5104 to 0.5164). Drop-50% F1 dips on all 3 tissues (hlung 0.3222 to 0.3197, lung 6 0.2763 to 0.2648, lung 12 0.4981 to 0.4952); raw MECR falls on hlung/lung 6 and rises on lung 12.
- **4-way transcript decomposition (0.7.0 to 0.10.0):** Right rises on 5/6 open sections (lung 12 0.3860 to 0.3848) and miss falls 6/6, while wrong rises 5/6 and extra rises 5/6 (kidney cancer falls 0.0011 to 0.0010) from smooth KDE interpolation and reliability-blended `p_bg`.
- **Matched-depth purity (vs. 0.7.0):** Mean open-6 dMECR improves across all 6 comparators: cleaner than 0.3.1 (-0.00047 to -0.00048, 4/6), 3 µm (-0.00136 to -0.00153, 6/6), and 5 µm (-0.00360 to -0.00381, 6/6); still less pure than 0.2.0 (+0.00134 to +0.00111, 1/6), Baysor (+0.00215 to +0.00172, 1/6), and ProSeg (+0.01042 to +0.00963, 0/6).
- **Control probes:** On 283k breast, enrichment rises 3.59x to 3.70x (24/162, real unassigned 0.0400); hlung dips 2.22x to 1.83x.
- **Polarized kidney cells:** Healthy kidney F1 rises 0.6690 to 0.6815 and kidney cancer F1 rises 0.7862 to 0.7903, while all 6 healthy apical markers improve to 43.4%–53.0% unassigned (vs. 51.2%–66.2% in 0.7.0).
- **Prior-mode fake-nucleus & checker limits:** Prior-mode N3/N5 fake-nucleus share ticks up slightly (N3_checker50_r8_s31 0.5130 to 0.5193; N5_dup0.1_s51 0.1474 to 0.1482); tile-35 SF s31 moves 0.6410 to 0.6857 (1,643 to 1,720 cells), while tile-50 stays 1/13 (max 6) and tile-70/100 stay 0/6.
- **Enclosed pockets & float32:** Stain-free pocket noise cells rise (r30 31 to 38, r45 61 to 96); D1 float32 moves 0.6210 to 0.5995.
- **4x SF noise boxes (0/0/0 false calls):** Hlung drift improves 6.26% to 3.52%, while breast (2.10% to 3.67%) and ovary (3.56% to 5.90%) widen and tissue ARI dips (D1 0.6182 to 0.5855, hlung 0.4836 to 0.4664, ovary 0.4986 to 0.4914).
- **50/50 3x thinning & rising-depth null:** On unthinned halves, SF rises 3/3 (`ari_fg0` +6.8 to +9.2 pp) and prior hl/l6 rise (0.8816 to 0.9013), while prior D1 dips 0.9155 to 0.9149; on independent open lung thinned halves, prior dips 0.5899 to 0.5556 and SF dips 0.3154 to 0.2559. Rising-depth prior gaps move -0.81/-0.72 pp to -0.81/-0.98 pp.
- **Runtime, memory & M1 invariance:** On 10x AB/BA 1.04M breast (16t, prior mode), wall time improves 15.09 to 14.51 s (paired -0.53 s, 9/10 faster) and VmHWM drops 2217.05 to 2149.75 MB (-67.30 MB, 10/10 lower); open-6 SF wall sum moves 16.54 to 16.79 s. Live `test_m1` ARI rises 0.9873 to 0.9947 (0 false calls).
- **Unseen 15-dataset tradeoffs:** Prior neg-ctrl dips 0.2973 to 0.2864 (+0.1984 > Baysor) and RSS edges 1117.3 to 1133.4 MB; SF ties F1 (0.3489 to 0.3450) with lower baARI (0.5239 to 0.5111), neg-ctrl (0.4847 to 0.4568), wall (8.45 to 9.12 s), and 3x thinning (SF unthinned 0.4378 to 0.3894, thinned 0.1414 to 0.1072; prior 0.8616/0.5724 to 0.8519/0.5754).
- **Unseen symmetry & remaining open limits:** Worst unseen coordinate-symmetry ARI dips on 5/6 checks (prior rot90 0.9998 to 0.9983, mirror 0.9947 to 0.9624, f32 0.9949 to 0.9843; SF rot90 0.9885 to 0.9696, mirror 0.9569 to 0.9449; SF f32 rises 0.8201 to 0.8617). Non-zero-jitter duplicate collapse and same-type minority cell-size differences remain open.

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

*Historical version 0.3.0 figure; see the version 0.10.0 tables above for current numbers.*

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

*Historical version 0.3.0 figure; see the version 0.10.0 tables above for current numbers.*

### Null calibration and stress tests

- **Noise-only fields (0.3.0 baseline: 150 of 150 = 0 cells; 0.6.0 verified: 0/28 prior 40k–3.2M, 0/27 stain-free 40k–1.6M, and 0/20 transcript-centered 400k):** Plate 1 shows 148 of 148 — 20 standard and extended nulls (2D/3D Poisson, ramps, Gaussian/t₃ clouds, flat zones, checkerboards, 1× to 4× steps, sinusoidal stripes, 1.4M Poisson), 14 duplicate/re-detection nulls (including 10% same-gene duplicates at 400k transcripts across seeds 0, 1, 42: 0 vs 6,700–6,744 false cells in 0.2.0, and 10% random-label triplets: 0 vs 7,098), 23 depth-preserving, rising-depth, and square-lattice nulls, 1 wide 20,000-gene panel null, and 90 small-N runs — plus 2 tiled 1M-transcript Gaussian and disc nulls (150 total).
- **Synthetic accuracy and invariances (0.6.0):** On 60 packed mixed-shape cells, version 0.6.0 scores macro F1 0.9596 prior (ARI 0.9417, background recall 0.7777; 0.5.0: 0.9583 / 0.9150 / 0.8308) and 0.9704 stain-free (ARI 0.9766, background recall 0.8123, 60/60 exact cells). Corrupted-prior in-cell ARI is 0.9396 (0.5.0: 0.9286), 3D stacked ARI is 0.9972 (F1 0.9903, w_z 2.9368), and O(2) (9/9 breast, 8/8 drop50), gene-ID permutation, and 7.3× coordinate scaling all yield ARI 1.000000.
- **Adjacent noise and enclosed pockets (0.6.0 vs. 0.5.0):** Pure noise beside tissue assigns 0.0%–0.3% with nuclei (0–3 false cells; tissue ARI 0.900–0.971 vs 0.857–0.968 in 0.5.0) and 1.2%–6.1% without nuclei (6–31 false cells; tissue ARI 0.650–0.784). Enclosed noise pockets (radius 30–45) assign 0.7%–2.3% with nuclei (11–13 false cells; tissue ARI 0.899–0.903 vs 0.819–0.831) and 76.1%–77.6% without nuclei (25–64 false cells; tissue ARI 0.952–0.958).

## Known limitations

- **Cytoplasm F1, IoU, and MECR vs 5 µm Voronoi:** On all-cell cytoplasm F1, plain 5 µm expansion still ties or leads on most datasets (by 0.1–5.5 pp on the 4-tissue holdout and 2.8 pp median on the 5 sealed datasets). SEPTUM leads on membrane-only F1 on 5 of 6 development/regression and 3 of 3 holdout tissues, on IoU on 10 of 15 development/regression and 3 of 4 holdout tissues (lower on 4 of 15, tied on 1, and lower on sealed median 0.593 vs 0.673), and on hybrid rate on 14 of 15 development/regression and 4 of 4 holdout tissues (MECR is higher than 5 µm expansion on breast full, prostate ROI, and skin ROI).
- **Specificity vs ProSeg and unstained tissues:** On marker co-expression, ProSeg remains lower than SEPTUM on most tissues (at lower cytoplasm F1 and 3.0×–17× slower CPU runtime). On unstained Breast Rep1 and Mouse Brain, version 0.3.0 assigns fewer transcripts and has higher MECR/hybrid rate than 0.2.0 (see table above), and assigned UMI on the tiny 32k-row Visium HD patch drops from 36.0% to 19.8%.
- **Stain-free edge cases:** Supply nuclear priors whenever available. Without nuclei, real stained ROI cytoplasm F1 is 0.37–0.42 (up from 0.06–0.30 in 0.2.0), but adjacent noise beside tissue can over-split the tissue side (93–116 cells for 60 true, ARI 0.65–0.78), coarsely binned 2-unit grids recover 0–3/60 cells (13–34/60 in 0.2.0), sparse/dense CosMx can under-assign or over-split, and very dense synthetic cells (700–1,500 tx/cell) over-split (prior mode is 42–44/40, F1 0.98–0.99).
- **Small gene panels and editable fallback:** Very small panels (G = 5 or 10) trigger roughly 1/20 Poisson null seeds at under 2% assigned. With `SEPTUM_ALLOW_PURE_PYTHON=1` and a missing compiler, wheel builds succeed while editable (`pip install -e`) builds still expect the compiled extension.
- **Open constants:** Twenty-three open `CLIFF/HEURISTIC` rows under a 0.02 threshold (zero new vs. `main`; pre-existing `refresh_dom_p = 0.25` rose 0.0182 to 0.0212 on `s5_ari` to become #23; 26 with 3 derived multipliers; `SEAM_UNCLAIMED_FRAC = 0.5` not assessed on untiled C3). See [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md).

## Documentation

- [METHOD.md](METHOD.md) — Complete 1-to-1 mathematical specification and surviving-constants table.
- [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md) — Empirical 0.5×/2× constant-cliff perturbation audit.
- [CLAIM.md](CLAIM.md) — Input/output contracts, determinism guarantees, trusted base, and explicit non-claims.
- [CHANGELOG.md](CHANGELOG.md) — Release history.

## License and citation

Licensed under the [Apache-2.0](LICENSE) license. See [CITATION.cff](CITATION.cff) for citation metadata.
