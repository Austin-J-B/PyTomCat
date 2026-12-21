# Mapping cat traits in DINOv3 embeddings

**Production snapshot:** active gallery R7.0.3, CatDatabase export at 2026-10-22 20:08 UTC, and photo metadata through 2026-10-22 19:11 UTC. The production Modal encoder reported R6.
**Scope:** offline trait analysis. The identity encoder, active gallery, and bot responses were not changed.

## What I ran

I used the latest gallery and CatDatabase available from the production host, then compared them with the latest production photo log. The photo log contained 1,134 described-cat crops missing from the active gallery: 1,053 for cats already represented and 81 for cats missing from the gallery. I embedded these crops with the production R6 Modal service, using the same crop padding and preprocessing as the gallery updater.

The active gallery's normal minimum crop area is 122,500 pixels. Only 66 of the new crops passed that rule. For a separate sensitivity run, I lowered the floor to 10,000 pixels: 1,124 crops were usable, adding 39 cat classes and bringing the analysis gallery to 15,762 photos across 163 cats. CatDatabase descriptions matched 162 of those cats; the unmatched class is Meatball. Eight crops were smaller than 10,000 pixels, and two source photos were unavailable.

The production photo archive and active gallery were read only. The expanded galleries and reports are research artifacts under the ignored `cache/trait_poc/` directory. The full two-cutoff dimension map and compact validation table are checked in here:

- [All 512 coordinate correlations for 29 traits](dinov3_trait_dimension_map.csv)
- [Trait validation metrics at both crop cutoffs](dinov3_trait_validation.csv)
- [10,000-pixel expanded run report](../../cache/trait_poc/results_expanded_10k/report.md)
- [122,500-pixel expanded run report](../../cache/trait_poc/results_expanded_122500/report.md)
- [Expanded trait report with coat, pattern, and marking cues, 10,000-pixel crops](../../cache/trait_poc/results_traits_min4_10k/report.md)
- [Expanded trait report with coat, pattern, and marking cues, 122,500-pixel crops](../../cache/trait_poc/results_traits_min4_122500/report.md)
- [Per-cat held-out scores for the expanded run](../../cache/trait_poc/results_expanded_10k/out_of_fold_scores.csv)

The CatDatabase has 176 description rows. Compared with the earlier gallery-only analysis, this run expands coverage from 123 described cats to 162 and increases the analyzed gallery from 14,638 to 15,762 photos. The lower crop cutoff is deliberately separate from the normal gallery rule; its results show whether the map survives when more, smaller crops are included.

## Results that repeat across crop cutoffs

Each value below is evaluated by leaving a whole cat out. The CAV is fitted without that cat, then ranks the held-out cat. ROC-AUC 0.5 is chance; higher is better. Photo-median AUC applies the same held-out direction to individual gallery crops, takes each cat's median score, and evaluates cats equally.

| Trait from description | Positive cats (normal / lower cutoff) | CAV AUC (normal / lower cutoff) | Photo-median AUC (normal / lower cutoff) | 512-axis adjusted p (normal / lower cutoff) |
|---|---:|---:|---:|---:|
| Gray | 54 / 55 | 0.926 / 0.920 | 0.919 / 0.915 | 0.001 / 0.001 |
| White | 58 / 61 | 0.928 / 0.940 | 0.913 / 0.931 | 0.004 / 0.005 |
| Black | 39 / 40 | 0.846 / 0.858 | 0.837 / 0.848 | 0.001 / 0.001 |
| Brown | 36 / 36 | 0.892 / 0.882 | 0.874 / 0.867 | 0.004 / 0.004 |
| Orange | 32 / 34 | 0.854 / 0.840 | 0.847 / 0.828 | 0.001 / 0.001 |
| Gray and white | 27 / 27 | 0.911 / 0.912 | 0.908 / 0.907 | 0.001 / 0.001 |
| Tabby | 65 / 66 | 0.921 / 0.926 | 0.917 / 0.920 | 0.007 / 0.004 |
| Calico / tortie | 16 / 16 | 0.973 / 0.975 | 0.976 / 0.974 | 0.001 / 0.001 |

The CAV AUC intervals are cat-level bootstrap intervals, not photo-level intervals. They are in the validation CSV and per-run reports. These broad signals persist when the crop floor changes, which is a good sign for a proof of concept. Labels still come from profile text, so high AUC does not make them ground truth.

### Coordinate associations

For each cat, I average and normalize its image embeddings to make one prototype. The table shows the most correlated coordinates that recur among the strongest coordinates at both crop cutoffs. Each pair is `r at 122,500 px / r at 10,000 px`.

| Trait | Repeatable coordinates |
|---|---|
| Gray | d193 −0.402 / −0.407; d300 +0.401 / +0.420; d405 +0.387 / +0.366 |
| White | d234 +0.379 / +0.366; d351 +0.369 / +0.377; d112 +0.365 / +0.365 |
| Black | d417 +0.479 / +0.483; d353 −0.345 / −0.361; d107 −0.319 / −0.322 |
| Brown | d447 −0.394 / −0.372; d222 −0.388 / −0.372; d353 +0.387 / +0.378 |
| Orange | d301 +0.462 / +0.449; d214 +0.442 / +0.422; d483 −0.426 / −0.412 |
| Gray and white | d234 +0.462 / +0.459; d354 −0.380 / −0.375; d300 +0.360 / +0.364 |
| Tabby | d131 −0.462 / −0.468; d388 −0.462 / −0.452; d249 −0.447 / −0.443 |
| Calico / tortie | d301 +0.584 / +0.585; d250 +0.541 / +0.547; d428 +0.464 / +0.452 |

These are correlations with weak text-derived labels, not named “cat feature neurons.” The same d234 appears for white and gray-and-white; d301 appears for orange and calico/tortie. That overlap is expected when traits co-occur, and it shows why a single coordinate should not be treated as a pure visual concept. The CAV uses a direction across all 512 coordinates and is a better trait score than any one axis.

The full map has one row per trait and coordinate for every trait evaluable in the expanded analysis. `r_at_122500px` and `r_at_10000px` give the two correlations. The permutation p-value is trait-level, not per coordinate: for each trait it tests the largest absolute correlation among all 512 coordinates, using 1,000 permutations to account for scanning the axes. This expanded map includes low-count exploratory traits described below.

### Coat traits beyond color

For more specific visual descriptions, I expanded the text rules to separate coat length, striped or marbled patterns, solid coats, and white markings by body region. This run allows four positive and four negative cats so it can include short-coat descriptions; the default analysis threshold remains eight. Results with only a few positive cats are exploratory, even when the AUC is high.

| Trait | Positive / negative cats (normal / lower crop cutoff) | CAV AUC (normal / lower cutoff) | Photo-median AUC (normal / lower cutoff) | Repeatable coordinate |
|---|---:|---:|---:|---|
| Long coat vs short coat | 13 / 7; 13 / 7 | 0.890 / 0.901 | 0.912 / 0.934 | d97 +0.815 / +0.819 for long coat |
| Striped or marbled coat | 70 / 17; 71 / 19 | 0.962 / 0.932 | 0.960 / 0.929 | d8 +0.530 / +0.470 |
| Solid coat | 17 / 93; 18 / 95 | 0.975 / 0.940 | 0.971 / 0.932 | d8 −0.472 / −0.451 |
| White paws or socks | 12 / 15; 12 / 15 | 0.978 / 0.983 | 0.978 / 0.978 | d446 +0.761 / +0.760 |
| White chest or belly | 15 / 15; 16 / 15 | 0.991 / 0.988 | 0.987 / 0.983 | d78 +0.739 / +0.765 |
| White markings on any named body region | 32 / 15; 33 / 15 | 0.975 / 0.984 | 0.973 / 0.972 | d78 +0.565 / +0.582 |

The clearest new non-color signal is coat pattern. d8 moves in opposite directions for descriptions that say “striped/tabby/marbled” and “solid.” Coat length also has a repeatable direction at d97, but it is based on only 13 cats described as long-coated and 7 described as short-coated. White socks/paws and white chest/belly have consistent crop-level rankings under both size cutoffs. For those region-specific labels, the weak negative examples are descriptions that explicitly name another paw/chest color or call the coat solid and non-white.

The seven explicit short-coat descriptions belong to Bruno, Faye, Gordon, Keaton, Tlalli, Voidling, and Piggy. That small group is why the high coat-length AUC is promising but not ready for definitive descriptions.

The model did not reliably separate body shape: “round or heavy” scored near chance (AUC 0.531 / 0.500) with only four explicit slim-build examples. White face markings had weaker, non-significant coordinate scans (AUC 0.805 / 0.800; adjusted p 0.274 / 0.267). Eye colors also remained weak. Tail rings/stripes and tail length are too rarely mentioned in the descriptions to validate.

### Microwave and Dumpster

Both descriptions explicitly say gray and white. With each cat left out while fitting the probe, Microwave's crop-median gray-and-white margin was **+0.405** (10th–90th percentile across its crops: **−0.032 to +0.951**). Dumpster's median was **+1.566** (**+0.900 to +2.389**). Their prototype margins were +0.559 and +1.925 respectively. The margins are standardized distances from the probe boundary, not probabilities or amounts of gray/white fur. Dumpster's logged crops show more consistent evidence under this probe; Microwave has a wider spread.

## Other extracted descriptions

The later [Luna visual-dimension experiment](dinov3_visual_dimensions.md) adds photo-level descriptions and 22 attempted visual features across 159 cats, including facial and patch-layout directions beyond these original profile-derived labels.

I also added color combinations, green/blue/warm eye color, white face markings, tail rings or stripes, colorpoint, and fluffy coat. Some are too sparse to evaluate. The lower four-cat threshold was used only for the expanded exploratory report and its CSVs. The main color table above retains the default eight-cat minimum.

Some combinations have early but weaker evidence. Gray-orange had only 8 positive cats (AUC 0.752 / 0.765). White-orange had 10 / 11 positives (0.750 / 0.709), and its lower-cutoff AUC interval includes chance. Tuxedo had 8 / 9 positives (0.840 / 0.937), while its adjusted axis p-value changed from 0.071 to 0.021 with the crop cutoff. White-black was more consistent (18 / 19 positives; AUC 0.824 / 0.875), but these combinations still have less coverage than the single-color traits. Warm eye color was at chance (0.466). Treat all of these as exploratory. The full reports include all trait counts, confidence intervals, and skipped categories.

## Method and how it fits established work

1. **Keep DINOv3 frozen.** Average each cat's normalized image embeddings into one prototype. This gives cats equal weight even when their photo counts differ by hundreds.
2. **Extract weak labels from existing descriptions.** A named trait is positive. For coat colors, another named color is a weak negative; for patterns and coat length, a named alternative is needed. Omitted traits remain unknown. The parser does not label every crop from an individual cat description as if the feature were visible in every photo.
3. **Fit a simple concept activation vector (CAV-style direction).** Subtract the mean negative cat prototype from the mean positive prototype. In leave-one-cat-out evaluation, fit the direction without the held-out cat, then score its prototype and crops.
4. **Compare with a 5-nearest-neighbor baseline.** Transfer labels among cat prototypes by cosine similarity. This trains no classifier.
5. **Scan individual coordinates separately.** Correlate each of the 512 prototype coordinates with the weak label and use a max-statistic permutation test across all dimensions. These coordinate results are clues; the combined CAV direction is the more useful concept score.

This is related to **TCAV**, which represents a concept as a direction in activation space. This proof of concept tests held-out trait ranking, but does not calculate TCAV's directional derivative of an identity score. [TCAV paper](https://arxiv.org/abs/1711.11279)

Other common methods answer different questions. **Network dissection** checks whether internal units align with labeled concepts, but needs labeled image regions. **Grad-CAM and occlusion** show where evidence comes from; for this identity model, an eventual occlusion check could measure how hiding face markings or tail patterns changes candidate cosine scores. **Concept bottleneck models** predict named traits as part of the decision path, but depend on reliable attribute labels. The current sidecar leaves identity ranking untouched. [Network Dissection](https://arxiv.org/abs/1704.05796), [Grad-CAM](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html), [Concept Bottleneck Models](https://proceedings.mlr.press/v119/koh20a.html)

DINOv3 supplies the visual representation, but does not give its coordinates natural-language meanings by itself. [DINOv3 paper](https://arxiv.org/abs/2508.10104)

## Implementation and limits

- [`scripts/embed_missing_trait_crops.py`](../../scripts/embed_missing_trait_crops.py) builds a separate expanded gallery from new production crop metadata using the configured Modal backend. It never edits the active gallery.
- [`scripts/embedding_trait_poc.py`](../../scripts/embedding_trait_poc.py) evaluates description-derived traits and writes held-out scores, reports, and a compact probe artifact.
- [`tomcat/vision/trait_probes.py`](../../tomcat/vision/trait_probes.py) loads a probe artifact and scores a 512-dimensional embedding with signed standardized margins. The helper is not wired into bot responses, and its scores are not probabilities.
- Description text can be incomplete or mention a color for a marking, eye, or small body region. Labels are noisy, especially when an unmentioned color is treated as absent. Cat-held-out evaluation does not test a new camera, season, or location.
- The results do not show which pixels caused an identity match. Before generating user-facing descriptions, the trait sidecar needs validation on future photos and calibrated per-trait thresholds with an abstain option.

The current implementation is an offline proof of concept. It adds no manual labels and makes no production behavior change.

## Further development: colony audits, unnamed dimensions, and prose previews

Production was checked again during this extension. The CatDatabase SHA-256 still matches the snapshot above (`f5d024a5fc10dbd90aa02d5fd43d24c4734aa3ce757819781c9b0c65ee987a4d`), and production's R7.0.3 gallery SHA-256 is `41777f2c88cdf22c9df810df438251fd0a79211006c29805ed7c19d79562d2c5`. The expanded offline galleries retain their own hashes. No new manual annotations were needed.

### Can the signal transfer between colonies?

The new analysis trains on other colony locations and evaluates positive/negative cat pairs within a withheld colony. This is harder than withholding one cat and helps expose location shortcuts. Multi-location profiles overlapping the test colony are excluded from training. These are exploratory, pair-weighted AUCs without confidence intervals; small numbers of comparable pairs limit what they establish.

| Trait | Normal crop floor AUC | Lower crop floor AUC | Comparable cat pairs, normal / lower |
|---|---:|---:|---:|
| Striped / marbled coat | 0.975 | 0.976 | 201 / 206 |
| Solid coat | 0.974 | 0.967 | 267 / 272 |
| White paws / socks | 1.000 | 1.000 | 53 / 53 |
| White chest / belly | 0.980 | 1.000 | 49 / 49 |
| Long coat | 1.000 | 1.000 | 5 / 5 |

The long-coat result has only five pairs across two colonies; it is not strong new evidence despite its perfect ranking. Body build still lacks enough explicit alternatives. This pipeline now covers visual appearance only; personality notes are excluded.

See [normal-crop report](dinov3_discovery_122500.md), [lower-crop report](dinov3_discovery_10k.md), and [combined colony audit CSV](dinov3_colony_validation.csv). The corresponding [normal-crop JSON](dinov3_discovery_122500.json) and [lower-crop JSON](dinov3_discovery_10k.json) preserve every fold, source hash, example description, and crop reference.

### Discovering structure without more labels

The new script removes the linear span of ten existing appearance concept directions, then runs PCA on the remaining cat prototypes. About 77% of centered between-cat embedding energy remains in the lower-crop analysis. This is a geometric measurement, not a claim that 77% represents unknown visual traits. PCA produces twelve inspectable directions, each with five example cats at either end and representative crop references. Removing the known span does not remove every nonlinear trace of color or pattern.

For example, the first residual direction groups Ateixco, Nezhui, Jazzy, Fluff, and Skipper at one end and Lard, Pencil, Dingus, Mr Sir, and Ginger at the other. This is an inspection lead, not a named new attribute. Pose, lighting, background, anatomy, and identity can all contribute. Between/within variance ratios are descriptive because the directions were selected on this same sample. The script saves `unnamed_modes.npz` so future embeddings can be projected onto the same map.

Data cleanup discovered a non-cat profile: Bandit's description explicitly says raccoon. This extension excludes Bandit from its cat analysis and records the exclusion. Earlier trait reports retain their original sample. Future age analysis also needs photo dates: a profile saying “kitten” cannot label every later photo as a kitten.

### Executable description and comparison previews

`tomcat/vision/trait_probes.py` now includes:

- `describe_trait_hypothesis`: drafts cautious phrases for explicitly allowed traits, prevents opposite coat-length/pattern phrases, and abstains if nothing exceeds the display cutoff. The cutoff is a heuristic, not a calibrated confidence guarantee.
- `compare_trait_evidence`: reports query/candidate/alternative concept margins and the local change in cosine advantage when the query moves along a concept direction. This is an embedding sensitivity, not a pixel explanation or causal attribution. Correlated concept sensitivities must not be summed.

`scripts/preview_trait_explanation.py` runs both helpers on a gallery crop. It excludes the query from that cat's comparison prototype, but the trait probes may have seen the cat during training. The examples are demonstrations, not held-out accuracy estimates. One Dumpster crop produced: “Visual cues suggest white fur, a white chest or belly, gray fur, a striped or marbled coat.” These previews have not been connected to Discord responses.

```powershell
python scripts/embedding_trait_discovery.py --gallery cache/trait_poc/expanded/R7.0.3_cat_DINOv3_gallery_expanded_10k.npz --descriptions cache/trait_poc/production_CatDatabase.csv --probes cache/trait_poc/results_traits_min4_10k/trait_probes.npz --report cache/trait_poc/results_traits_min4_10k/report.json --output-dir cache/trait_poc/discovery_10k
python scripts/preview_trait_explanation.py --gallery cache/trait_poc/expanded/R7.0.3_cat_DINOv3_gallery_expanded_10k.npz --probes cache/trait_poc/results_traits_min4_10k/trait_probes.npz --cat Dumpster --alternative Microwave --output cache/trait_poc/discovery_10k/dumpster_vs_microwave.json
```

Both crop-floor analyses completed. A numerical finite-difference check confirmed the comparison helper's normalized cosine derivative; checks also covered abstention and rejection of zero/nonfinite embeddings. Production data and bot behavior were not modified.
