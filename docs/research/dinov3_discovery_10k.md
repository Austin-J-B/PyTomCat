# Beyond color: colony holdouts and unnamed visual modes

161 analyzed cats from 15,762 gallery crops. Source: CatDatabase 2026-10-22T20:08:20Z; photo metadata through 2026-10-22T19:11:40Z.

Excluded profiles: [{'name': 'Bandit', 'reason': 'profile explicitly describes a raccoon'}]. Prior AUC uses the original trait report sample.

## Do trait scores survive a new colony?

Each fold trains on other colonies and compares positive/negative cats within the held-out colony. Ambiguous multi-colony test profiles are excluded. The combined AUC weights folds by comparable cat pairs; it is descriptive and has no confidence interval. Sparse folds can dominate.

| Trait | Previous cat-held-out AUC | Colony-held-out AUC | Colonies | Cat pairs |
|---|---:|---:|---:|---:|
| gray | 0.920 | 0.816 | 7 | 815 |
| white | 0.940 | 0.907 | 9 | 839 |
| black | 0.858 | 0.692 | 9 | 636 |
| brown | 0.882 | 0.820 | 8 | 665 |
| orange | 0.840 | 0.748 | 7 | 472 |
| gray_white | 0.912 | 0.906 | 5 | 630 |
| gray_black | 0.415 | 0.549 | 2 | 51 |
| gray_brown | 0.220 | 0.615 | 1 | 39 |
| gray_orange | 0.765 | 0.947 | 2 | 19 |
| white_black | 0.875 | 0.712 | 5 | 434 |
| white_brown | 0.789 | 0.631 | 5 | 255 |
| white_orange | 0.709 | 0.699 | 6 | 229 |
| black_brown | — | insufficient data | 0 | 0 |
| black_orange | 0.840 | 0.820 | 5 | 139 |
| brown_orange | 0.6485507246376812 | insufficient data | 0 | 0 |
| tabby | 0.926 | 0.873 | 10 | 276 |
| calico | 0.975 | 0.936 | 8 | 187 |
| tuxedo | 0.937 | 0.920 | 5 | 100 |
| colorpoint | — | insufficient data | 0 | 0 |
| green_eye_color | 0.564 | 0.400 | 1 | 5 |
| blue_eye_color | — | insufficient data | 0 | 0 |
| warm_eye_color | 0.466 | 0.200 | 1 | 5 |
| white_paws_or_socks | 0.983 | 1.000 | 3 | 53 |
| white_chest_or_belly | 0.988 | 1.000 | 3 | 49 |
| white_face_marking | 0.800 | 0.815 | 3 | 65 |
| tail_rings_or_stripes | — | insufficient data | 0 | 0 |
| long_coat | 0.901 | 1.000 | 2 | 5 |
| short_coat | 0.901 | 1.000 | 2 | 5 |
| fluffy_or_longhaired | 0.902 | 1.000 | 2 | 6 |
| striped_or_marbled_coat | 0.932 | 0.976 | 7 | 206 |
| solid_coat | 0.940 | 0.967 | 7 | 272 |
| white_markings | 0.984 | 1.000 | 4 | 114 |
| round_or_heavy_build | 0.5 | insufficient data | 0 | 0 |

## Unnamed visual structure

Removing the span of 10 existing concept directions leaves 77.1% of centered between-cat energy.

PCA finds remaining directions without new labels. Removing a linear span does not remove every trace of color or pattern. Modes may describe anatomy, pose, lighting, background, or identity. Names below are inspection examples, not newly discovered semantic labels.

| Mode | Residual variance | Between/within photo variance | Low examples | High examples |
|---|---:|---:|---|---|
| 1 | 5.1% | 5.52 | Ateixco, Nezhui, Jazzy, Fluff, Skipper | Lard, Pencil, Dingus, Mr Sir, Ginger |
| 2 | 4.2% | 5.49 | Piggy, Lionel, Charles, Tonalli, Citlali | Kacie, Kamahalan, Butter, Fluff, Kelley |
| 3 | 3.9% | 5.45 | Boots, Stinker, Nefarious, Faye, Tang | Enchilada, John Doe, Mr Sir, Atzi, Oreo 2 |
| 4 | 3.6% | 4.55 | Musketeer, Goose, Chachantic, Rubber, Friga | Mosheng, Cow Cat, Tumor, Ford F-150, Vincente |
| 5 | 3.3% | 5.07 | Dumpster, Teddy, Neyo, Laufey, Rubber | Chilton, Tlalli, Nickelwise, Aago, Beetle |
| 6 | 3.1% | 4.10 | Coatl, Citlali, Dingus, Toqual, Tenextic | Ed Sheeran, Eggs, Snickers, Tlacuilo, Snowball |
| 7 | 3.0% | 4.43 | Noir, Zee, Kamahalan, Charles, Ford F-150 | Alaska, Nyauri, Pencil 2, Melvin, Musketeer |
| 8 | 2.8% | 3.76 | Toothless, Toqual, Eden, Sinatra, BDubs | Twix, Red 40, Tepi, Alaska, Ariel |
| 9 | 2.7% | 3.79 | Ehecatl, Nefarious, Stop, Nyauri, Mr Stinky | Conan Gray, Bea, Robin, Scringle, Gorygreg |
| 10 | 2.5% | 3.49 | Microwave, Nezhui, Snowball, ARDRC, Melvin | Chachantic, Monsieur Stanky, Waffles, Piggy, Henry |
| 11 | 2.4% | 3.99 | Conan Gray, Scraggle, Peats, Eraser, Pachontic | Ariel, Ripe Banana, Tax Evasion, Monsieur Stanky, Stop |
| 12 | 2.3% | 4.08 | Hershey, Pencil 2, Henry, Simba, Creamsicle | Lard, Sinatra, Ernie, Larceny, Mr Stinky |

Ratios above 1 indicate greater variation between cat averages than within a cat's photos along that direction. PCA selected these directions on this same sample, so these ratios are descriptive, optimistic, and do not validate a new trait. Cats have equal weight; within-cat sample variance uses only cats with at least two photos. See JSON for source hashes, all folds and descriptions.
