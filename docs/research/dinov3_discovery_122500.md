# Beyond color: colony holdouts and unnamed visual modes

155 analyzed cats from 14,704 gallery crops. Source: CatDatabase 2026-10-22T20:08:20Z; photo metadata through 2026-10-22T19:11:40Z.

Excluded profiles: [{'name': 'Bandit', 'reason': 'profile explicitly describes a raccoon'}]. Prior AUC uses the original trait report sample.

## Do trait scores survive a new colony?

Each fold trains on other colonies and compares positive/negative cats within the held-out colony. Ambiguous multi-colony test profiles are excluded. The combined AUC weights folds by comparable cat pairs; it is descriptive and has no confidence interval. Sparse folds can dominate.

| Trait | Previous cat-held-out AUC | Colony-held-out AUC | Colonies | Cat pairs |
|---|---:|---:|---:|---:|
| gray | 0.926 | 0.824 | 6 | 773 |
| white | 0.928 | 0.891 | 8 | 787 |
| black | 0.846 | 0.648 | 9 | 594 |
| brown | 0.892 | 0.824 | 8 | 637 |
| orange | 0.854 | 0.761 | 7 | 452 |
| gray_white | 0.911 | 0.908 | 5 | 612 |
| gray_black | 0.414 | 0.562 | 2 | 48 |
| gray_brown | 0.223 | 0.595 | 1 | 37 |
| gray_orange | 0.752 | 0.944 | 2 | 18 |
| white_black | 0.824 | 0.625 | 5 | 395 |
| white_brown | 0.795 | 0.638 | 5 | 243 |
| white_orange | 0.750 | 0.687 | 6 | 214 |
| black_brown | — | insufficient data | 0 | 0 |
| black_orange | 0.845 | 0.824 | 5 | 136 |
| brown_orange | 0.6522556390977443 | insufficient data | 0 | 0 |
| tabby | 0.921 | 0.885 | 10 | 270 |
| calico | 0.973 | 0.945 | 8 | 183 |
| tuxedo | 0.840 | 0.908 | 5 | 98 |
| colorpoint | — | insufficient data | 0 | 0 |
| green_eye_color | 0.564 | 0.400 | 1 | 5 |
| blue_eye_color | — | insufficient data | 0 | 0 |
| warm_eye_color | 0.466 | 0.400 | 1 | 5 |
| white_paws_or_socks | 0.978 | 1.000 | 3 | 53 |
| white_chest_or_belly | 0.991 | 0.980 | 3 | 49 |
| white_face_marking | 0.805 | 0.785 | 3 | 65 |
| tail_rings_or_stripes | — | insufficient data | 0 | 0 |
| long_coat | 0.890 | 1.000 | 2 | 5 |
| short_coat | 0.890 | 1.000 | 2 | 5 |
| fluffy_or_longhaired | 0.895 | 1.000 | 2 | 6 |
| striped_or_marbled_coat | 0.962 | 0.975 | 7 | 201 |
| solid_coat | 0.975 | 0.974 | 7 | 267 |
| white_markings | 0.975 | 1.000 | 4 | 114 |
| round_or_heavy_build | 0.53125 | insufficient data | 0 | 0 |

## Unnamed visual structure

Removing the span of 10 existing concept directions leaves 77.0% of centered between-cat energy.

PCA finds remaining directions without new labels. Removing a linear span does not remove every trace of color or pattern. Modes may describe anatomy, pose, lighting, background, or identity. Names below are inspection examples, not newly discovered semantic labels.

| Mode | Residual variance | Between/within photo variance | Low examples | High examples |
|---|---:|---:|---|---|
| 1 | 5.2% | 5.26 | Ateixco, Jazzy, Nezhui, Itztli, BDubs | Lard, Dingus, Mr Sir, Pencil, Ginger |
| 2 | 4.1% | 5.47 | Piggy, Tonalli, Lionel, Citlali, Charles | Kacie, Butter, Kamahalan, Aago, Temiquini |
| 3 | 3.9% | 5.71 | Boots, Gordon, Henry, Stinker, Nefarious | Enchilada, John Doe, Mr Sir, Atzi, Eraser |
| 4 | 3.6% | 4.69 | Musketeer, Rubber, Friga, Goose, Itzel | Ford F-150, Mosheng, Petal, Cow Cat, Tumor |
| 5 | 3.4% | 5.52 | Vincente, Neyo, Dumpster, Teddy, Laufey | Chilton, Nickelwise, Tlalli, Aago, Angel |
| 6 | 3.1% | 4.54 | Nyauri, Cow Cat, Cassie, Alaska, Mosheng | Ed Sheeran, Charles, Zee, John Doe, Toothless |
| 7 | 2.9% | 3.73 | Toqual, Mango, Waffles, Ehecatl, Ahua | Twix, Scringle, Tepi, Bea, Nickelwise |
| 8 | 2.8% | 4.81 | Toothless, BDubs, Sinatra, Nickelwise, Musketeer | Noir, Freya, Tepi, Boots, Nefarious |
| 9 | 2.7% | 4.22 | Conan Gray, Citlali, Elision, Zee, Radar | Barbie, Chachantic, Eggs, Zelda, Voidling |
| 10 | 2.5% | 3.88 | Gorygreg, Monsieur Stanky, Stinker, Chachantic, Callie | Microwave, Melvin, Nezhui, Scraggle, Snickers |
| 11 | 2.5% | 4.51 | Rubber, Ariel, Ripe Banana, Enchilada, Nezhui | Conan Gray, Mr Stinky, Pachontic, Nyauri, Peats |
| 12 | 2.3% | 3.76 | Hershey, Leaflet, Chilton, Henry, Stinker | Cassie, Lard, Gregory, Nefarious, Temiquini |

Ratios above 1 indicate greater variation between cat averages than within a cat's photos along that direction. PCA selected these directions on this same sample, so these ratios are descriptive, optimistic, and do not validate a new trait. Cats have equal weight; within-cat sample variance uses only cats with at least two photos. See JSON for source hashes, all folds and descriptions.
