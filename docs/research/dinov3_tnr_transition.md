# Same-cat pre/post TNR comparison

Window: ±90 days; at least 3 photos on each side; same-day photos excluded. Eligible TNR cats: 18; matched distinct controls: 18.

Each control uses the same calendar date as its matched TNR cat. A shared recorded colony is preferred. Subtracting pre/post prototypes reduces static identity differences, but season, camera, pose and age can still change. Controls have a current No record, not a verified lifetime history.

| Cat | TNR event / control | Date | Before / after crops | Pre/post cosine |
|---|---|---|---:|---:|
| eden | TNR | 2025-08-25 | 32 / 63 | 0.977 |
| gorygreg | control | 2025-08-25 | 11 / 39 | 0.964 |
| faye | TNR | 2025-08-25 | 13 / 21 | 0.937 |
| cassie | control | 2025-08-25 | 8 / 15 | 0.930 |
| gregory | TNR | 2025-09-10 | 36 / 41 | 0.987 |
| bea | control | 2025-09-10 | 6 / 11 | 0.899 |
| rubber | TNR | 2025-09-10 | 33 / 33 | 0.953 |
| nezhui | control | 2025-09-10 | 9 / 148 | 0.933 |
| atzi | TNR | 2025-10-15 | 23 / 16 | 0.982 |
| mayatl | control | 2025-10-15 | 16 / 44 | 0.938 |
| ariel | TNR | 2025-11-19 | 112 / 150 | 0.985 |
| conan gray | control | 2025-11-19 | 44 / 45 | 0.975 |
| chilton | TNR | 2025-11-19 | 56 / 34 | 0.978 |
| itztli | control | 2025-11-19 | 23 / 24 | 0.977 |
| sinatra | TNR | 2025-11-19 | 27 / 119 | 0.940 |
| kamahalan | control | 2025-11-19 | 37 / 24 | 0.986 |
| vincente | TNR | 2025-11-19 | 83 / 24 | 0.958 |
| yumi | control | 2025-11-19 | 26 / 24 | 0.978 |
| bobbie | TNR | 2026-01-16 | 8 / 37 | 0.964 |
| mazatl | control | 2026-01-16 | 29 / 26 | 0.915 |
| tax evasion | TNR | 2026-01-16 | 5 / 3 | 0.847 |
| coatl | control | 2026-01-16 | 22 / 126 | 0.962 |
| tepi | TNR | 2026-01-16 | 8 / 16 | 0.905 |
| tlalli | control | 2026-01-16 | 31 / 14 | 0.985 |
| cipactli | TNR | 2026-02-16 | 7 / 34 | 0.929 |
| elision | control | 2026-02-16 | 8 / 37 | 0.936 |
| citlali | TNR | 2026-02-16 | 47 / 96 | 0.973 |
| red 40 | control | 2026-02-16 | 7 / 12 | 0.802 |
| harpy | TNR | 2026-03-10 | 17 / 10 | 0.967 |
| monsieur stanky | control | 2026-03-10 | 51 / 34 | 0.969 |
| hound | TNR | 2026-03-10 | 13 / 4 | 0.736 |
| charles | control | 2026-03-10 | 47 / 30 | 0.937 |
| itzel | TNR | 2026-03-10 | 100 / 256 | 0.995 |
| pachontic | control | 2026-03-10 | 8 / 10 | 0.816 |
| joji | TNR | 2026-03-10 | 26 / 11 | 0.980 |
| scringle | control | 2026-03-10 | 38 / 20 | 0.982 |

Evaluation: `{"split": "leave procedure calendar date out", "held_out_dates": 7, "cav_auc": 0.6296296296296297, "ridge_auc": 0.7469135802469136, "cav_treated_higher_than_matched_control_fraction": 0.6111111111111112, "ridge_treated_higher_than_matched_control_fraction": 0.7222222222222222}`

This experiment must not be interpreted as an ear-tip detection accuracy or causal effect of surgery. Its small matched sample is exploratory. All pairs sharing a procedure date are held out together, and each cat appears once.
