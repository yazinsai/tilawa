# madd-recall-v1 report

## Synthetic set summary and teacher edit fidelity

| subtype | pairs (prac/exam) | med orig ms | med target ms | med teacher-after ms | med ratio orig->after (tabii units) | teacher vowel flip |
|---|---|---|---|---|---|---|
| `lengthened:short_vowel` | 40 (20/20) | 120 | 300 | 280 | 0.45 -> 1.42 | 10/40 |
| `overheld:tabii_medial` | 30 (15/15) | 280 | 843 | 880 | 1.00 -> 3.73 | 0/30 |
| `shortened:aarid` | 30 (15/15) | 760 | 89 | 160 | 3.62 -> 0.80 | 1/30 |
| `shortened:lazim` | 15 (8/7) | 1560 | 192 | 280 | 8.33 -> 1.40 | 1/15 |
| `shortened:munfasil_dropped` | 30 (15/15) | 1280 | 108 | 140 | 4.67 -> 0.57 | 5/30 |
| `shortened:munfasil_qasr` | 30 (15/15) | 1000 | 213 | 200 | 4.79 -> 1.00 | 2/30 |
| `shortened:muttasil` | 40 (20/20) | 1440 | 215 | 240 | 5.83 -> 1.07 | 2/40 |
| `shortened:tabii_final` | 30 (15/15) | 360 | 100 | 160 | 1.54 -> 0.71 | 26/30 |
| `shortened:tabii_medial` | 34 (17/17) | 280 | 102 | 120 | 1.08 -> 0.56 | 8/34 |

## Synthetic long-context recall and precision (lite)

Whole-control false flags (13691 words): before `madd_natural` 3945 (288.15/1000w), after `madd_natural` 6 (0.44/1000w).

| subtype | N | before TP/N (Rec) | before FP (Prec) | after Meas | after TP/N (Rec) | after FP (Prec) | after ctl->err ratio (med) | after memErr |
|---|---|---|---|---|---|---|---|---|
| `lengthened:short_vowel` | 40 | 10/40 (25.0%) | 12 (45.5%) | 0/40 | 0/40 (0.0%) | 0 (n/a) | - -> - | 0 |
| `overheld:tabii_medial` | 30 | 20/30 (66.7%) | 5 (80.0%) | 28/30 | 0/30 (0.0%) | 0 (n/a) | 1.00 -> 3.20 | 0 |
| `shortened:aarid` | 30 | 10/30 (33.3%) | 2 (83.3%) | 29/30 | 0/30 (0.0%) | 0 (n/a) | 3.54 -> 0.83 | 0 |
| `shortened:lazim` | 15 | 13/15 (86.7%) | 9 (59.1%) | 14/15 | 4/15 (26.7%) | 0 (100.0%) | 7.45 -> 1.62 | 0 |
| `shortened:munfasil_dropped` | 30 | 25/30 (83.3%) | 17 (59.5%) | 25/30 | 0/30 (0.0%) | 0 (n/a) | 5.07 -> 1.00 | 0 |
| `shortened:munfasil_qasr` | 30 | 13/30 (43.3%) | 18 (41.9%) | 25/30 | 0/30 (0.0%) | 0 (n/a) | 5.83 -> 1.57 | 0 |
| `shortened:muttasil` | 40 | 28/40 (70.0%) | 24 (53.8%) | 39/40 | 28/40 (70.0%) | 0 (100.0%) | 5.77 -> 1.11 | 0 |
| `shortened:tabii_final` | 30 | 8/30 (26.7%) | 25 (24.2%) | 0/30 | 0/30 (0.0%) | 0 (n/a) | - -> - | 0 |
| `shortened:tabii_medial` | 34 | 16/34 (47.1%) | 3 (84.2%) | 30/34 | 0/34 (0.0%) | 0 (n/a) | 1.09 -> 0.61 | 0 |

### Practice vs Exam split (lite, after)

| subtype | practice TP/N (FP) | exam TP/N (FP) |
|---|---|---|
| `lengthened:short_vowel` | 0/20 (0) | 0/20 (0) |
| `overheld:tabii_medial` | 0/15 (0) | 0/15 (0) |
| `shortened:aarid` | 0/15 (0) | 0/15 (0) |
| `shortened:lazim` | 2/8 (0) | 2/7 (0) |
| `shortened:munfasil_dropped` | 0/15 (0) | 0/15 (0) |
| `shortened:munfasil_qasr` | 0/15 (0) | 0/15 (0) |
| `shortened:muttasil` | 13/20 (0) | 15/20 (0) |
| `shortened:tabii_final` | 0/15 (0) | 0/15 (0) |
| `shortened:tabii_medial` | 0/17 (0) | 0/17 (0) |

## Synthetic long-context recall and precision (full)

Whole-control false flags (13691 words): before `madd_natural` 3842 (280.62/1000w), after `madd_natural` 6 (0.44/1000w).

| subtype | N | before TP/N (Rec) | before FP (Prec) | after Meas | after TP/N (Rec) | after FP (Prec) | after ctl->err ratio (med) | after memErr |
|---|---|---|---|---|---|---|---|---|
| `lengthened:short_vowel` | 40 | 13/40 (32.5%) | 11 (54.2%) | 0/40 | 0/40 (0.0%) | 0 (n/a) | - -> - | 0 |
| `overheld:tabii_medial` | 30 | 22/30 (73.3%) | 6 (78.6%) | 29/30 | 0/30 (0.0%) | 0 (n/a) | 1.00 -> 3.09 | 0 |
| `shortened:aarid` | 30 | 10/30 (33.3%) | 2 (83.3%) | 29/30 | 0/30 (0.0%) | 0 (n/a) | 3.29 -> 0.86 | 0 |
| `shortened:lazim` | 15 | 12/15 (80.0%) | 8 (60.0%) | 14/15 | 3/15 (20.0%) | 0 (100.0%) | 7.64 -> 1.62 | 0 |
| `shortened:munfasil_dropped` | 30 | 27/30 (90.0%) | 14 (65.9%) | 24/30 | 0/30 (0.0%) | 0 (n/a) | 5.07 -> 0.96 | 0 |
| `shortened:munfasil_qasr` | 30 | 14/30 (46.7%) | 17 (45.2%) | 25/30 | 0/30 (0.0%) | 0 (n/a) | 5.80 -> 1.38 | 0 |
| `shortened:muttasil` | 40 | 29/40 (72.5%) | 22 (56.9%) | 39/40 | 23/40 (57.5%) | 0 (100.0%) | 5.93 -> 1.14 | 0 |
| `shortened:tabii_final` | 30 | 9/30 (30.0%) | 20 (31.0%) | 0/30 | 0/30 (0.0%) | 0 (n/a) | - -> - | 0 |
| `shortened:tabii_medial` | 34 | 19/34 (55.9%) | 5 (79.2%) | 31/34 | 0/34 (0.0%) | 0 (n/a) | 1.08 -> 0.63 | 0 |

### Practice vs Exam split (full, after)

| subtype | practice TP/N (FP) | exam TP/N (FP) |
|---|---|---|
| `lengthened:short_vowel` | 0/20 (0) | 0/20 (0) |
| `overheld:tabii_medial` | 0/15 (0) | 0/15 (0) |
| `shortened:aarid` | 0/15 (0) | 0/15 (0) |
| `shortened:lazim` | 2/8 (0) | 1/7 (0) |
| `shortened:munfasil_dropped` | 0/15 (0) | 0/15 (0) |
| `shortened:munfasil_qasr` | 0/15 (0) | 0/15 (0) |
| `shortened:muttasil` | 10/20 (0) | 13/20 (0) |
| `shortened:tabii_final` | 0/15 (0) | 0/15 (0) |
| `shortened:tabii_medial` | 0/17 (0) | 0/17 (0) |

## Real /help/v1 learner madd clips (lite)

### real_help_standalone

| id | split | subtype | dur s | before caught (ctl) | after meas | after ratio | after caught (ctl) | memErr |
|---|---|---|---|---|---|---|---|---|
| `real-help-Noneclip-1` | train | `real:help_muttasil` | 5.2 | 0 (1) | 0 | - | 0 (0) | 0 |
| `real-help-Noneclip-2` | train | `real:help_muttasil` | 16.6 | 1 (1) | 0 | - | 0 (0) | 0 |
| `real-help-Noneclip-3` | train | `real:help_muttasil` | 4.7 | 0 (1) | 0 | - | 0 (0) | 0 |
| `real-help-Noneclip-4` | train | `real:help_muttasil` | 6.6 | 1 (1) | 0 | - | 0 (0) | 0 |
| `real-help-Noneclip-5` | train | `real:help_lazim` | 12.3 | 1 (0) | 0 | - | 0 (0) | 0 |
| `real-help-Noneclip-6` | train | `real:help_lazim` | 10.2 | 0 (1) | 0 | - | 0 (0) | 0 |
| `real-help-Noneclip-7` | eval | `real:help_lazim` | 12.4 | 1 (1) | 0 | - | 0 (0) | 0 |

### real_help_warmed

| id | split | subtype | dur s | before caught (ctl) | after meas | after ratio | after caught (ctl) | memErr |
|---|---|---|---|---|---|---|---|---|
| `real-help-warm-clip-1` | train | `real:help_muttasil` | 42.5 | 0 (-) | 0 | - | 0 (-) | 0 |
| `real-help-warm-clip-3` | train | `real:help_muttasil` | 37.8 | 1 (-) | 1 | 1.00 | 1 (-) | 0 |
| `real-help-warm-clip-6` | train | `real:help_lazim` | 60.0 | 1 (-) | 1 | 0.80 | 1 (-) | 0 |
| `real-help-warm-clip-7` | eval | `real:help_lazim` | 97.1 | 1 (-) | 1 | 0.43 | 1 (-) | 0 |

## Real obadx/qdat_bench 5:109:8-15 (lite, N=159)

| site | human harakat | N | before flagged | after measured | after flagged |
|---|---|---|---|---|---|
| `qalo_alif_len` | 0 | 2 | 0 | 0 | 0 |
| `qalo_alif_len` | 1 | 1 | 0 | 0 | 0 |
| `qalo_alif_len` | 2 | 154 | 0 | 0 | 0 |
| `qalo_alif_len` | 3 | 2 | 0 | 0 | 0 |
| `qalo_waw_len` | 0 | 7 | 0 | 0 | 0 |
| `qalo_waw_len` | 1 | 3 | 0 | 0 | 0 |
| `qalo_waw_len` | 2 | 138 | 0 | 0 | 0 |
| `qalo_waw_len` | 3 | 11 | 0 | 0 | 0 |
| `laa_alif_len` | 2 | 155 | 0 | 0 | 0 |
| `laa_alif_len` | 3 | 4 | 0 | 0 | 0 |
| `separate_madd` | 2 | 39 | 0 | 0 | 0 |
| `separate_madd` | 3 | 17 | 0 | 0 | 0 |
| `separate_madd` | 4 | 89 | 0 | 0 | 0 |
| `separate_madd` | 5 | 8 | 0 | 0 | 0 |
| `separate_madd` | 6 | 6 | 0 | 0 | 0 |
| `allam_alif_len` | 2 | 158 | 1 | 0 | 0 |
| `allam_alif_len` | 3 | 1 | 1 | 0 | 0 |
| `madd_aared_len` | 0 | 1 | 0 | 0 | 0 |
| `madd_aared_len` | 2 | 74 | 1 | 0 | 0 |
| `madd_aared_len` | 3 | 1 | 0 | 0 | 0 |
| `madd_aared_len` | 4 | 80 | 0 | 0 | 0 |
| `madd_aared_len` | 5 | 1 | 0 | 0 | 0 |
| `madd_aared_len` | 6 | 2 | 2 | 0 | 0 |

## Real Mendeley Al-Ikhlas madd clips (lite)

| subtype | N | before err/ctl madd | after err/ctl madd | after err/ctl anyPron | after err memErr |
|---|---|---|---|---|---|
| `real:ikhlas_added_madd` | 4 | 1/2 | 0/0 | 0/0 | 0 |
| `real:ikhlas_madd_other` | 5 | 1/2 | 0/0 | 0/0 | 0 |

## Real /help/v1 learner madd clips (full)

### real_help_standalone

| id | split | subtype | dur s | before caught (ctl) | after meas | after ratio | after caught (ctl) | memErr |
|---|---|---|---|---|---|---|---|---|
| `real-help-Noneclip-1` | train | `real:help_muttasil` | 5.2 | 0 (1) | 0 | - | 0 (0) | 0 |
| `real-help-Noneclip-2` | train | `real:help_muttasil` | 16.6 | 1 (1) | 0 | - | 0 (0) | 0 |
| `real-help-Noneclip-3` | train | `real:help_muttasil` | 4.7 | 0 (1) | 0 | - | 0 (0) | 0 |
| `real-help-Noneclip-4` | train | `real:help_muttasil` | 6.6 | 1 (1) | 0 | - | 0 (0) | 0 |
| `real-help-Noneclip-5` | train | `real:help_lazim` | 12.3 | 0 (0) | 0 | - | 0 (0) | 0 |
| `real-help-Noneclip-6` | train | `real:help_lazim` | 10.2 | 0 (1) | 0 | - | 0 (0) | 0 |
| `real-help-Noneclip-7` | eval | `real:help_lazim` | 12.4 | 1 (1) | 0 | - | 0 (0) | 0 |

### real_help_warmed

| id | split | subtype | dur s | before caught (ctl) | after meas | after ratio | after caught (ctl) | memErr |
|---|---|---|---|---|---|---|---|---|
| `real-help-warm-clip-1` | train | `real:help_muttasil` | 42.5 | 0 (-) | 0 | - | 0 (-) | 0 |
| `real-help-warm-clip-3` | train | `real:help_muttasil` | 37.8 | 1 (-) | 1 | 1.20 | 1 (-) | 0 |
| `real-help-warm-clip-6` | train | `real:help_lazim` | 60.0 | 1 (-) | 1 | 0.89 | 1 (-) | 0 |
| `real-help-warm-clip-7` | eval | `real:help_lazim` | 97.1 | 1 (-) | 1 | 0.50 | 1 (-) | 0 |

## Real obadx/qdat_bench 5:109:8-15 (full, N=159)

| site | human harakat | N | before flagged | after measured | after flagged |
|---|---|---|---|---|---|
| `qalo_alif_len` | 0 | 2 | 0 | 0 | 0 |
| `qalo_alif_len` | 1 | 1 | 0 | 0 | 0 |
| `qalo_alif_len` | 2 | 154 | 0 | 0 | 0 |
| `qalo_alif_len` | 3 | 2 | 0 | 0 | 0 |
| `qalo_waw_len` | 0 | 7 | 0 | 0 | 0 |
| `qalo_waw_len` | 1 | 3 | 0 | 0 | 0 |
| `qalo_waw_len` | 2 | 138 | 0 | 0 | 0 |
| `qalo_waw_len` | 3 | 11 | 0 | 0 | 0 |
| `laa_alif_len` | 2 | 155 | 0 | 0 | 0 |
| `laa_alif_len` | 3 | 4 | 0 | 0 | 0 |
| `separate_madd` | 2 | 39 | 0 | 0 | 0 |
| `separate_madd` | 3 | 17 | 0 | 0 | 0 |
| `separate_madd` | 4 | 89 | 0 | 0 | 0 |
| `separate_madd` | 5 | 8 | 0 | 0 | 0 |
| `separate_madd` | 6 | 6 | 0 | 0 | 0 |
| `allam_alif_len` | 2 | 158 | 1 | 0 | 0 |
| `allam_alif_len` | 3 | 1 | 1 | 0 | 0 |
| `madd_aared_len` | 0 | 1 | 0 | 0 | 0 |
| `madd_aared_len` | 2 | 74 | 2 | 0 | 0 |
| `madd_aared_len` | 3 | 1 | 0 | 0 | 0 |
| `madd_aared_len` | 4 | 80 | 0 | 0 | 0 |
| `madd_aared_len` | 5 | 1 | 0 | 0 | 0 |
| `madd_aared_len` | 6 | 2 | 2 | 0 | 0 |

## Real Mendeley Al-Ikhlas madd clips (full)

| subtype | N | before err/ctl madd | after err/ctl madd | after err/ctl anyPron | after err memErr |
|---|---|---|---|---|---|
| `real:ikhlas_added_madd` | 4 | 1/2 | 0/0 | 0/0 | 0 |
| `real:ikhlas_madd_other` | 5 | 3/2 | 0/0 | 0/0 | 0 |

## Recoverability sweep on onset-span ratios (lite)

Clean pool: 4642 words (pron-ff-v1 studio)

| subtype | measured err | clean sites | AUC | threshold | recall (measured) | recall (all N) | clean FF | clean FF/1000w |
|---|---|---|---|---|---|---|---|---|
| shortened:muttasil | 39/40 | 90 | 0.968 | `< 1.00` | 20.5% (8/39) | 20.0% | 1 | 0.22 |
| shortened:muttasil | 39/40 | 90 | 0.968 | `< 1.25` | 69.2% (27/39) | 67.5% | 2 | 0.43 |
| shortened:muttasil | 39/40 | 90 | 0.968 | `< 1.50` | 87.2% (34/39) | 85.0% | 4 | 0.86 |
| shortened:muttasil | 39/40 | 90 | 0.968 | `< 1.75` | 92.3% (36/39) | 90.0% | 4 | 0.86 |
| shortened:muttasil | 39/40 | 90 | 0.968 | `< 2.00` | 94.9% (37/39) | 92.5% | 6 | 1.29 |
| shortened:lazim | 14/15 | 4 | 1.000 | `< 1.00` | 14.3% (2/14) | 13.3% | 0 | 0.00 |
| shortened:lazim | 14/15 | 4 | 1.000 | `< 1.25` | 28.6% (4/14) | 26.7% | 0 | 0.00 |
| shortened:lazim | 14/15 | 4 | 1.000 | `< 1.50` | 35.7% (5/14) | 33.3% | 0 | 0.00 |
| shortened:lazim | 14/15 | 4 | 1.000 | `< 2.00` | 64.3% (9/14) | 60.0% | 0 | 0.00 |
| shortened:lazim | 14/15 | 4 | 1.000 | `< 2.50` | 85.7% (12/14) | 80.0% | 0 | 0.00 |
| shortened:munfasil_dropped | 25/30 | 12 | 0.613 | `< 0.40` | 12.0% (3/25) | 10.0% | 0 | 0.00 |
| shortened:munfasil_dropped | 25/30 | 12 | 0.613 | `< 0.55` | 24.0% (6/25) | 20.0% | 0 | 0.00 |
| shortened:munfasil_dropped | 25/30 | 12 | 0.613 | `< 0.70` | 28.0% (7/25) | 23.3% | 4 | 0.86 |
| shortened:munfasil_dropped | 25/30 | 12 | 0.613 | `< 0.85` | 40.0% (10/25) | 33.3% | 6 | 1.29 |
| shortened:munfasil_dropped | 25/30 | 12 | 0.613 | `< 1.00` | 48.0% (12/25) | 40.0% | 6 | 1.29 |
| shortened:tabii_medial | 30/34 | 1063 | 0.841 | `< 0.35` | 6.7% (2/30) | 5.9% | 21 | 4.52 |
| shortened:tabii_medial | 30/34 | 1063 | 0.841 | `< 0.45` | 23.3% (7/30) | 20.6% | 51 | 10.99 |
| shortened:tabii_medial | 30/34 | 1063 | 0.841 | `< 0.55` | 36.7% (11/30) | 32.4% | 92 | 19.82 |
| shortened:tabii_medial | 30/34 | 1063 | 0.841 | `< 0.65` | 56.7% (17/30) | 50.0% | 152 | 32.74 |
| shortened:tabii_medial | 30/34 | 1063 | 0.841 | `< 0.75` | 76.7% (23/30) | 67.6% | 222 | 47.82 |
| overheld:tabii_medial | 28/30 | 1063 | 0.855 | `> 2.00` | 82.1% (23/28) | 76.7% | 81 | 17.45 |
| overheld:tabii_medial | 28/30 | 1063 | 0.855 | `> 2.50` | 78.6% (22/28) | 73.3% | 44 | 9.48 |
| overheld:tabii_medial | 28/30 | 1063 | 0.855 | `> 3.00` | 64.3% (18/28) | 60.0% | 32 | 6.89 |
| overheld:tabii_medial | 28/30 | 1063 | 0.855 | `> 3.50` | 39.3% (11/28) | 36.7% | 24 | 5.17 |
| shortened:aarid | 29/30 | 238 | 0.968 | `< 0.40` | 0.0% (0/29) | 0.0% | 0 | 0.00 |
| shortened:aarid | 29/30 | 238 | 0.968 | `< 0.55` | 6.9% (2/29) | 6.7% | 0 | 0.00 |
| shortened:aarid | 29/30 | 238 | 0.968 | `< 0.70` | 37.9% (11/29) | 36.7% | 0 | 0.00 |
| shortened:aarid | 29/30 | 238 | 0.968 | `< 0.85` | 55.2% (16/29) | 53.3% | 0 | 0.00 |
| shortened:aarid | 29/30 | 238 | 0.968 | `< 1.00` | 62.1% (18/29) | 60.0% | 2 | 0.43 |

## Recoverability sweep on onset-span ratios (full)

Clean pool: 4642 words (pron-ff-v1 studio)

| subtype | measured err | clean sites | AUC | threshold | recall (measured) | recall (all N) | clean FF | clean FF/1000w |
|---|---|---|---|---|---|---|---|---|
| shortened:muttasil | 39/40 | 88 | 0.955 | `< 1.00` | 20.5% (8/39) | 20.0% | 3 | 0.65 |
| shortened:muttasil | 39/40 | 88 | 0.955 | `< 1.25` | 59.0% (23/39) | 57.5% | 3 | 0.65 |
| shortened:muttasil | 39/40 | 88 | 0.955 | `< 1.50` | 76.9% (30/39) | 75.0% | 4 | 0.86 |
| shortened:muttasil | 39/40 | 88 | 0.955 | `< 1.75` | 89.7% (35/39) | 87.5% | 4 | 0.86 |
| shortened:muttasil | 39/40 | 88 | 0.955 | `< 2.00` | 94.9% (37/39) | 92.5% | 5 | 1.08 |
| shortened:lazim | 14/15 | 4 | 0.929 | `< 1.00` | 0.0% (0/14) | 0.0% | 0 | 0.00 |
| shortened:lazim | 14/15 | 4 | 0.929 | `< 1.25` | 21.4% (3/14) | 20.0% | 0 | 0.00 |
| shortened:lazim | 14/15 | 4 | 0.929 | `< 1.50` | 35.7% (5/14) | 33.3% | 0 | 0.00 |
| shortened:lazim | 14/15 | 4 | 0.929 | `< 2.00` | 57.1% (8/14) | 53.3% | 0 | 0.00 |
| shortened:lazim | 14/15 | 4 | 0.929 | `< 2.50` | 85.7% (12/14) | 80.0% | 0 | 0.00 |
| shortened:munfasil_dropped | 24/30 | 12 | 0.630 | `< 0.40` | 8.3% (2/24) | 6.7% | 0 | 0.00 |
| shortened:munfasil_dropped | 24/30 | 12 | 0.630 | `< 0.55` | 25.0% (6/24) | 20.0% | 1 | 0.22 |
| shortened:munfasil_dropped | 24/30 | 12 | 0.630 | `< 0.70` | 29.2% (7/24) | 23.3% | 4 | 0.86 |
| shortened:munfasil_dropped | 24/30 | 12 | 0.630 | `< 0.85` | 37.5% (9/24) | 30.0% | 6 | 1.29 |
| shortened:munfasil_dropped | 24/30 | 12 | 0.630 | `< 1.00` | 50.0% (12/24) | 40.0% | 6 | 1.29 |
| shortened:tabii_medial | 31/34 | 1067 | 0.835 | `< 0.35` | 9.7% (3/31) | 8.8% | 21 | 4.52 |
| shortened:tabii_medial | 31/34 | 1067 | 0.835 | `< 0.45` | 19.4% (6/31) | 17.6% | 53 | 11.42 |
| shortened:tabii_medial | 31/34 | 1067 | 0.835 | `< 0.55` | 29.0% (9/31) | 26.5% | 90 | 19.39 |
| shortened:tabii_medial | 31/34 | 1067 | 0.835 | `< 0.65` | 54.8% (17/31) | 50.0% | 155 | 33.39 |
| shortened:tabii_medial | 31/34 | 1067 | 0.835 | `< 0.75` | 77.4% (24/31) | 70.6% | 221 | 47.61 |
| overheld:tabii_medial | 29/30 | 1067 | 0.864 | `> 2.00` | 79.3% (23/29) | 76.7% | 84 | 18.10 |
| overheld:tabii_medial | 29/30 | 1067 | 0.864 | `> 2.50` | 75.9% (22/29) | 73.3% | 47 | 10.12 |
| overheld:tabii_medial | 29/30 | 1067 | 0.864 | `> 3.00` | 55.2% (16/29) | 53.3% | 31 | 6.68 |
| overheld:tabii_medial | 29/30 | 1067 | 0.864 | `> 3.50` | 31.0% (9/29) | 30.0% | 24 | 5.17 |
| shortened:aarid | 29/30 | 240 | 0.979 | `< 0.40` | 0.0% (0/29) | 0.0% | 0 | 0.00 |
| shortened:aarid | 29/30 | 240 | 0.979 | `< 0.55` | 13.8% (4/29) | 13.3% | 0 | 0.00 |
| shortened:aarid | 29/30 | 240 | 0.979 | `< 0.70` | 24.1% (7/29) | 23.3% | 0 | 0.00 |
| shortened:aarid | 29/30 | 240 | 0.979 | `< 0.85` | 48.3% (14/29) | 46.7% | 0 | 0.00 |
| shortened:aarid | 29/30 | 240 | 0.979 | `< 1.00` | 62.1% (18/29) | 60.0% | 2 | 0.43 |

