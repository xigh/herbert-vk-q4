# Routeur Qwen4 · comparaison causale de l’arbre

176 passages, sorties archivées identiques au témoin. Les deux contrôles de réservation VGPR ont le même SHA-256 de .text et des champs RSRC1 distincts.

## Médianes des temps GPU, en µs

| Tokens | relative | relative-pad48 | astra-tree | tree-unroll | tree-fixed | tree-compact | tree-compact-pad48 | tree-balanced |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 5.050 | 5.049 | 6.773 | 5.931 | 5.210 | 5.931 | 5.931 | 5.330 |
| 32 | 6.211 | 6.172 | 7.815 | 7.053 | 6.572 | 7.014 | 7.053 | 6.452 |
| 256 | 16.511 | 16.431 | 18.274 | 17.753 | 16.752 | 17.634 | 17.593 | 16.592 |
| 1024 | 44.325 | 44.366 | 49.013 | 47.849 | 45.124 | 47.851 | 47.851 | 45.082 |

## Rapports appariés par passage

Un rapport avant/après supérieur à 1 favorise la seconde variante.

| Tokens | Avant | Après | Médiane | Min | Max | Passages favorables / 5 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | relative | relative-pad48 | 1.000 | 0.984 | 1.016 | 3 |
| 1 | astra-tree | tree-unroll | 1.142 | 1.134 | 1.162 | 5 |
| 1 | tree-unroll | tree-fixed | 1.138 | 1.129 | 1.139 | 5 |
| 1 | tree-fixed | tree-balanced | 0.985 | 0.977 | 0.985 | 0 |
| 1 | tree-unroll | tree-compact-pad48 | 1.000 | 0.993 | 1.007 | 2 |
| 1 | tree-compact-pad48 | tree-compact | 1.000 | 0.980 | 1.013 | 3 |
| 1 | relative | tree-balanced | 0.947 | 0.933 | 0.962 | 0 |
| 32 | relative | relative-pad48 | 1.006 | 0.994 | 1.007 | 3 |
| 32 | astra-tree | tree-unroll | 1.108 | 1.102 | 1.114 | 5 |
| 32 | tree-unroll | tree-fixed | 1.073 | 1.067 | 1.080 | 5 |
| 32 | tree-fixed | tree-balanced | 1.019 | 1.012 | 1.025 | 5 |
| 32 | tree-unroll | tree-compact-pad48 | 1.000 | 0.994 | 1.011 | 2 |
| 32 | tree-compact-pad48 | tree-compact | 1.000 | 0.983 | 1.011 | 3 |
| 32 | relative | tree-balanced | 0.963 | 0.951 | 0.969 | 0 |
| 256 | relative | relative-pad48 | 1.005 | 0.995 | 1.017 | 4 |
| 256 | astra-tree | tree-unroll | 1.029 | 1.023 | 1.075 | 5 |
| 256 | tree-unroll | tree-fixed | 1.060 | 1.038 | 1.097 | 5 |
| 256 | tree-fixed | tree-balanced | 1.010 | 0.962 | 1.015 | 4 |
| 256 | tree-unroll | tree-compact-pad48 | 1.004 | 0.984 | 1.030 | 4 |
| 256 | tree-compact-pad48 | tree-compact | 0.995 | 0.991 | 1.009 | 1 |
| 256 | relative | tree-balanced | 0.995 | 0.983 | 0.998 | 0 |
| 1024 | relative | relative-pad48 | 1.000 | 0.998 | 1.005 | 2 |
| 1024 | astra-tree | tree-unroll | 1.024 | 1.019 | 1.025 | 5 |
| 1024 | tree-unroll | tree-fixed | 1.060 | 1.059 | 1.060 | 5 |
| 1024 | tree-fixed | tree-balanced | 1.002 | 0.999 | 1.004 | 4 |
| 1024 | tree-unroll | tree-compact-pad48 | 0.999 | 0.997 | 1.005 | 2 |
| 1024 | tree-compact-pad48 | tree-compact | 1.000 | 0.997 | 1.005 | 2 |
| 1024 | relative | tree-balanced | 0.984 | 0.981 | 0.987 | 0 |

