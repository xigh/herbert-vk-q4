# Dispersion · réplication équilibrée du routeur

288 passages validés. Chaque delta est avant moins après. Un delta positif favorise après.

| Tokens | Avant | Après | Delta médian µs | Min | Max | Positifs / 24 | Médiane par bloc de six µs |
| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| 32 | relative | relative-pad48 | +0.000 | -0.161 | +0.081 | 10 | -0.020, -0.040, -0.020, +0.040 |
| 32 | astra-tree | tree-unroll | +0.801 | +0.721 | +0.922 | 24 | +0.762, +0.822, +0.801, +0.762 |
| 32 | tree-unroll | tree-fixed | +0.480 | +0.400 | +0.600 | 24 | +0.441, +0.480, +0.481, +0.482 |
| 32 | tree-fixed | tree-balanced | +0.081 | -0.842 | +0.201 | 21 | +0.100, +0.101, +0.081, +0.100 |
| 32 | tree-balanced | relative | +0.280 | +0.200 | +1.243 | 24 | +0.321, +0.273, +0.260, +0.261 |
| 1024 | relative | relative-pad48 | -0.020 | -0.357 | +0.123 | 8 | -0.040, -0.019, -0.040, -0.020 |
| 1024 | astra-tree | tree-unroll | +1.043 | +0.719 | +1.285 | 24 | +0.939, +1.043, +1.062, +1.102 |
| 1024 | tree-unroll | tree-fixed | +2.768 | +2.363 | +2.970 | 24 | +2.788, +2.766, +2.825, +2.686 |
| 1024 | tree-fixed | tree-balanced | +0.020 | -0.318 | +0.241 | 13 | +0.101, +0.019, -0.021, +0.082 |
| 1024 | tree-balanced | relative | +0.820 | +0.481 | +1.041 | 24 | +0.780, +0.880, +0.742, +0.803 |
