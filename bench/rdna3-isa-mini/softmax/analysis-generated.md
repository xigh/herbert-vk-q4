# Softmax · sortie générée par le harnais

## Mesures validées

- Erreur absolue maximale · 1.24e-07
- Écart maximal de la somme à 1 · 1.98e-07

| Variante | Médiane µs | Min des médianes | Max des médianes |
| --- | --- | --- | --- |
| a32 | 10.421 | 10.380 | 10.501 |
| a32-dpp | 11.503 | 11.382 | 11.623 |
| a256 | 31.141 | 30.899 | 34.542 |
| a256-dpp | 30.660 | 30.539 | 30.860 |
| a256-ilp | 30.780 | 30.579 | 31.181 |
| aLDS | 95.469 | 95.381 | 95.662 |
| aLDS-dpp | 96.304 | 96.150 | 96.468 |
| aTree | 82.799 | 82.685 | 82.922 |
| aTree-dpp | 87.007 | 86.889 | 87.092 |
| v32-runtime | 6.613 | 6.613 | 6.613 |
| v32-const | 6.613 | 6.613 | 6.613 |
| v32-unrolled | 6.252 | 6.212 | 6.252 |
| v256-runtime | 43.883 | 43.402 | 83.919 |
| v256-const | 43.843 | 43.683 | 90.452 |
| v256-unrolled | 16.632 | 16.231 | 17.113 |
| vLDS-runtime | 54.784 | 54.704 | 61.958 |
| vLDS-const | 54.704 | 54.664 | 61.677 |
| vLDS-unrolled | 47.170 | 47.049 | 56.948 |

## Comparaisons par passage

Rapport = temps avant / temps après. Un rapport supérieur à 1 favorise la seconde variante.

| Avant | Après | Médiane | Min | Max | Passages favorables / 5 |
| --- | --- | --- | --- | --- | --- |
| a32 | a32-dpp | 0.907 | 0.900 | 0.916 | 0 |
| a256 | a256-dpp | 1.016 | 1.006 | 1.131 | 5 |
| aLDS | aLDS-dpp | 0.992 | 0.990 | 0.993 | 0 |
| aTree | aTree-dpp | 0.952 | 0.950 | 0.954 | 0 |
| a256 | a256-ilp | 1.018 | 0.996 | 1.122 | 4 |
| aLDS | aTree | 1.153 | 1.152 | 1.155 | 5 |
| v32-runtime | v32-unrolled | 1.058 | 1.058 | 1.065 | 5 |
| v256-runtime | v256-const | 1.005 | 0.485 | 1.914 | 3 |
| v256-const | v256-unrolled | 2.629 | 2.553 | 5.545 | 5 |
| vLDS-runtime | vLDS-unrolled | 1.163 | 0.962 | 1.314 | 3 |
| v32-runtime | a32 | 0.635 | 0.630 | 0.637 | 0 |
| v256-runtime | a256 | 1.412 | 1.273 | 2.695 | 5 |
| v256-unrolled | a256 | 0.525 | 0.482 | 0.554 | 0 |
| vLDS-runtime | aTree | 0.663 | 0.660 | 0.747 | 0 |

## Instructions statiques, assemblage RDNA 3

| Kernel | Instructions | Lectures globales | Stores globaux | Permutes DS | Lectures LDS | Stores LDS | DPP | Barrières | Branches conditionnelles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| softmax-256-256-dpp | 82 | 1 | 1 | 0 | 16 | 2 | 8 | 2 | 0 |
| softmax-256-256-tree-dpp | 84 | 1 | 1 | 6 | 2 | 2 | 8 | 2 | 0 |
| softmax-256-256-tree | 122 | 1 | 1 | 16 | 2 | 2 | 0 | 2 | 0 |
| softmax-256-256 | 120 | 1 | 1 | 10 | 16 | 2 | 0 | 2 | 0 |
| softmax-256-32-dpp | 86 | 8 | 8 | 0 | 0 | 0 | 8 | 0 | 0 |
| softmax-256-32-ilp | 124 | 8 | 8 | 10 | 0 | 0 | 0 | 0 | 0 |
| softmax-256-32 | 124 | 8 | 8 | 10 | 0 | 0 | 0 | 0 | 0 |
| softmax-32-32-dpp | 30 | 1 | 1 | 0 | 0 | 0 | 8 | 0 | 0 |
| softmax-32-32 | 68 | 1 | 1 | 10 | 0 | 0 | 0 | 0 | 0 |

- softmax-256-32 · instructions intercalées entre sub/mul et mul/exp : [(0, 0)]
- softmax-256-32-ilp · instructions intercalées entre sub/mul et mul/exp : [(7, 7)]

## Code machine Vulkan, désassemblé par RADV

| Shader | Instructions ACO | Lectures globales | Stores globaux | Permutes DS | Lectures LDS | Stores LDS | DPP | Barrières | Branches conditionnelles | VGPR alloués | LDS octets | Scratch octets | VOPD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vulkan-256-256-const | 157 | 1 | 1 | 0 | 12 | 6 | 8 | 5 | 6 | 64 | 1536 | 0 | 6 |
| vulkan-256-256-runtime | 157 | 1 | 1 | 0 | 12 | 6 | 8 | 5 | 6 | 64 | 1536 | 0 | 6 |
| vulkan-256-256-unrolled | 131 | 1 | 1 | 0 | 12 | 6 | 8 | 5 | 4 | 64 | 1536 | 0 | 0 |
| vulkan-256-32-const | 180 | 1 | 1 | 0 | 0 | 0 | 8 | 0 | 7 | 64 | 0 | 0 | 3 |
| vulkan-256-32-runtime | 180 | 1 | 1 | 0 | 0 | 0 | 8 | 0 | 7 | 64 | 0 | 0 | 3 |
| vulkan-256-32-unrolled | 110 | 8 | 8 | 0 | 0 | 0 | 8 | 0 | 0 | 64 | 0 | 0 | 9 |
| vulkan-32-32-const | 81 | 1 | 1 | 0 | 0 | 0 | 8 | 0 | 3 | 64 | 0 | 0 | 4 |
| vulkan-32-32-runtime | 81 | 1 | 1 | 0 | 0 | 0 | 8 | 0 | 3 | 64 | 0 | 0 | 4 |
| vulkan-32-32-unrolled | 53 | 1 | 1 | 0 | 0 | 0 | 8 | 0 | 0 | 64 | 0 | 0 | 0 |

## Empreintes des entrées

- `1679b8c5e21d4fe1fa2ef2843753e6939364500aafe008917493ff4f4b7e3f81` · analysis.csv
- `0715f6ab655d5f46e7018418c570807ca049e019a584b25981b6e6b60e303c25` · softmax-256-256-dpp.s
- `bc0fd75dbfba746d0b124ad749bcdb2d0c718109634724092c5126de004a4e75` · softmax-256-256-tree-dpp.s
- `822506c6addcdde73dc7d683ec5b0ee59aee20833536c9fe6fc71b1edbfce7dc` · softmax-256-256-tree.s
- `1ba1de0e31c3ca962e8ceb3ead7fef8fa3c37124e5382143e6602a34f2aea1ca` · softmax-256-256.s
- `e62662588c30059d9466fd5455b8940192327d43ec789194aa9fb5a0c4e39f5f` · softmax-256-32-dpp.s
- `fa4126dd73e3d7b7def3d2bc364f5541ebb6339e493a55225f40b45507c11220` · softmax-256-32-ilp.s
- `30e17ed8676a2e5b08f79424da1b98ed8525e3f351cd7bf00e04eb3519378b59` · softmax-256-32.s
- `b4607993c6e0aa6ef3312a90baa426b9c04cfdf3b040fba4bf01fd8d1acc4dc0` · softmax-32-32-dpp.s
- `414fbd56a4fd31e582ec92e91f48f964a57b965fbaf8c8c4cd7d7a8825c31f53` · softmax-32-32.s
- `7929dc4b627e5cb913715d0bdedb133ea0a1a0b8a4f05503c94413c049b6c5ec` · vulkan-256-256-const.aco.log
- `7a62fcb371de616fff6b1a7d9132c7fdd5c48384668567cc66c9e6b5652818dc` · vulkan-256-256-runtime.aco.log
- `b69abe0c97bb6ec6e426adecc500163ed51e97fc430d7855f04ecf18ed4360a4` · vulkan-256-256-unrolled.aco.log
- `eb232bd0d398697a3f6a9175eae7b485dd62bdfcf4170523f0b0a7b17f82ca0a` · vulkan-256-32-const.aco.log
- `65dadc18dfaad0b8e7081b1af2669f89e9c2c2985c182733d541a059b465cfe5` · vulkan-256-32-runtime.aco.log
- `0273fd218e2f4da8cbff3ec50ba32e62c51b1aae55b9f26ba984da47849b8637` · vulkan-256-32-unrolled.aco.log
- `caf6813d78d1b13c0cf58eda1ddbb9ade6141acfe31407aa884092276947e091` · vulkan-32-32-const.aco.log
- `44c1ad8c3db7815af92d1d9130c801ad336397230554fa435baf4d825e178e80` · vulkan-32-32-runtime.aco.log
- `4c4b90b35456c3b7e885cb0440ef797964d678069420ac00b4706d1ec188924c` · vulkan-32-32-unrolled.aco.log
