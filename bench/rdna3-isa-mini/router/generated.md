# Qwen4 routeur · sortie déterministe

## Médianes des temps GPU (µs)

| Lignes | asm-scan | asm-relative | herbert32 | herbert64 |
| --- | --- | --- | --- | --- |
| 1 | 4.689 | 5.049 | 4.929 | 5.731 |
| 32 | 5.931 | 6.184 | 5.611 | 6.332 |
| 256 | 17.433 | 16.430 | 14.508 | 16.111 |
| 1024 | 49.735 | 44.363 | 47.250 | 52.860 |

## Rapports appariés par passage

| Lignes | Avant | Après | Médiane avant/après | Min | Max | Passages favorables / 5 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | asm-scan | asm-relative | 0.929 | 0.921 | 0.942 | 0 |
| 1 | herbert32 | asm-relative | 0.976 | 0.968 | 0.976 | 0 |
| 1 | herbert64 | herbert32 | 1.171 | 1.163 | 1.172 | 5 |
| 32 | asm-scan | asm-relative | 0.959 | 0.948 | 0.962 | 0 |
| 32 | herbert32 | asm-relative | 0.903 | 0.897 | 0.909 | 0 |
| 32 | herbert64 | herbert32 | 1.128 | 1.128 | 1.137 | 5 |
| 256 | asm-scan | asm-relative | 1.059 | 0.801 | 1.097 | 4 |
| 256 | herbert32 | asm-relative | 0.885 | 0.667 | 0.901 | 0 |
| 256 | herbert64 | herbert32 | 1.110 | 1.107 | 1.110 | 5 |
| 1024 | asm-scan | asm-relative | 1.122 | 1.118 | 1.128 | 5 |
| 1024 | herbert32 | asm-relative | 1.067 | 1.063 | 1.069 | 5 |
| 1024 | herbert64 | herbert32 | 1.120 | 1.116 | 1.126 | 5 |

## Comparaison des sorties binaires

| Jeu | Lignes | Variante | Lignes avec IDs différents de Herbert32 | Mots différents | IDs différents de l’oracle sur logits |
| --- | --- | --- | --- | --- | --- |
| 0 | 1 | asm-scan | 0 | 0 | 0 |
| 0 | 1 | asm-relative | 0 | 0 | 0 |
| 0 | 1 | herbert32 | 0 | 0 | 0 |
| 0 | 1 | herbert64 | 0 | 0 | 0 |
| 0 | 32 | asm-scan | 0 | 0 | 0 |
| 0 | 32 | asm-relative | 0 | 0 | 0 |
| 0 | 32 | herbert32 | 0 | 0 | 0 |
| 0 | 32 | herbert64 | 0 | 0 | 0 |
| 0 | 256 | asm-scan | 0 | 0 | 0 |
| 0 | 256 | asm-relative | 0 | 0 | 0 |
| 0 | 256 | herbert32 | 0 | 0 | 0 |
| 0 | 256 | herbert64 | 0 | 0 | 0 |
| 0 | 1024 | asm-scan | 0 | 0 | 0 |
| 0 | 1024 | asm-relative | 0 | 0 | 0 |
| 0 | 1024 | herbert32 | 0 | 0 | 0 |
| 0 | 1024 | herbert64 | 0 | 0 | 0 |
| 1 | 32 | asm-scan | 32 | 224 | 0 |
| 1 | 32 | asm-relative | 32 | 224 | 0 |
| 1 | 32 | herbert32 | 0 | 0 | 224 |
| 1 | 32 | herbert64 | 0 | 0 | 224 |

## ASM natif et statistiques du compilateur Herbert

| Source | Instructions statiques | Instructions par tour de sélection | Instructions du chemin sur huit tours | Borne next_free_vgpr |
| --- | --- | --- | --- | --- |
| route-top8.s | 203 | 35 | 448 | 24 |
| route-top8-relative.s | 195 | 27 | 384 | 24 |

| Wave Herbert | Instructions | Code size | VGPRs | LDS size | Scratch size |
| --- | --- | --- | --- | --- | --- |
| 32 | 1224 | 6716 | 64 | 0 | 0 |
| 64 | 1090 | 5792 | 32 | 0 | 0 |

## Empreintes

- `2cf1116c08289f0f89f8ebdbf9ceda516e98e459dab9dc7abde5de24afae9b41` · results.csv
- `de1b8046ba89d6663c87cda42a816eefbf386958d497215c3d7e539df385cd3e` · asm-relative-1-0.bin
- `963ad020be6d2ec4503f4c9617e6c6a0dcc3c46740c2ef3e078c84bf4034926d` · asm-relative-1024-0.bin
- `f33cbafe3c28349a70c171a483d1d3955d3cecbb88e5c9be448f32f22ec761b0` · asm-relative-256-0.bin
- `b1f609d572f6ad64918a6869573b7de5fd7df54a6382328e94f800f7f3135f29` · asm-relative-32-0.bin
- `435f7d83c71acdf08fcda8632e3305200207ea87171960a855801ba87df4dac2` · asm-relative-32-1.bin
- `de1b8046ba89d6663c87cda42a816eefbf386958d497215c3d7e539df385cd3e` · asm-scan-1-0.bin
- `963ad020be6d2ec4503f4c9617e6c6a0dcc3c46740c2ef3e078c84bf4034926d` · asm-scan-1024-0.bin
- `f33cbafe3c28349a70c171a483d1d3955d3cecbb88e5c9be448f32f22ec761b0` · asm-scan-256-0.bin
- `b1f609d572f6ad64918a6869573b7de5fd7df54a6382328e94f800f7f3135f29` · asm-scan-32-0.bin
- `435f7d83c71acdf08fcda8632e3305200207ea87171960a855801ba87df4dac2` · asm-scan-32-1.bin
- `de1b8046ba89d6663c87cda42a816eefbf386958d497215c3d7e539df385cd3e` · herbert32-1-0.bin
- `963ad020be6d2ec4503f4c9617e6c6a0dcc3c46740c2ef3e078c84bf4034926d` · herbert32-1024-0.bin
- `f33cbafe3c28349a70c171a483d1d3955d3cecbb88e5c9be448f32f22ec761b0` · herbert32-256-0.bin
- `b1f609d572f6ad64918a6869573b7de5fd7df54a6382328e94f800f7f3135f29` · herbert32-32-0.bin
- `7142f186060f8f122bd33f3cb8aa4169f68140a161d2dd5303d8e447a34307b9` · herbert32-32-1.bin
- `de1b8046ba89d6663c87cda42a816eefbf386958d497215c3d7e539df385cd3e` · herbert64-1-0.bin
- `963ad020be6d2ec4503f4c9617e6c6a0dcc3c46740c2ef3e078c84bf4034926d` · herbert64-1024-0.bin
- `f33cbafe3c28349a70c171a483d1d3955d3cecbb88e5c9be448f32f22ec761b0` · herbert64-256-0.bin
- `b1f609d572f6ad64918a6869573b7de5fd7df54a6382328e94f800f7f3135f29` · herbert64-32-0.bin
- `7142f186060f8f122bd33f3cb8aa4169f68140a161d2dd5303d8e447a34307b9` · herbert64-32-1.bin
- `d713569ce785cdcb2de9ddc841a89494f936f52f6b19f8398e7d1eb3e5632161` · herbert32.aco.log
- `899b794bd3291c9240808ae7d5d297671f19e40d6eb38291fd2b8fe786bf69a3` · herbert64.aco.log
- `27dec64f00af316596caa380d07f3c10f64506389dead9fd635f2554f16442b2` · moe_route_qwen_sg_256_k8_sg32.spv
- `f2c6a52d1b1ff5112cd27ca99f24f39192f9a655fd8884b7b60b1c643544a3dd` · moe_route_qwen_sg_256_k8_sg64.spv
- `98a1ed90c37e61498868142a99280ed69df07efdec0130647350ec70055289f9` · route-top8-relative.s
- `e2ccc86eb8ba31e8f6305a997f915fee43373b437c429336153773813f6af774` · route-top8.s
