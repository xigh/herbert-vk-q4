# Mini 009 · Softmax en assembleur RDNA 3

Quatre kernels RDNA 3 écrits à la main pour gfx1103 et chargés via HSA. Chaque work-group calcule une ligne FP32 par softmax stable. Une wave seule garde les logits puis les exponentielles dans ses VGPR. Les variantes à huit waves utilisent 64 octets de LDS pour deux tableaux de huit résultats partiels.

## Temps par dispatch

| Colonnes | Chemin | Stratégie | Médiane (µs) | Plage des médianes (µs) |
| --- | --- | --- | --- | --- |
| 32 | HSA assembleur | Une wave32, une valeur par lane | 10.46 | 10.42 à 10.54 |
| 32 | Vulkan | Une wave32, tableau privé | 6.61 | 6.61 à 6.61 |
| 256 | HSA assembleur | Une wave32, huit VGPR de données par lane | 30.86 | 30.66 à 30.98 |
| 256 | Vulkan | Une wave32, tableau privé | 44.04 | 43.56 à 86.08 |
| 256 | HSA assembleur | Huit waves32, huit lectures LDS par fusion | 95.46 | 95.38 à 99.27 |
| 256 | HSA assembleur | Huit waves32, une lecture LDS par lane et fusion en arbre | 82.83 | 82.67 à 83.00 |
| 256 | Vulkan | Huit waves32, stockage de la ligne en LDS | 54.74 | 54.74 à 54.86 |

Radeon 780M de mini. Chaque dispatch traite 1 024 lignes préremplies en mémoire partagée. Cinq passages par variante, en ordre tournant, avec quatre dispatchs de chauffe et dix-sept dispatchs mesurés par passage. Le tableau donne la médiane des cinq médianes. HSA mesure le début et la fin d’exécution du dispatch avec hsa_amd_profiling_get_dispatch_time. Vulkan utilise ses requêtes de timestamps autour du dispatch. Les comparaisons entre variantes HSA partagent le même horodatage. Entre HSA et Vulkan, les frontières du temps mesuré et les allocations diffèrent. Aucune capture RGP pendant la mesure.

Les 35 passages ont passé la comparaison à la référence FP64. L’erreur absolue maximale sur un élément est de 1,24 × 10⁻⁷ et l’écart maximal de la somme d’une ligne à 1 est de 1,98 × 10⁻⁷.

## Comparaison

- À 32 colonnes, le témoin Vulkan est plus rapide dans cette série, à 6,61 µs contre 10,46 µs pour HSA assembleur.
- À 256 colonnes et à une wave32, la variante assembleur termine en 30,86 µs contre 44,04 µs pour le témoin Vulkan, soit un rapport de 1,43×. Le code natif fixe explicitement huit mots de données par lane et déroule les chargements. La série Vulkan comprend un passage à 86,08 µs.
- La fusion LDS en arbre descend à 82,84 µs contre 95,46 µs avec huit lectures de résultats partiels, soit environ 13 % de temps gagné dans le même lanceur HSA. Cette variante utilise une lecture LDS par lane et trois échanges DS dans la wave pour chaque fusion inter-wave.
- Le témoin Vulkan à huit waves termine en 54,74 µs, devant les deux stratégies LDS assembleur. Le Vulkan du témoin fusionne les résultats via une invocation et stocke aussi la ligne en LDS. Les variantes natives ne stockent en LDS que les partiels, puis répètent leur fusion dans chaque wave. Ce résultat compare des stratégies complètes.

## Reproduction

Les listings intégrés sont les sources exactes de la campagne. Les télécharger dans un même dossier, puis lancer HSA_SYSROOT=/chemin/vers/sys/usr bash compare.sh > native-results.csv. Le répertoire HSA contient les paquets Debian extraits libhsa-runtime64-1, libhsa-runtime-dev et libhsakmt1. Le témoin nécessite glslc et les bibliothèques de développement Vulkan.

[Sources et rapport HTML](../mini-780m-009.html) · [Mesures brutes](native-results.csv) · [Campagne Vulkan initiale](README.md)
