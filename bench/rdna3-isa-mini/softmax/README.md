# Softmax FP32 sur le Radeon 780M de mini

Chaque work-group calcule le softmax stable d’une ligne FP32 dans un buffer Vulkan déjà rempli et accessible au GPU. Chaque ligne calcule le maximum, puis les exponentielles après soustraction du maximum, puis la somme et la normalisation. Les 1 024 lignes sont indépendantes.

## Variantes

| Variante | Work-items | Wave | Stockage et réduction |
| --- | --- | --- | --- |
| w32-reread | 32 | 32 | Relit les logits dans le buffer pour le maximum, la somme et l’écriture. |
| w32-private | 32 | 32 | Garde les logits puis les exponentielles dans un tableau privé par invocation. |
| w64-private | 64 | 64 | Même stratégie privée avec une wave64. |
| wg256-reread | 256 | 32 | Relit les logits. La LDS sert uniquement à fusionner les réductions partielles de huit waves. |
| wg256-lds | 256 | 32 | Huit waves. Stocke également la ligne en LDS, d’abord les logits puis les exponentielles. |
| wg256-wave64-lds | 256 | 64 | Même stratégie LDS avec quatre waves64. |

## Temps GPU par dispatch, en µs

| Colonnes | w32-reread | w32-private | w64-private | wg256-reread | wg256-lds | wg256-wave64-lds |
| --- | --- | --- | --- | --- | --- | --- |
| 17 | 7.01 | 6.73 | 6.85 | 47.73 | 45.49 | 27.69 |
| 32 | 7.01 | 6.73 | 6.81 | 47.69 | 45.45 | 27.69 |
| 64 | 9.26 | 7.61 | 6.93 | 48.13 | 45.89 | 29.05 |
| 127 | 19.68 | 15.71 | 11.18 | 60.55 | 51.70 | 31.62 |
| 256 | 52.74 | 44.36 | 32.54 | 68.33 | 55.71 | 32.50 |
| 1024 | 220.50 | 243.34 | 152.01 | 236.17 | 143.35 | 109.89 |
| 4096 | 1113.44 | 1516.72 | 1170.98 | 824.45 | 560.66 | 561.63 |

Radeon 780M gfx1103 de mini, Mesa RADV 25.0.7, Linux 7.3.4+deb13-amd64. Chaque point est la médiane de trois médianes de 17 dispatchs mesurés après quatre dispatchs de chauffe. Un dispatch traite 1 024 lignes. L’ordre des variantes est tournant. Les timestamps GPU encadrent chaque dispatch. La compilation, l’allocation, le remplissage CPU et la référence CPU sont hors mesure. Les buffers sont réutilisés, donc la campagne ne représente pas un démarrage à froid.

Toutes les 126 exécutions satisfont la référence CPU FP64, y compris les lignes constantes et les logits de grande amplitude. Erreur absolue maximale sur un élément de 1,71 × 10⁻⁷. Écart maximal de la somme d’une ligne à 1 de 2,24 × 10⁻⁷. Les seuils de validation sont respectivement 2 × 10⁻⁶ et 5 × 10⁻⁶.

## Résultats

- Sur 17 et 32 colonnes, une wave32 avec tableau privé est la plus rapide dans cette série, autour de 6,73 µs par dispatch. À 64 et 127, une wave64 privée prend l’avantage.
- À 256 colonnes, les médianes de wave64 privée et de LDS avec waves64 sont proches, à 32,54 et 32,50 µs. Les mesures ne départagent pas ces deux choix. À taille de groupe et largeur de wave identiques, le staging LDS wave32 passe de 68,33 à 55,71 µs face à la relecture.
- À 1 024 colonnes, la variante LDS wave64 obtient 109,89 µs. À 4 096, les variantes LDS wave32 et wave64 sont proches, à 560,67 et 561,63 µs. Avec huit waves32, garder les données en LDS passe de 824,45 à 560,67 µs face à la relecture, soit environ 1,47×.
- Le rapport ACO de la wave32 privée à 4 096 indique 16 384 octets de scratch. À 256 et 1 024, il indique zéro scratch. La variante privée change donc de stockage selon la taille. La variante LDS à 4 096 indique une allocation de 16 896 octets.

## Compteurs matériels

- Les PMU du contrôleur mémoire amd_umc sont exposées par Linux. perf stat -a a effectivement lu umc_cas_cmd.rd. C’est une mesure système agrégée, qui inclut d’autres demandeurs que le GPU. Elle n’est pas attribuable à notre dispatch et n’entre pas dans le tableau.
- VK_KHR_performance_query est absent sur cette installation. Le code Mesa 25.0.7 limite cette extension à GFX10.3, tandis que le 780M est GFX11. Cela décrit la décision du pilote pour cet accès Vulkan.
- RADV possède un second chemin, la capture RGP avec SQTT et SPM. Après redémarrage, la capture courte du softmax LDS (64 lignes de 256 colonnes, un dispatch en wave32) a été rapatriée et décodée. Elle contient une trace SQTT et un bloc SPM avec 344 échantillons, 96 séries 16 bits et un intervalle encodé de 4 096. Les séries se répartissent entre TCP (24), SQ_WGP (48), GL1C (16) et GL2C (8). 88 séries contiennent au moins une valeur non nulle. Ces séries couvrent la fenêtre de capture, qui inclut la mise en route et l’arrêt de la trace.
- RADV_DEBUG=shaderstats fournit des statistiques statiques ACO, dont VGPR, LDS et scratch. Ces chiffres décrivent le code compilé. Les timestamps de la campagne donnent la durée GPU. Les deux sources répondent à des questions différentes.

## Capture RGP vérifiée

[Échantillons SPM bruts](wg256-lds-256-spm.csv)

Le CSV conserve les timestamps bruts et identifie chaque série par bloc, instance et événement. La capture utilise le shader Vulkan de Mini 008.

```sh
# Dans measure.c, régler rows = 64, samples = 1 et warmup = 0.
cc -O2 -Wall -Wextra -Werror measure.c -lvulkan -lm -o measure-rgp
glslc -O --target-env=vulkan1.3 -DWIDTH=256 -DSUBGROUP=32 -DSTRATEGY=2 -DCAPACITY=256 softmax.comp -o wg256-lds-256.spv
MESA_VK_TRACE=rgp MESA_VK_TRACE_PER_SUBMIT=1 RADV_THREAD_TRACE_CACHE_COUNTERS=true ./measure-rgp 256 wg256-lds-256.spv 32
```

## Reproduction

Depuis le HTML, copier ou télécharger softmax.comp, measure.c et campaign.sh dans un même dossier sur mini, puis lancer bash campaign.sh > results.csv. Il faut glslc, un compilateur C et les bibliothèques de développement Vulkan. Pour les statistiques d’une variante compilée, lancer MESA_SHADER_CACHE_DISABLE=true RADV_DEBUG=shaderstats ./measure 256 w32-private-256.spv 32. Le dernier argument fixe la largeur de wave.

[Rapport HTML et listings intégrés](../mini-780m-008.html) · [Temps et erreurs par passage](results.csv) · [Statistiques ACO](shader-stats.csv)

- [Filtre des compteurs dans Mesa 25.0.7](https://github.com/chaotic-cx/mesa-mirror/blob/mesa-25.0.7/src/amd/vulkan/radv_physical_device.c#L55-L62)
- [Chemin SQTT/SPM de RADV 25.0.7](https://github.com/chaotic-cx/mesa-mirror/blob/mesa-25.0.7/src/amd/vulkan/radv_sqtt.c#L543-L561)
- [Variables de capture Mesa 25.0.7](https://github.com/chaotic-cx/mesa-mirror/blob/mesa-25.0.7/docs/envvars.rst)
