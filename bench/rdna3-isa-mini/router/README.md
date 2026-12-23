# Mini 011 · Routeur Qwen4 FP16 sur le Radeon 780M

Le routeur reçoit 256 scores FP16 par token et retient huit experts. Les calculs de poids se font en FP32 comme chez Herbert, puis sont arrondis en FP16. Le tampon de sortie Herbert contient, par ligne, huit identifiants en ordre croissant, puis huit mots FP32 représentant ces poids déjà arrondis.

Les deux témoins sont les SPIR-V exacts du replay e11, pour 32 et 64 lanes. ACO les a recompilés sur mini, Radeon 780M gfx1103 avec Mesa RADV 25.0.7. Le profil haut8 emploie le chemin wave32. Les deux candidats HSA sont écrits en assembleur et chargent les mêmes scores depuis la RAM partagée.

## Temps GPU

Médianes de cinq passages, chacun avec quatre lancements de chauffe et dix-sept dispatchs mesurés. L’ordre des variantes tourne. Les lignes sont synthétiques, avec des scores ordinaires, des égalités, des valeurs négatives et des zéros signés. Le cas à un token est une ligne entièrement à zéro. Les mesures n’incluent ni projection du routeur, ni allocation et copie CPU, ni traitement des experts.

| Tokens | ASM scan, µs | ASM indirect, µs | Herbert wave32, µs | Herbert wave64, µs |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4,689 | 5,049 | 4,929 | 5,731 |
| 32 | 5,931 | 6,184 | 5,611 | 6,332 |
| 256 | 17,433 | 16,430 | 14,508 | 16,111 |
| 1 024 | 49,735 | 44,363 | 47,250 | 52,860 |

À 1 024 tokens, le candidat indirect est 1,067× plus rapide que Herbert wave32 dans la comparaison appariée, avec cinq passages sur cinq favorables. Herbert wave32 reste devant à 32 et 256 tokens. À un token, le scan précède Herbert wave32 de 0,24 µs sur un seul motif d’entrée. L’horodatage HSA et les requêtes Vulkan encadrent différemment le dispatch. On ne déduit pas de cet écart un gain de décode pour le moteur complet.

## Ce qui change dans l’assembleur

Herbert calcule le softmax des 256 scores en FP32, puis choisit les huit plus grandes probabilités. Le listing ACO wave32 contient huit instructions exponentielles vectorielles, une par tranche de 32 scores, et des réductions distinctes pour le maximum de probabilité puis le minimum d’identifiant sur chaque sélection.

L’assembleur ordonne les scores FP16 finis sous forme de clés entières. Les bits de poids fort classent le score, les huit bits de poids faible donnent la priorité à l’identifiant le plus bas. Les deux représentations de zéro reçoivent la même clé de score. Une seule réduction entière de maximum sélectionne le score et l’expert. Les exponentielles ne servent qu’aux poids des huit gagnants. Elles sont calculées par une instruction vectorielle dont seuls huit résultats contribuent à la normalisation.

Les deux candidats natifs font ce même calcul. Le premier compare le gagnant aux huit VGPR de candidats et efface sa clé. Le second récupère le gagnant, sélectionne sa lane via EXEC et utilise M0 pour instruire v_movreld_b32 d’effacer un seul VGPR. Cette modification ramène le corps de la sélection de **35 à 27 instructions par tour**. Avec le même lanceur HSA, le gain à 1 024 lignes est de **1,122×** en médiane appariée. À 1 et 32 lignes, le chemin indirect est plus lent. La lecture VGPR vers SGPR, le changement d’EXEC et la dépendance sur M0 sont des coûts possibles à faible occupation. Le banc ne mesure pas leurs latences isolées.

| Binaire | Taille du code | Registres vectoriels indiqués | Scratch / LDS |
| --- | ---: | --- | --- |
| ASM scan | 1 264 o | next_free_vgpr = 24 | 0 / 0 |
| ASM indirect | 1 204 o | next_free_vgpr = 24 | 0 / 0 |
| Herbert wave32 | 6 716 o | 64 alloués par ACO | 0 / 0 |
| Herbert wave64 | 5 792 o | 32 alloués par ACO | 0 / 0 |

Les compteurs de code natif décrivent le listing et son modèle de boucle fixe. Les chiffres ACO décrivent le binaire compilé. La borne next_free_vgpr du descripteur natif n’est pas une mesure de l’occupation réelle.

## La différence qui bloque un remplacement direct

Les 80 passages ordinaires ont été validés. Pour chacun des quatre nombres de lignes, les identifiants et les mots des poids sont identiques bit pour bit entre les deux candidats et les deux témoins. Le harnais vérifie aussi la stabilité du tampon entre passages, l’ordre des identifiants, le format FP16 des poids et la somme par ligne.

Le jeu de stress utilise uniquement des nombres FP16 finis. L’expert 255 vaut +120 et tous les autres sont proches de −120. Dans Herbert, leurs probabilités FP32 tombent à zéro et le départage retient les identifiants les plus bas. Le classement direct sur les logits retient d’autres experts pour sept places sur huit, sur chacune des 32 lignes. Les poids de ces experts valent zéro une fois arrondis. Ce cas distingue les contrats de sélection même si leurs contributions pondérées sont nulles. Il faut des logits réels du modèle et une caractérisation des égalités dues aux arrondis pour qualifier le candidat dans Herbert.

## Harnais et reproduction

Le harnais est spécifique au routeur. Il vérifie le contrat FP16, archive les 16 mots de sortie par token, calcule les rapports appariés et compare les sorties binaires. Le script de mesure utilise les vrais SPIR-V de Herbert. Le script Python refait l’analyse hors ligne et produit des empreintes des CSV, sorties, listings et SPIR-V.

[HTML et sources commentées](../mini-780m-011.html) · [Mesures](results.csv) · [Analyse générée](generated.md) · [Désassemblage ACO wave32](isa/herbert32.aco.log) · [Désassemblage ACO wave64](isa/herbert64.aco.log) · [Émetteur Herbert](https://github.com/xigh/herbert-vk-q4/blob/3ca9f99248375983529e1925c6ca7fe923e20676/src/vk/moe_kernels.rs)
