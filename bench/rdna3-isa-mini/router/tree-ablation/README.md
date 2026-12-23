# Mini 013 · Pourquoi l’arbre du routeur est plus lent

À 1 024 tokens sur le Radeon 780M, la variante Astra prend **49,01 µs**. Dérouler sa remontée donne **47,85 µs**. La variante avec des chemins à registres fixes et un aiguillage équilibré descend à **45,08 µs**, contre **44,33 µs** pour le témoin indirect sans arbre. Le coût récupéré vient surtout de la manière de parcourir l’arbre en registres, plutôt que de la taille de réservation des VGPR sur cet essai.

| Variante | Modification contrôlée | 32 tokens, µs | 1 024 tokens, µs |
| --- | --- | ---: | ---: |
| relative | Témoin indirect, sans arbre | 6,211 | 44,325 |
| relative-pad48 | Même machine code, réservation VGPR augmentée | 6,172 | 44,366 |
| astra-tree | Arbre avec boucle de remontée et indexation M0 | 7,815 | 49,013 |
| tree-unroll | Même arbre, trois niveaux déroulés | 7,053 | 47,849 |
| tree-fixed | Arbre, huit blocs à registres fixes et aiguillage linéaire | 6,572 | 45,124 |
| tree-balanced | Mêmes blocs, aiguillage équilibré à trois comparaisons | 6,452 | 45,082 |
| tree-compact-pad48 | Arbre déroulé, registres renumérotés et réservation conservée | 7,053 | 47,851 |
| tree-compact | Même machine code compact, réservation réduite | 7,014 | 47,851 |

## Ce qu’on peut attribuer

**Réservation des VGPR.** Deux contrôles gardent la section .text strictement identique et modifient seulement la déclaration de VGPR. Les empreintes de .text coïncident et le champ bas de RSRC1 change dans les deux paires. À 1 024 tokens, le premier passe de 44,325 à 44,366 µs et le second conserve la médiane 47,851 µs. Ces mesures n’indiquent pas un effet sensible de la réservation sur cette charge. Elles ne mesurent pas les waves résidentes.

**Contrôle de la remontée.** Dérouler les trois niveaux conserve les lectures et écritures relatives et retire le compteur et les branches internes. Le rapport apparié est de **1,024×** à 1 024 tokens, dans l’intervalle 1,019–1,025, et de **1,108×** à 32 tokens.

**Adressage relatif et chemin de dépendances.** L’arbre déroulé manipule M0 à chaque lecture ou écriture de nœud. Les chemins fixes substituent des instructions qui nomment directement les VGPR source et destination. Ils ajoutent un aiguillage scalaire pour choisir le bloc à exécuter. Cette substitution complète apporte **1,060×** à 1 024 tokens, dans les cinq paires. Elle ne donne pas une latence isolée de M0. Elle retire à la fois les écritures successives de M0, les lectures relatives et plusieurs opérations scalaires d’indexation.

**Aiguillage.** Passer de la chaîne de comparaisons à un arbre de trois comparaisons améliore la médiane de 6,572 à 6,452 µs à 32 tokens. À 1 024, les deux sont proches. Le meilleur arbre reste environ **1,7 % plus lent** que le témoin à cette taille. L’initialisation des sept maxima et la sélection du chemin de mise à jour restent du travail supplémentaire.

## Protocole reproductible

Même file HSA et mêmes entrées FP16 pour les huit variantes. Cinq passages par taille avec ordre tournant, quatre dispatchs de chauffe et dix-sept dispatchs mesurés. Les 160 passages ordinaires et 16 passages de stress ont passé le contrôle numérique. Le script compare également les sorties binaires de chaque variante au témoin pendant la campagne. Les deux stress couvrent les logits extrêmes et huit gagnants dans une seule lane.

Les scripts de Mini 013 lancent le banc, relisent les champs du descripteur ELF et régénèrent les mesures appariées hors ligne. Une exécution de l’analyse n’a besoin ni du GPU ni d’un modèle. La collecte de temps utilise le profilage HSA, sans trace RGP ni compteurs de stalls pendant la mesure.

[Rapport HTML et listings](../../mini-780m-013.html) · [CSV de la campagne](tree-ablation-v3.csv) · [Descripteurs compilés](kernel-layout.csv) · [Sortie du harnais](generated.md)

## Réplication et marge de mesure

Une réplication alterne six variantes dans quatre blocs de six passages. Chaque variante occupe autant de fois chaque position dans l’ordre de mesure, avec deux blocs en ordre direct et deux en ordre inverse. À 32 et 1 024 tokens, les 288 passages ont validé les experts et les poids. Le delta apparié est le temps de la première variante moins celui de la seconde dans le même passage.

À 1 024 tokens, le déroulage, les chemins à registres fixes et l’avantage résiduel du témoin gardent le même signe lors des 24 passages. L’écart entre les deux aiguillages et le contrôle de réservation VGPR est trop petit pour être distingué de la dispersion observée. Ces intervalles sont les minima et maxima observés, sans prétendre être des intervalles de confiance ni couvrir toutes les charges du modèle.

[CSV des 24 passages](repeat-tree-noise.csv) · [Deltas, étendues et médianes par bloc](repeat-tree-noise.md)
