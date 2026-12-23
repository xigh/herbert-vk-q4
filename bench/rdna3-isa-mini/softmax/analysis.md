# Mini 010 · Pourquoi les softmax diffèrent sur le 780M

À 256 colonnes, l’assembleur à une wave gagne contre le premier témoin Vulkan. **Le témoin Vulkan déroulé descend ensuite de 43,88 à 16,63 µs**, devant l’assembleur à 31,14 µs. Fixer seulement la taille laisse le témoin à 43,84 µs. Les nouvelles variantes s’ajoutent aux variantes d’origine.

## Ce que le harnais contrôle

La campagne alterne l’ordre de 18 variantes sur cinq passages. Chaque passage traite les mêmes 1 024 lignes déterministes, avec quatre dispatchs de chauffe et dix-sept dispatchs mesurés. Les 90 passages ont validé tous les éléments face au softmax stable CPU FP64. Le harnais vérifie les cinq passages par variante, les erreurs numériques et l’ordre des temps minimum, médian et maximum. Il calcule ensuite les rapports passage par passage, analyse l’ISA et publie les empreintes des fichiers utilisés.

[Mesures brutes](analysis.csv) · [Tableaux générés par le harnais](analysis-generated.md) · [Rapport HTML et harnais intégré](../mini-780m-010.html)

## Une wave32 et 256 colonnes

Le GLSL initial indexe dynamiquement un tableau privé de huit valeurs par lane. ACO conserve ces valeurs en registres, sans scratch, mais le désassemblage montre des branches, des tests de masque et des sélections conditionnelles pour retrouver le bon registre. La lecture est dans une boucle avec une attente VMCNT avant l’utilisation de chaque mot. L’assembleur déroule les huit lectures par wave, attend leur fin ensemble et donne à chaque valeur son propre VGPR.

Fixer N à la compilation conserve les 180 instructions ACO, les boucles et le temps médian. Le déroulage explicite transforme la sélection dynamique en accès fixes et permet de grouper huit lectures avant leur consommation. Le désassemblage passe à 110 instructions ACO et zéro branche conditionnelle. Les instructions VOPD passent de trois à neuf. Le rapport apparié entre taille constante et boucle déroulée est de **2,63×** et favorise le déroulage lors des cinq passages. Cette intervention combine les effets des branches, de la sélection des registres, du regroupement des lectures et de l’ordonnancement.

[Désassemblage Vulkan constant](isa/vulkan-256-32-const.aco.log) · [Désassemblage Vulkan déroulé](isa/vulkan-256-32-unrolled.aco.log)

## Permutation, attente et parallélisme

La réduction assembleur initiale utilise cinq étapes par réduction. Chaque étape calcule le partenaire, lance ds_bpermute_b32, attend le résultat via lgkmcnt(0), puis combine la valeur. Le maximum et la somme représentent donc dix chaînes permutation–attente–combinaison. DPP fusionne quatre échanges par réduction avec la VALU, et v_permlanex16_b32 joint les deux moitiés de la wave. Cette version supprime les dix permutes DS et leurs attentes dans les deux réductions intrawave.

Dans le même lanceur HSA, DPP passe de **10,42 à 11,50 µs** à 32 colonnes et de **31,14 à 30,66 µs** à 256 colonnes. Avec les deux variantes LDS, DPP fait aussi monter le temps médian dans cette série. Ces substitutions changent la route d’exécution et la chaîne de dépendance. Le nombre d’attentes supprimées ne donne donc pas la variation de temps. Les relevés n’attribuent pas de cycles d’attente à une instruction individuelle.

Le test ILP garde exactement le même multiensemble d’instructions et d’opérandes. Les huit chaînes sub → mul → exp passent de zéro à sept instructions indépendantes entre chaque producteur et son consommateur. La médiane passe de **31,14 à 30,78 µs**, avec quatre passages favorables sur cinq et un rapport apparié médian de **1,018×**. La plage appariée de 0,996 à 1,122 est compatible avec un petit gain mais ne permet pas de le généraliser. La dépendance entre étages de la réduction reste inchangée.

## Huit waves et LDS

Les deux versions HSA publient un partiel par wave, puis effectuent une barrière après la publication du maximum et une autre après celle de la somme. La première fusion fait huit lectures LDS et sept combinaisons par wave pour chaque partiel global. La version en arbre lit un seul mot par lane, puis fusionne par groupes de huit lanes. Sur le même lanceur, elle passe de **95,47 à 82,80 µs**. Le rapport apparié de 1,153× est compris entre 1,152× et 1,155× sur les cinq passages. Cela mesure le remplacement de la fusion complète, sans isoler le coût de chaque accès LDS.

Le shader Vulkan confie la fusion des huit partiels à une seule invocation, puis diffuse le résultat via LDS. Le désassemblage montre trois lectures LDS à deux adresses et une lecture simple dans chaque fusion. Il contient cinq barrières statiques, contre deux pour les variantes natives. Il reste plus rapide à **54,78 µs** pour le GLSL d’origine et **47,17 µs** pour le shader déroulé. Les stratégies diffèrent quant au travail répété dans les waves, aux instructions DPP, aux branches et au staging de la ligne.

[Désassemblage Vulkan LDS](isa/vulkan-256-256-runtime.aco.log)

## Ce que les mesures laissent ouvert

- À 32 colonnes, HSA assembleur prend 10,42 µs, Vulkan initial 6,61 µs et Vulkan déroulé 6,25 µs. Le code machine, les descripteurs de buffer et les conventions d’horodatage diffèrent. La part imputable au coût fixe de chaque chemin reste à mesurer.
- Les timestamps HSA couvrent le dispatch selon le signal de fin avec profilage AMD. Vulkan encadre le dispatch par deux requêtes sur la file. Le CPU, la compilation et le remplissage sont hors chronomètre. Les intervalles GPU ne sont pas strictement identiques.
- Les tableaux d’ISA comptent des instructions statiques. Une instruction dans une boucle peut s’exécuter huit fois. Une instruction masquée peut ne concerner qu’une lane. Une lecture LDS à deux adresses compte comme une instruction. Les quantités d’instructions et de barrières ne donnent donc ni un compte dynamique de cycles, ni des octets de trafic.
- Certains passages Vulkan à 256 colonnes ont une médiane nettement plus lente. Les données ne contiennent ni télémétrie de fréquence synchronisée ni compteurs de stalls pour expliquer ces points. Aucun passage n’a été écarté. La capture RGP de Mini 008 portait sur une autre exécution.
- La comparaison wave32–wave64 de Mini 008 est conservée. Le contrôle de Mini 010 maintient wave32 pour isoler le déroulage, le type d’échange, la fusion LDS et l’ordre des instructions.

## Reproduire les tableaux

Dans Mini 010, télécharger les sources et les scripts. Sur mini, lancer CAPTURE_ISA=1 HSA_SYSROOT=/chemin/vers/sys/usr bash analyse.sh > analysis.csv. Ce protocole collecte les dumps après les mesures. Avec les données archivées, lancer python3 analyse-results.py analysis.csv isa . pour régénérer les tableaux et empreintes sans accès au GPU ni recours à un modèle de langage.
