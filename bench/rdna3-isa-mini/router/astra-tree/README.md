# Mini 012 · Arbre de maxima pour le routeur Qwen4 FP16

Astra a écrit la boucle de remontée de l’arbre. Les quatre instructions incomplètes de sa réponse ont été complétées pour l’assembleur AMDGPU. Le rapport HTML conserve la réponse brute, le bloc corrigé et le kernel complet. Le reste du routeur vient de Mini 011, avec la construction locale de l’arbre et l’appel à la boucle ajoutés dans le harnais.

Chaque lane range ses huit candidats en v40 à v47 et les maxima internes en v33 à v39. La racine v33 entre dans la réduction de la wave. Après chaque sélection, EXEC limite l’écriture à la lane gagnante. M0 adresse la feuille à effacer, puis les deux enfants et la destination à chaque niveau. Trois max suffisent à reconstruire la racine de la lane. Le routeur garde ses entrées FP16 et ses poids arrondis en FP16.

## Résultat sur mini

| Tokens | Indirect, µs | Arbre Astra, µs |
| ---: | ---: | ---: |
| 1 | 5,049 | 6,813 |
| 32 | 6,172 | 7,855 |
| 256 | 16,591 | 18,435 |
| 1 024 | 44,366 | 48,969 |

Même lanceur HSA, cinq passages en ordre alterné et dix-sept dispatchs mesurés après quatre de chauffe. **L’arbre est plus lent dans chaque paire**, de 10 % à 35 % en médiane appariée selon la taille. À 1 024 tokens, on mesure environ 10,3 % de temps en plus.

Les 44 passages respectent l’oracle sur logits et la tolérance des poids. Le harnais compare les sorties à la variante HSA indirecte. Elles sont identiques bit pour bit, y compris dans les deux jeux de stress. Le deuxième jeu force les huit gagnants à venir de la même lane et fait varier cette lane de 0 à 31. Le test conserve le contrat de classement sur logits de Mini 011.

## Pourquoi l’arbre coûte plus dans cette version

Le nombre de max baisse localement, mais chaque niveau de l’arbre en registres coûte deux lectures relatives, une écriture relative, plusieurs changements de M0 et le contrôle de boucle. Le chemin déroulé sur huit sélections compte **663 instructions émises par le programme, contre 384** dans la variante indirecte. Le comptage inclut les trois tours de la boucle de remontée à chaque retrait. Il décrit le flot assembleur, en unités d’instructions de wave. Le descripteur passe de 24 à 48 VGPR référencés par sa borne next_free_vgpr. Le binaire passe de 1 204 à 1 300 octets. Ces différences sont observables dans le code. La campagne ne compte pas les cycles de stall ni les waves résidentes.

## Reproduction

Télécharger les listings de la page HTML dans un même dossier, puis lancer HSA_SYSROOT=/chemin/vers/sys/usr bash campaign-astra-tree.sh > astra-tree-results.csv. Le script assemble les deux kernels et compare leurs sorties avant d’enregistrer la campagne. Pour lire les résultats archivés, lancer python3 analyse-astra-tree.py CHEMIN_ARCHIVE.

[Page HTML et listings](../../mini-780m-012.html) · [Données brutes](astra-tree-results.csv) · [Tableau généré](generated.md)
