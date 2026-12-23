# Campagne Herbert Vulkan sur HP Z2 Mini G1a · Strix Halo

## Machine et objectif

La configuration proposée correspond au [HP Z2 Mini G1a 128 Go](https://www.hp.com/emea_africa-en/products/workstations/product-details/product-specifications/2103182073) équipé du [Ryzen AI Max+ PRO 395](https://www.amd.com/en/products/processors/laptop/ryzen-pro/ai-max-pro-300-series/amd-ryzen-ai-max-plus-pro-395.html). Vérifier le SKU, le BIOS et la configuration installée au premier relevé. AMD documente une Radeon 8060S RDNA 3.5, 40 CU, la cible LLVM `gfx1151`, wave32 et wave64, 2 Mio de L2 et 32 Mio d’Infinity Cache. La fiche du SKU HP indique 128 Go de LPDDR5x-8533. Le plafond de bande passante du système effectivement prêté et la mémoire utilisable par Vulkan seront relevés sur place. [Table matérielle AMD](https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html)

Mesurer **Qwen4-35B-A3B**, **Muse Glimmer 1.5 30B** et **Mistral NemoChonk Nano 95B-A7B MXFP4**. Pour chaque modèle, dater et identifier le checkpoint et le tokenizer, mesurer le moteur tel quel, puis comparer des variantes avec des harnais isolés. Le 780M de mini fournit des témoins historiques à reproduire aux mêmes formes et précisions. Ajouter les variantes Strix Halo dans de nouveaux dossiers, avec leurs mesures même quand elles sont moins rapides.

La campagne s’exécute localement sur la machine proposée, une fois son accès autorisé. Les sources et l’archive de référence sont préparées dans le dépôt local. Aucun accès à une autre machine n’est requis pour lancer les commandes ci-dessous.

## Récupérer la branche

Sur le HP, utiliser Bash sous Linux. Les commandes de ce document se lancent depuis la racine du clone.

```bash
git clone --branch bench/strix-halo https://github.com/xigh/herbert-vk-q4.git
cd herbert-vk-q4
```

La branche contient les lanceurs Muse et Nano, les microbenchmarks 780M et les outils de préparation. Le moteur Qwen4 est récupéré ci-dessous dans un worktree à part, à une révision déjà publique. Obtenir séparément les trois checkpoints et les tokenizers correspondants par une voie autorisée.

## 1. Inventaire avant modèle

Préparer Linux x86-64, RADV et son ICD, Vulkan 1.3, Vulkan headers, C, Python 3, Rust, `glslc`, SPIR-V Tools, `perf`, et Clang/LLD avec la cible AMDGPU. Les essais natifs demandent aussi HSA avec accès à `/dev/kfd` et au nœud de rendu. Noter les versions précises et les échecs de fonctionnalités. La pile Vulkan et la pile HSA peuvent être qualifiées indépendamment.

Depuis la racine du dépôt sur la machine de test, choisir le manifeste ICD RADV installé, puis créer un répertoire neuf.

```bash
export REPO="$PWD"
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json
export RUN="$(mktemp -d "$PWD/strix-halo-run.XXXXXXXX")"
bash bench/strix-halo/collect.sh "$RUN/inventory"
python3 bench/strix-halo/prepare-microbench.py "$RUN/micro" --arch gfx1151
(cd "$RUN/micro" && sha256sum -c SHA256SUMS)
```

Le collecteur conserve le statut de chaque commande, même lorsqu’un outil manque. Avant de conclure à un manque de capacité, vérifier l’ICD sélectionné, le nom du périphérique, le PCI ID et `gfx_target_version`, puis conserver les tailles de tas **et** les budgets Vulkan, la VRAM/GTT du noyau, le carveout UMA du BIOS, la RAM disponible et l’espace SSD. Pour la mémoire, distinguer la capacité physique, l’allocation hôte visible, le budget au moment du lancement et la quantité de poids effectivement résidente. Pour Muse, contrôler notamment la limite de stockage par buffer requise de **1 344 831 488 octets**. Relever les tailles de sous-groupes imposables en compute, les formes de matrices coopératives FP16/int8 et les timestamps avant un balayage.

Capturer la révision Git, l’état de l’arbre et les empreintes des binaires, des profils et des entrées. Le dépôt de recherche contient des variantes et des sources locales. Le seul hash de HEAD ne suffit donc pas pour reproduire une campagne à partir d’une copie. Conserver un instantané des arborescences effectivement compilées, notamment la racine pour Muse/Nano et le worktree Qwen4 épinglé. Pour cette branche publique, Cargo récupère les dépendances indiquées dans les manifestes et les fichiers Cargo.lock. Consigner séparément les changements de BIOS, de pilote et de profil de puissance.

Le script de télémétrie lit les attributs AMD disponibles. Choisir le `cardN` correspondant au PCI ID cible dans l’inventaire. Exemple d’échantillonnage sur trois minutes, à lancer dans un autre terminal pendant un bloc de mesures.

```bash
bash bench/strix-halo/sample.sh /sys/class/drm/cardN 1 180 > "$RUN/telemetry.tsv"
```

## 2. Microbenchmarks dans l’ordre

| Banc | Grille commune au 780M | Extensions Strix Halo |
| --- | --- | --- |
| **HSA et ISA** | Mini 002, masque EXEC sur quatre lanes, sortie exacte | Assembler en `gfx1151`, vérifier les mots de sortie et conserver le descripteur ELF. Vérifier wave32 et wave64 séparément lorsque le banc les propose. |
| **Addition et mémoire** | N = 17, 32, 33, 256, 257, 1024, 1025, 174762, 174763, 1048577, 4194304 | Ajouter des tailles autour de 32 Mio utiles, par exemple N = 2796202 et 2796203 pour trois tableaux de 4 octets, puis 48, 96 et 256 Mio. Le lanceur Mini 003 valide les sommes. Son plafond de 10 millions d’éléments couvre jusqu’à 120 Mo. Pour les jeux plus grands et le débit, utiliser la sonde de bande passante ou un banc dont la taille et la validation sont explicites. |
| **Bande passante et WMMA** | Mesurer lectures et produits FP16/int8 avec les mêmes formes Herbert | Balayer depuis les jeux qui tiennent en cache jusqu’aux buffers bien plus grands que l’Infinity Cache. Consigner les octets utiles, le chemin du buffer, les fréquences et les tailles de tuile. Ajouter des chaînes WMMA dépendantes et indépendantes si l’assembleur et le format du fragment ont été validés. |
| **Softmax** | Mini 008 à 010. N = 17, 32, 64, 127, 256, 1024, 4096 pour Vulkan. N = 32 et 256 pour assembleur. | Rejouer lecture répétée, privé, LDS, déroulage et fusion des partiels. Comparer DPP et DS dans le même lanceur. Ajouter des rangées réelles de 2051 positions pour le chemin QSA dans un banc d’attention fusionnée. |
| **Routeur Qwen4** | Mini 011 à 013. 256 → 8, 1, 32, 256, 1024 tokens. Témoins SPIR-V Herbert wave32 et wave64. | Mesurer les deux témoins et les variantes natives indirect/arbre. Exiger les mêmes IDs et mots de poids pour qualifier un remplacement. Garder les tests des égalités, sous-flux et huit gagnants dans une seule lane. Ajouter des logits capturés sur le modèle. |
| **Projections et cache** | Muse Gate/Up/Down, QKVG/O, WMMA et rapports ACO de mini. Nano cache/décode et experts MXFP4. | Comparer des tailles et dispositions identiques avant de changer une seule chose. Séparer lecture SSD/page cache, placement et exécution GPU. Mesurer aussi l’empreinte des allocations et l’éventuel scratch. |

Liens de référence. [Mini 002 EXEC](../rdna3-isa-mini/mini-780m-002.html), [Mini 003 addition](../rdna3-isa-mini/mini-780m-003.html), [Mini 010 softmax](../rdna3-isa-mini/mini-780m-010.html), [Mini 011 routeur](../rdna3-isa-mini/mini-780m-011.html), [Mini 013 ablations](../rdna3-isa-mini/mini-780m-013.html), [bancs Muse](../../src/bin/herbert-muse-kernels.rs).

### Commandes prioritaires

`HSA_SYSROOT` désigne le répertoire `usr` de la pile HSA utilisée, avec `include/hsa` et `lib/x86_64-linux-gnu` pour les paquets Debian extraits. Pour une autre disposition, adapter le chemin du runtime dans la copie du harnais. Les compilations `gfx1151` et les vérifications GPU sont des étapes distinctes. Les copies préparées changent la cible de l’assembleur et la sélection du périphérique. Le port du routeur précise aussi le demi-registre bas dans les conversions FP16, requis par l’assembleur LLVM pour GFX11.5. Les contrôles de syntaxe ne remplacent pas la validation des sorties GPU. Pour rejouer la copie gfx1103 sans modification, utiliser la version de Clang du banc de mini. Les versions plus récentes peuvent exiger la sélection explicite du demi-registre même pour gfx1103. [Manuel ISA AMD RDNA 3.5](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna35_instruction_set_architecture.pdf)

```bash
export HSA_SYSROOT=/chemin/vers/sys/usr
lib="$HSA_SYSROOT/lib/x86_64-linux-gnu"

(cd "$RUN/micro/exec-mask" &&
  clang -target amdgcn-amd-amdhsa -mcpu=gfx1151 -c mini-780m-002.s -o exec.o &&
  ld.lld -shared exec.o -o mini-780m-002.hsaco &&
  cc -O2 -Wall -Wextra -Werror -I "$HSA_SYSROOT/include" mini-780m-002.c \
    -L "$lib" -Wl,-rpath-link,"$lib" -lhsa-runtime64 -o exec-test &&
  LD_LIBRARY_PATH="$lib" ./exec-test) >"$RUN/exec.txt" 2>&1

(cd "$RUN/micro/softmax-vulkan" && bash campaign.sh > results.csv 2> gpu.log)
(cd "$RUN/micro/softmax-native" && bash compare.sh > results.csv 2> gpu.log)
(cd "$RUN/micro/softmax-ablation" &&
  CAPTURE_ISA=1 bash analyse.sh > analysis.csv 2> gpu.log &&
  python3 analyse-results.py analysis.csv isa . > generated.md)
(cd "$RUN/micro/router" &&
  bash campaign-route.sh > results.csv 2>gpu.log &&
  python3 analyse-route.py . . > generated.md)
(cd "$RUN/micro/router-tree" &&
  bash campaign-tree-ablation.sh > tree-ablation-v3.csv 2>gpu.log &&
  python3 analyse-tree-ablation.py . > generated.md)
```

Les analyseurs historiques imposent parfois la signature numérique observée sur Phoenix. Si un contrôle échoue, garder les entrées, sorties binaires, SPIR-V et journaux. Localiser la première différence et distinguer un changement d’arrondi d’une forme d’instruction non supportée avant d’élargir un seuil. Les timings doivent rester hors trace.

### Compteurs et traces

- Timestamps Vulkan/HSA pour la campagne principale. Publier les durées de dispatch avec leur périmètre et le débit de bout en bout séparément.
- PMU Linux `amd_umc` et `amd_df` si présentes. Tester un événement listé par `perf list` sur une courte exécution. Les compteurs système agrègent CPU, GPU et autres demandeurs. Relever une trace de repos, éviter d’attribuer l’activité mémoire globale à un seul dispatch.
- Interroger effectivement les extensions et compteurs disponibles. L’absence de `VK_KHR_performance_query` sur le 780M avec RADV 25.0.7 n’établit rien pour la version installée sur Strix Halo. Lister les compteurs ROCm si `rocprofv3` expose le périphérique et si la collecte est supportée.
- RGP/SQTT/SPM en série dédiée. Reprendre le [dispatch court de Mini 008](../rdna3-isa-mini/mini-780m-008.html), conserver le fichier RGP et vérifier la présence du bloc SPM avant d’annoncer des compteurs. Démarrer avec un dispatch de 64 lignes et relever la disponibilité du GPU après la capture. Sur mini, une première tentative longue a été suivie d’une interruption SSH et d’un redémarrage. [Variables Mesa de capture](https://docs.mesa3d.org/envvars.html)
- Comparer l’ISA et les statistiques ACO hors chronométrage. Relever VGPR, LDS, scratch, branches, instructions WMMA et contrôles d’attente. Archiver les noms de compteurs, leur unité, période et portée. Compter statiquement les instructions ne suffit pas à estimer leurs cycles.

## 3. Mesures des trois modèles

Établir un palier initial **256 tokens de préfill et 32 de continuation**, puis 1024 et 4096 si le moteur le permet. Pour Qwen4, comparer les lignes autour de 2051 et 2052 positions visibles, puis un contexte de 8192 avec 32 pas de continuation pour le régime QSA long. Ajouter des contextes 2K, 4K ou 8K pour les deux autres selon la capacité allouée. Garder une continuation imposée dans les comparaisons de qualité et une série de génération gloutonne séparée. Utiliser des IDs valides propres au tokenizer de chaque modèle. Mesurer le chargement à part, puis la première exécution, le préfill, le decode et le pic de mémoire. À partir du même état déjà chaud, retenir au moins cinq passages alternés par comparaison. Documenter les tailles réelles, les arrêts précoces, les échecs et les éventuelles capacités réduites.

Construire les binaires de chaque arborescence dans des cibles séparées.

```bash
git fetch origin refs/heads/publication/qwen4-780m-kv8-mtp
git worktree add --detach "$RUN/qwen4-src" 3ca9f99248375983529e1925c6ca7fe923e20676
cargo build --manifest-path "$RUN/qwen4-src/Cargo.toml" --release --locked --target-dir "$RUN/build-qwen4" --bin q4-lab --bin q4-replay --bin herbert-vk-ids --bin q4-ngram8
cargo build --release --locked --target-dir "$RUN/build-main" \
  --bin herbert-vk-probe --bin herbert-muse --bin herbert-muse-bench \
  --bin herbert-muse-kernels --bin herbert-nemochonk --bin herbert-strix-inputs
"$RUN/build-main/release/herbert-vk-probe" --device 8060S --no-bench >"$RUN/herbert-probe.txt" 2>&1
"$RUN/build-main/release/herbert-vk-probe" --device 8060S --subgroup 32 --sweep >"$RUN/herbert-sweep32.txt" 2>&1
```

### Qwen4-35B-A3B

Renseigner les chemins locaux du checkpoint et de la table n-grammes PLE correspondant à la révision. Premier témoin léger avec `base.tune`, puis `temoin8.tune` comme variante Q8 distincte. Les profils `haut8` et `bandes8lds` activent `moe.frag`, dont le moteur actuel exige explicitement 780M RADV. Garder ces profils comme références historiques. Un futur port doit passer ses propres contrôles de fragments et de sorties sur `gfx1151`.

```bash
export QWEN=/opt/models/Qwen4-35B-A3B
# Réutiliser une table existante ou créer la table dans un dossier neuf.
"$RUN/build-qwen4/release/q4-ngram8" "$QWEN" "$RUN/ngram"
export QWEN_NGRAM="$RUN/ngram/ngram_int8.bin"
"$RUN/build-main/release/herbert-strix-inputs" qwen4 "$QWEN/tokenizer-compat/tokenizer.json" "$RUN/qwen4-inputs.json"
q4="$RUN/build-qwen4/release/q4-lab"
corpus="$RUN/qwen4-inputs.json"
for profile in base temoin8; do
  mapfile -t tune < "$REPO/bench/strix-halo/profiles/$profile.tune"
  MODEL="$QWEN" CORPUS="$corpus" CAP=2304 WARM=1 WARM_EACH=1 \
    TESTS=fr0:256:32:5,wiki0:1024:32:5 HERBERT_CACHE=0 \
    "$q4" "${tune[@]}" "ple.ngram=$QWEN_NGRAM" >"$RUN/qwen4-$profile.jsonl" 2>"$RUN/qwen4-$profile.log"
done
```

Conserver le format d’activations FP16 du témoin routage et la précision exacte des poids affichée au chargement. Relever routeur, projections experts, attention dense et QSA, PLE, mélange des flux et tête. Vérifier le budget QSA et le nombre de clés effectivement vues dans le journal. Rejouer les profils sans sondes pour le débit, puis avec profilage et dump SPIR-V dans une série dédiée. L’objectif modèle complet est de classer les gros postes avant d’intégrer un candidat assembleur. [Reproduction du moteur Qwen4 public](https://github.com/xigh/herbert-vk-q4/blob/3ca9f99248375983529e1925c6ca7fe923e20676/bench/780m/README.md)

### Muse Glimmer 1.5 30B

Utiliser le checkpoint BF16 original pour le témoin. Enregistrer layout, backend, mode de préfill, format des activations et KV. Mesurer les modes FP16 de projection en parallèle en comparant leur KL à la référence FP32. Tester le texte d’abord, puis un cas image ou vidéo fixe si le chemin multimodal fait partie de la campagne.

```bash
export MUSE=/opt/models/Muse-Glimmer-1.5-30B
input="$RUN/muse-input256.json"
"$RUN/build-main/release/herbert-strix-inputs" muse "$MUSE/tokenizer.json" "$input"
"$RUN/build-main/release/herbert-muse" "$MUSE" --device 8060S --check >"$RUN/muse-check.txt" 2>&1
MUSE_LAYOUT=joint64 "$RUN/build-main/release/herbert-muse-bench" \
  "$MUSE" "$input" 5 32 base >"$RUN/muse-text.jsonl" 2>"$RUN/muse-text.log"
MUSE_LAYOUT=joint64 "$RUN/build-main/release/herbert-muse-kernels" \
  "$MUSE" "$input" >"$RUN/muse-kernels.jsonl" 2>"$RUN/muse-kernels.log"
```

Commencer avec le témoin du banc et du CLI. Tester ensuite la branche de préfill `stage256n+quadpair+batch+wide+stream`, les variantes WMMA FP16 et les seuils de registres issus du 780M avant de réutiliser un profil optimisé. Les deux binaires de banc Muse ouvrent un périphérique par défaut. Vérifier le périphérique annoncé et, si plusieurs cartes sont exposées, restreindre le choix à l’iGPU pour la mesure. [CLI Muse](../../src/bin/herbert-muse.rs)

### Mistral NemoChonk Nano 95B-A7B MXFP4

Utiliser le checkpoint Nano d’origine, les mêmes fichiers de tokenizer et un SSD local. Commencer par une courte génération `ref`, puis mesurer `wide-gpu`, `window-gpu` et `window-lru-gpu` dans des séries appariées. Archiver les statistiques cache, la résidence réellement obtenue et les octets lus à chaque chemin. Sur 128 Go, tester séparément la possibilité de garder un jeu de poids plus large en mémoire. La taille physique de RAM reste distincte du budget utilisable par le moteur.

```bash
export NANO=/opt/models/NemoChonk-Nano-95B-A7B-Preview
nano="$RUN/build-main/release/herbert-nemochonk"
"$nano" "$NANO" --device 8060S --ids 1,1049 --text-mode ref \
  --slots 1024 --batch 32 --max-tokens 2 >"$RUN/nano-smoke.jsonl" 2>"$RUN/nano-smoke.log"
"$nano" "$NANO" --device 8060S --prompt 'Explique la différence entre RAM et cache en une phrase.' \
  --effort low --text-mode wide-gpu --slots 3072 --batch 80 --rounds 5 --max-tokens 32 \
  >"$RUN/nano-wide.jsonl" 2>"$RUN/nano-wide.log"
```

Pour la mesure de longueur contrôlée, remplacer le prompt par des IDs archivés du tokenizer Tekken. Séparer un premier passage après démarrage et le régime chaud avec le statut du page cache décrit. Ajouter une série audit avec `--dump` et `--audit-logits`, une série de routage avec `--profile-routes`, puis MTP indépendamment. Les anciens scripts Nano contiennent des réglages et verrous de machines NVIDIA. Reprendre leur logique de comparaison et leurs outils de validation via les commandes AMD ci-dessus. [CLI Nano public](../../src/bin/herbert-nemochonk.rs)

## 4. Archive et décision

Pour chaque paire, publier médiane, dispersion et deltas appariés par passage. Si un écart est voisin de la dispersion, reprendre le contrôle de Mini 013 avec blocs équilibrés avant de retenir un gain. Pour comparer à mini, rappeler versions, fréquences, précision, taillage, nombre de dispatchs et lot. L’accélération relative du microbanc, celle du kernel réellement utilisé et celle du modèle complet sont trois mesures distinctes.

Archiver `inventory`, signatures des binaires et shaders, profils résolus, versions des modèles, entrées tokenisées, résultats de référence, sorties, journaux thermiques, CSV bruts, traces et motifs d’échec. Conserver localement les résultats et les variantes comparées. Résumer dans un tableau par modèle le premier bloc exécuté, la meilleure mesure comparable et la prochaine hypothèse de kernel à tester.
