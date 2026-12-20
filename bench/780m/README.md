# Qwen4 35B-A3B sur Radeon 780M

Sur les [trois demandes Python](tools/code.json), le profil Q4 avec cache KV8 par paires atteint **47,08 tokens/s en décode** avec la prédiction auxiliaire MTP. Le témoin à cache identique atteint 36,83 tokens/s. Le gain de débit est de 27,8 %. Le délai de bout en bout des trois requêtes baisse de 16,8 %.

| Cache | Décode ordinaire | Décode MTP | Acceptations | Trois requêtes ordinaires | Trois avec MTP |
|---|---:|---:|---:|---:|---:|
| KV8 par paires | 36,83 t/s | 47,08 t/s | 434 / 448 | 12,851 s | 10,691 s |
| FP16 | 36,65 t/s | 47,11 t/s | 434 / 458 | 13,057 s | 10,749 s |

Deux passages par tâche et par profil, dans l’ordre inverse au second passage. Les douze comparaisons donnent les mêmes tokens entre MTP et témoin à format de cache fixé. Chaque demande compte entre 85 et 107 tokens en entrée et de 115 à 166 pas de décode pour KV8p. Le préfill produit la première prédiction. Le débit divise le nombre de pas suivants, fin de message comprise, par leur durée cumulée. Le temps par trio inclut le préfill et le décode. Chargement, tokenisation, réinitialisation et pauses sont hors mesure.

Ces mesures concernent des réponses courtes en mode glouton. Elles ne prédisent ni la vitesse sur un dépôt complet ni la KL vis-à-vis des poids d’origine. La boucle MTP vérifie deux lignes au minimum et repasse au décode ordinaire si elles dépassent la zone dense de 2 051 positions ou la capacité allouée. Une préparation auxiliaire reste possible même sans vérification. La capacité de la série courte est de 2 048 positions.

## Vérifier les chiffres sans GPU

Depuis la racine du dépôt, ces commandes relisent les temps et comparent les tokens archivés. Le code produit par le modèle n’est jamais exécuté.

```bash
python3 -B bench/780m/tools/report.py bench/780m/reference/{plain,mtp}.jsonl
```

## Préparer le modèle

La campagne utilise Linux sur AMD Radeon 780M, RADV PHOENIX, Mesa 25.0.7 de Debian et Vulkan 1.4.305. Herbert génère le SPIR-V et le pilote système compile les pipelines. Aucun correctif de Mesa n’est requis pour les chiffres ci-dessus. Les profils sont spécifiques à la charge mesurée.

Il faut Rust et Cargo récents, un chargeur Vulkan, RADV, Bash, Python 3 et les sondes Linux amdgpu et k10temp. Le checkpoint texte Qwen4-35B-A3B doit inclure son index Safetensors, tous les fragments, config.json et tokenizer-compat/tokenizer.json. Prévoir environ 20,8 Go supplémentaires sur disque pour la table de n-grammes INT8. Le script de mesure utilise un répertoire neuf et peut consommer beaucoup de RAM partagée. La machine de référence dispose d’environ 61 Gio de RAM utilisable.

```bash
cargo build --locked --release --bin herbert-vk-ids --bin q4-native --bin q4-long --bin q4-ngram8
export MODEL=/path/to/Qwen4-35B-A3B
export NGRAM="$PWD/target/ngram/ngram_int8.bin"
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json
target/release/q4-ngram8 "$MODEL" "$PWD/target/ngram"
```

Le convertisseur appelle le codec de Herbert. Si la table existe déjà, donner son chemin absolu dans NGRAM et passer directement aux essais.

## Exécuter

```bash
bash profils/qwen4-mini.sh mtpgrille-kv8p --ids 1,2,3 --ctx 2048 --n 32
bash bench/780m/run.sh short target/short-01
bash bench/780m/run.sh long target/long-01
```

La commande courte lance le témoin puis le MTP, avec deux formats de cache chacun. L’échauffement public utilise 96 tokens fixes à la place du texte français de la campagne initiale. Le moteur réinitialise son état avant chaque requête. Chaque pause dure au moins 30 secondes et attend trois lectures consécutives à 55 °C au plus sur le GPU et 60 °C sur le CPU. Les données de chaque profil sont sous plain et mtp dans le répertoire choisi.

La [série longue](tools/plan.tsv) utilise KV8 par paires et réserve 204 800 positions. Elle place la consigne de code après des données factices afin de faire varier le contexte de 256 à 200 000 tokens. Les sorties sont limitées selon le plan, premier token inclus. Les JSONL contiennent les temps, les identifiants, les compteurs du vérificateur et les horodatages cumulés en microsecondes. Le champ active compte les pas issus du vérificateur, à savoir les propositions plus les acceptations. Le champ ordinary compte les pas restants.

## Examiner les optimisations

- [Profils](../../profils/) et [émission SPIR-V](../../src/spv/mod.rs). Les options du lanceur sont transmises avec le réglage natif du moteur.
- [Moteur](../../src/vk/engine.rs) et [quantification](../../src/vk/quant.rs). Le chargement prépare les copies Q4, le rangement par tuiles des matrices concernées et les variantes des experts.
- [MoE](../../src/vk/moe_kernels.rs) et [WMMA](../../src/vk/q36_wmma.rs). Les profils règlent le routage, la répartition des groupes et les fragments matriciels.
- [KV8](../../src/vk/kv8.rs) et [attention éparse](../../src/vk/qsa_kernels.rs). Les kernels lisent les blocs quantifiés avec leur échelle. Le format par paires occupe 10 880 octets par position pour le cache principal contre 20 480 en FP16.
- [MTP](../../src/vk/qwen4_mtp.rs). Le modèle principal contrôle une proposition par cycle. Le profil de mesure garde les états utiles après un rejet et limite le vocabulaire auxiliaire à 32 768 tokens.

```bash
cargo test --locked --release --lib -- kv8 qwen4 q36_wmma ngram8
cargo test --locked --release --lib -- kv8_radeon --ignored --nocapture
cargo test --locked --release --lib -- kv8_attention_radeon --ignored --nocapture
```

Les deux dernières commandes demandent une Radeon disponible. Le profil de la série courte force MTP pour la mesure. La génération adaptative du serveur peut se comporter différemment.
