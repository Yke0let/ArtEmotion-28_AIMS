Voici une analyse complète de l’architecture actuelle du dépôt **SemEval-2027 Task 12 (ArtEmotion-28)**, un diagnostic critique des choix techniques et des failles identifiées dans le code, suivi de propositions d’améliorations concrètes et priorisées pour les **3 sous-tâches (ST1, ST2, ST3)**.

---

## 1. Cartographie de l’architecture complète du dépôt

Le dépôt est structuré en **trois couches** très inégalement développées à ce stade :

### Couche A — Données, protocole et garde-fous officiels
* **`annotations/artelingo28_train_val.csv`** (173 745 annotations, dont **160 504** sur les 8 émotions hors *something else* / *other* : 152 447 `train`, 8 057 `val`) + **`images/`** (1 658 tableaux WikiArt).
* **`scripts/verify_dataset.py`** : contrôle d’intégrité CI vérifiant la bijection annotations ↔ images, la **disjonction stricte par `painting`** (et non `image_id`, qui n’est pas unique), et le vocabulaire d’émotions.
* **`phase_inputs/{dev,test}/`** : fichiers d’évaluation. Trois contraintes structurelles de la compétition dictent l’architecture des systèmes :
  1. **Évaluation phasée** : **ST3** est soumise et verrouillée en premier (10–16 janvier 2027), avant la publication des fichiers ST1/ST2 (17–31 janvier 2027), qui utilisent deux moitiés disjointes des 242 tableaux de test.
  2. **Langues scorées au test** : `English`, `Arabic` et `Chinese` sont **exclues des cibles de test** (déjà publiques dans ArtELingo). En ST2, elles peuvent apparaître comme sources révélées mais jamais comme cibles.
  3. **Test anti-triche (Decoy Gate) en ST1** : chaque instance est dupliquée avec une fausse image (*decoy*). Le run texte doit avoir $\ge 99\%$ d’accord entre vrai et decoy ; le run multimodal doit passer un test de McNemar unilatéral ($p < 0.05$).

### Couche B — Baselines de référence (`starter_kit/` et `baselines/`)
| Sous-tâche | Implémentation actuelle | Score Dev (référence) | Limites majeures |
|---|---|---|---|
| **ST1** | `baselines/st1/` (`XLM-R + ViT` concat `[CLS]`) | Text `0.550` / Multi `0.535` | Effondrement multimodal : la vision dégrade 19/28 langues. |
| **ST2** | `baselines/st2/blend.py` ($q = 0.55 p_{\text{src}} + 0.45 \pi_{\text{tgt}}$) | Log loss **`0.795`** bits | Ignore totalement l’image et ignore les autres sources révélées du même tableau. |
| **ST3** | `baselines/st3/clip_language_lr.py` (CLIP ViT-B/32 gelé + RegLog avec produit extérieur langue) | Contrast **`0.448`** / Log loss `0.750` | Optimise la log-loss au lieu de la corrélation intra-peinture ; encodeur visuel daté ; ignore les captions et les 8 émotions du train. |

### Couche C — Plateforme expérimentale HPC (`experiments/st1_benchmark/`)
Un pipeline multi-GPU (L40S) très complet a été construit **uniquement pour ST1** (aucun module équivalent n’existe encore pour ST2 et ST3) :
* **Infrastructure & Évaluation** : `config.py`, `data_utils.py`, `evaluate_st1_gate.py` (avec verrouillage `fcntl` sur `leaderboard.csv`/`leaderboard.md`), `run_benchmark_parallel.py` (ordonnanceur DAG multi-GPU).
* **Cache visuel mutualisable** : `precompute_multimodal_features.py` extrait une fois pour toutes les embeddings `[CLS]` et patches spatiaux de **ViT, SigLIP, DINOv2** + un descripteur chromatique **HSV/CIELAB 32D** normalisé sur le train.
* **Familles Text-Only benchmarkées (30 runs)** : TF-IDF+LogReg, BiLSTM+Bahdanau, Kim CNN, Continual Pretraining (`adaptive_pretraining.py` : LAPT/MAFT, DAPT, TAPT, Stacked), 7 stratégies de fine-tuning (`train_encoder.py`), mT5, Mamba-130M (`train_seq2seq_and_ssm.py`), et Qwen2.5-3B avec 3 méthodes de steering (`llm_steering.py`).
* **Familles Multimodales anti-effondrement (13 runs)** : `multimodal_models.py` + `train_multimodal.py` + `losses.py` (4 fusions : `mm_concat`, `mm_gmu`, `mm_cross_attn`, `mm_film` ; Modality Dropout ; Decoy Margin + Soft Decoy Loss + ITM ; LR différentiel + OGM).
* **Post-traitement & Packaging** : `calibrate_thresholds.py` (OOF 5-fold groupé par peinture) et `ensemble_and_submit.py`.
* **État actuel sur ST1 (`leaderboard.md`)** : le pipeline résout brillamment le problème d’effondrement multimodal de la baseline, passant de `0.5350` à **`0.6166`** (gain de **`+0.0088`** sur le meilleur ensemble Text-Only à `0.6078`, McNemar $p = 1.23 \times 10^{-141}$).

---

## 2. Diagnostic critique : failles et dettes techniques détectées dans le code

Avant d’étendre le système, plusieurs points critiques dans `experiments/st1_benchmark/` doivent être corrigés :

1. **Surapprentissage silencieux lors de l’ensembling sur `val` (`ensemble_and_submit.py`)**
   * Les checkpoints de chaque modèle sont sélectionnés sur `val`, puis `optimize_ensemble_weights` recherche des poids convexes par Dirichlet + coordinate search **directement sur ce même `val`** (environ 86 tableaux seulement).
   * Preuve empirique dans `leaderboard.md` : dès qu’on évalue en OOF honnête dans `calibrate_thresholds.py`, le score du super-ensemble baisse (`0.6166 → 0.6112` et `0.6078 → 0.6052`), signe que `val` est trop petit pour supporter à la fois le early stopping, le blending et la calibration.
2. **Asymétrie et biais dans la gestion des decoys (`data_utils.py`, `train_multimodal.py`)**
   * **Bug subtil d’asymétrie dans `train_multimodal.py`** : `h_text_mod, H_T_mod = model.encode_text(mod_ids, mask)` (qui a déjà subi 50% de masquage de tokens sur 30% du batch) est passé à `real_out` *avec* `modality_drop_mask=h_mult` (atténuation jusqu’à `0.10`), tandis que `decoy_out` reçoit ce même `h_text_mod` avec `modality_drop_mask=None` (échelle `1.0`). Les deux branches ne voient donc pas la même norme de représentation textuelle.
   * **Decoys synthétiques « trop faciles » (`attach_synthetic_val_decoys` & `build_in_batch_decoys`)** : le générateur sélectionne en priorité un tableau de **valence opposée** et d’émotion majoritaire différente. Or, le test officiel Codabench apparie chaque caption à un autre tableau sans contrainte de valence opposée. Le $p = 1.23 \times 10^{-141}$ en validation surestime donc la marge réelle au test.
   * **Risque de sur-pénalisation via `lambda_vis = 0.40`** : forcer le modèle à déplacer 40% de sa masse de probabilité vers l’émotion majoritaire du tableau decoy peut nuire aux vraies instances où la caption exprime une interprétation minoritaire ou culturellement divergente du tableau.
3. **Décalage Dev (28 langues) vs Test (20 langues, sans EN/AR/ZH)**
   * L’optimisation des hyperparamètres et des poids d’ensemble maximise actuellement le Macro-F1 sur les 28 langues, incluant `English`, `Arabic` et `Chinese` qui ne seront pas scorées en phase d’évaluation.
4. **Couplage rigide à la phase `dev`**
   * `config.py` (`DEV_TEST_CSV`), `precompute_multimodal_features.py` (`discover_unique_paintings`) et `ensemble_and_submit.py` (`st1_dev_submission.zip`) sont câblés sur `phase_inputs/dev/`. Il faut paramétrer `--phase dev|test` de bout en bout (notamment pour extraire les features visuelles des 242 tableaux de test à leur sortie).
5. **Pourquoi la famille LLM (`llm_steering.py`) et `cb_focal` (`beta=0.9999`) sous-performent**
   * `Qwen2.5-3B` s’effondre sur les langues africaines (`0.2007` en SFT, `0.1000` en DPO) : couverture faible des langues africaines à faibles ressources dans son vocabulaire/pré-entraînement, SFT limité à 80k exemples (1 epoch), et DPO pur sur 1 token sans terme NLL auxiliaire (type CPO/ORPO) provoquant une dérive de politique.
   * Dans `train_encoder.py`, `ClassBalancedFocalLoss(beta=0.9999, gamma=2.0)` produit des poids trop agressifs face aux déséquilibres réels (`enc_xlmr_base_ce_highstep` en CE pure à `0.5383` bat `enc_xlmr_base_lang_prefix` en CB-Focal à `0.5268`).
6. **Déséquilibre entre sous-tâches**
   * Aucune infrastructure expérimentale ni modèle avancé n’existe encore pour **ST2** et **ST3**, alors que **ST3 ferme en premier (16 janvier 2027)** et que ses prédictions OOF constituent un levier décisif pour **ST2**.

---

## 3. Propositions d’améliorations pour les 3 sous-tâches

### Sous-tâche 1 (ST1) — Cross-Cultural Emotion Prediction
*Objectif : fiabiliser le gain multimodal, éliminer le surapprentissage sur `val`, et pousser le Macro-F1 bien au-delà de `0.6166` sur les 20 langues évaluées au test.*

1. **Passer à une validation croisée 5-Fold groupée par `painting` (`GroupKFold`) sur `train + val`**
   * Entraîner les meilleurs modèles (ex. `Afro-XLMR-Large`, `CPT-Stacked Afro-XLMR`, `mDeBERTa-v3`, et leurs versions multimodales `mm_cross_attn`, `mm_film`, `mm_gmu`) en 5-fold groupé par `painting`.
   * Utiliser les **prédictions Out-Of-Fold (OOF)** (~160k exemples couvrant 1 658 peintures) pour apprendre les poids d’ensemble, la calibration par langue et le stacking méta-modèle. Cela supprime le surapprentissage sur les ~86 tableaux de `val` et augmente la donnée d’entraînement utile de +5% (en gardant `val` isolé pour les comparaisons rapides).
2. **Corriger l’entraînement anti-decoy dans `train_multimodal.py`**
   * **Aligner les entrées de `real_out` et `decoy_out`** : calculer `decoy_out` sur les embeddings textuels propres (ou avec le même `h_mult` que `real_out`), et séparer clairement le *Modality Dropout* (qui apprend à la vision à prédire seule) du *Decoy Contrastive Loss* (qui compare image réelle vs image aléatoire sur le même texte propre).
   * **Mélanger deux types de decoys** : 50% decoys aléatoires (distribution exacte du test Codabench) + 50% hard negatives (valence opposée), et réduire `lambda_vis` (`0.40 → 0.15–0.20`) tout en ajoutant une **perte de régularisation KL / marge calibrée** pour ne pas pénaliser les captions culturellement divergentes du tableau.
   * **Évaluer la Decoy Gate en validation sur deux jeux** : decoys aléatoires (réaliste) et decoys à valence opposée (stress-test).
3. **Renforcer le signal visuel et l’alignement art-émotion (le cœur du défi ST1)**
   * **Upgrader les backbones visuels** : remplacer/compléter les versions `base` (`224px`) par **`google/siglip-so400m-patch14-384`** (ou `siglip2-large-patch16-384`), **`facebook/dinov2-large`**, et un encodeur entraîné sur le domaine artistique/esthétique (ex. **OpenCLIP ViT-L/14 ou ViT-H/14**).
   * **Fine-tuning visuel léger (LoRA sur les 4 derniers blocs de SigLIP)** : actuellement toute la vision est gelée. Un fine-tuning LoRA léger avec data augmentation (RandomResizedCrop, HorizontalFlip) permet d’adapter les patches aux expressions faciales, symboles et compositions picturales.
   * **Descriptions objectives par VLM (Feature Engineering Multimodal légal)** : utiliser un VLM open-weights (ex. `Qwen2.5-VL-7B` ou `InternVL2.5-8B`) pour générer **une description visuelle factuelle neutre** (sujet, personnages, expressions, ambiance, lumière, style) à partir de l’image seule. Injecter ce texte en entrée du modèle multimodal (attention : **strictement interdit** dans le run `text_only` !). Cela permet aux encodeurs texte (`Afro-XLMR-Large`, `mDeBERTa-v3`) de faire une cross-attention directe entre la caption native et le contenu sémantique fin du tableau, passant le test McNemar haut la main car si l’image change (decoy), la description VLM change radicalement !
   * **Prédiction auxiliaire de `art_style` et `genre` depuis l’image** : bien que ces colonnes soient absentes de `st1_test.csv`, une tête auxiliaire visuelle entraînée sur `train` peut les inférer et injecter leurs distributions dans la fusion.
4. **Améliorer la modélisation multilingue et la fonction de perte**
   * **Remplacer `CB-Focal(beta=0.9999, gamma=2.0)` par Logit Adjustment (Menon et al., 2021) ou Focal modéré (`gamma=1.0`, `beta=0.999`) + Label Smoothing (`0.05`)** : le *Logit Adjustment* ($\ell_c + \tau \log \pi_{l, c}$ conditionné par la langue $l$ !) est théoriquement optimal pour le Macro-F1 équilibré par langue et beaucoup plus stable que le repondérage brutal.
   * **Échantillonnage équilibré par langue (Temperature Sampling $p_l \propto N_l^{0.5}$)** : la métrique ST1 accorde le même poids à Emakhuwa (1 734 train) qu’à Igbo (7 324 train). Un sur-échantillonnage modéré des langues à faibles ressources (notamment les 11 langues africaines) booste directement le Macro-F1 moyen.
   * **Optimiser les poids d’ensemble spécifiquement sur les langues cibles de test** (hors `English`, `Arabic`, `Chinese`), tout en conservant ces 3 langues à l’entraînement pour le transfert cross-lingue.
   * **Remplacer Qwen2.5-3B en LLM** par un modèle mieux doté sur les langues africaines/asiatiques (ex. `Gemma-2-9B-it`, `Aya-Expanse-8B` ou `Qwen2.5-7B` avec SFT complet + Logit Adjustment plutôt que DPO sur 1 token) — ou privilégier l’ajout d’encodeurs complémentaires (`XLM-R-Large`, `RemBERT`, `Glot500` pour les langues africaines rares, `Afro-XLMR-Large` + CPT empilé).

---

### Sous-tâche 2 (ST2) — Cross-Cultural Sentiment Divergence Prediction
*Objectif : battre largement la baseline `0.795` bits de log loss en exploitant les deux sources d’information aujourd’hui totalement ignorées : l’ensemble des langues révélées du tableau et le contenu visuel.*

1. **Exploiter la règle d’or multi-sources (le plus gros gain immédiat)**
   * Le `README.md` autorise explicitement d’utiliser **toutes les distributions révélées d’une peinture** pour prédire chacune de ses cibles, pas seulement la `source_language` indiquée sur la ligne.
   * Pour chaque peinture $p$ dans `st2_test.csv`, agréger l’ensemble $S(p) = \{(l_s, p_{p, l_s})\}$ de toutes les langues révélées. Cela réduit drastiquement la variance binomiale d’une source unique ($n=5$ annotateurs) et expose le **profil culturel complet** du tableau.
   * **Protocole d’entraînement fidèle au test** : simuler à chaque epoch/fold le masquage aléatoire révélées/cachées par peinture, en respectant la contrainte que `English`, `Arabic`, `Chinese` sont toujours révélées (jamais cibles au test) et en variant la proportion de langues révélées (de 1 source jusqu’à 70% des langues).
2. **Couplage résiduel ST3 → ST2 (Krigeage / Processus Gaussien Culturel)**
   * Utiliser un modèle **ST3 entraîné en OOF** (voir section suivante) pour prédire $\hat{p}_{\text{ST3}}(p, l)$ depuis l’image seule pour toutes les langues.
   * Pour chaque langue révélée $l_s \in S(p)$, calculer son **résidu surprenant** :
     $$\Delta_{p, l_s} = \text{logit}(p_{p, l_s}^{\text{lissée}}) - \text{logit}\big(\hat{p}_{\text{ST3}}(p, l_s)\big)$$
   * **Pourquoi c’est puissant** : $\hat{p}_{\text{ST3}}(p, l_t)$ capture déjà ce que l’image seule dit pour la culture cible $l_t$, tandis que les résidus $\Delta_{p, l_s}$ capturent le *facteur latent non vu par l’encodeur visuel* (ex. une connotation religieuse ou historique spécifique). En projetant ces résidus via la matrice de covariance inter-culturelle apprise $\Sigma_{l_t, S(p)} \Sigma_{S(p), S(p)}^{-1} \Delta_{p, S(p)}$, on corrige la prédiction visuelle avec une précision bayésienne !
3. **Architecture hybride : Set-Attention Neural Network + Stacking GBDT (CatBoost / LightGBM)**
   * **Modèle Neuronal (Cross-Cultural Set Transformer)** :
     * Chaque source révélée est encodée par un token $\big[e_{l_s} \;\|\; p_{p,l_s} \;\|\; \text{logit}_{\text{clipped}}(p_{p,l_s}) \;\|\; \Delta_{p, l_s}\big]$.
     * La requête est construite à partir de l’image + culture cible : $q = \text{MLP}\big([h_{\text{img}}(p) \;\|\; h_{\text{color}}(p) \;\|\; e_{l_t} \;\|\; \hat{p}_{\text{ST3}}(p, l_t)]\big)$.
     * Une couche de **Cross-Attention** entre la requête cible et les tokens des langues révélées apprend dynamiquement quelles cultures sources sont les plus prédictives pour $l_t$ *en fonction du contenu de l’image* (ex. pour un tableau sombre ou religieux, l’affinité Swahili↔Hausa peut différer de celle sur un paysage).
   * **Modèle GBDT (LightGBM / CatBoost)** sur features agrégées par `(painting, target_language)` :
     * Moyenne globale, médiane, min, max et écart-type (indice de controverse culturelle) des $p_{p, l_s}$ révélées.
     * Moyenne pondérée par la corrélation historique $(l_s, l_t)$ calculée sur les folds d’entraînement.
     * Moyennes par macro-région révélée (Afrique Ouest/Est/Sud, Asie Est/Sud/SE/Centrale, Moyen-Orient, Anglais).
     * Prédiction OOF ST3 $\hat{p}_{\text{ST3}}(p, l_t)$ + moyenne pondérée des résidus $\Delta_{p, l_s}$ + PCA/SVD des features visuelles (SigLIP/DINOv2/Color 32D) + `source_p_positive` spécifique à la ligne (avec poids faible si le tableau a beaucoup de sources).
4. **Exploiter toutes les annotations `train` (`n >= 1`) et optimiser la métrique exacte**
   * Ne pas jeter les paires avec $1 \le n < 5$ lors de l’entraînement (notamment crucial pour `Darija`, `Emakhuwa`, `Kinyarwanda`, `Urdu`), mais utiliser la **loss binomiale pondérée exacte** :
     $$\mathcal{L}(q, k, n) = -\frac{w_{\text{lang}(l_t)}}{n}\big(k \log_2 q + (n - k)\log_2(1 - q)\big)$$
     où $w_{\text{lang}}$ équilibre la contribution des langues cibles pour correspondre à la macro-moyenne hiérarchique officielle, et un facteur de fiabilité $\frac{n}{n + \alpha}$ (shrinkage Beta-Binomial) évite que les cibles à $n=1$ ne bruitent le gradient.
   * **Calibration post-hoc (Platt / Temperature + Beta Calibration en OOF)** : la log loss sanctionne sévèrement l’excès de confiance près de `0.01` ou `0.99`. Un calibrage global + léger shrinkage vers le prior de langue optimise directement les bits par annotateur.
   * **Bonus d’entraînement (Multi-task sur les 8 émotions)** : entraîner le réseau ST2 à prédire également les 8 proportions d’émotions cibles en tâche auxiliaire (disponibles dans `train`), puis sommer les 4 positives pour régulariser la représentation.

---

### Sous-tâche 3 (ST3) — Image-Only Cross-Cultural Sentiment Prediction
*Objectif : maximiser la métrique principale (**within-painting cultural contrast**, Pearson intra-peinture) bien au-delà de `0.448`, tout en maintenant une excellente log loss (`< 0.72`). C’est la tâche **prioritaire** (verrouillée le 16 janvier 2027).*

1. **Optimiser directement la métrique officielle (architecture Multi-Langues par peinture + Loss Pearson)**
   * Aujourd’hui, `baselines/st3/clip_language_lr.py` traite chaque paire `(painting, language)` indépendamment en log-loss. Or, tout terme purement visuel $f(I_p)$ **s’annule** dans la corrélation de Pearson intra-peinture !
   * **Nouvelle formulation** : chaque exemple du batch est **une peinture $p$**, et le réseau prédit simultanément le vecteur des 28 langues $\hat{\mathbf{p}}_p \in (0, 1)^{28}$.
   * **Loss composite différentiable** sur les langues observées de chaque peinture (masque $M_p$, idéalement calculée sur les langues évaluées au test hors EN/AR/ZH, tout en gardant les 28 langues sur la BCE) :
     $$\mathcal{L}_p = \mathcal{L}_{\text{BCE-binomial}}(p) + \lambda_{\text{corr}} \cdot \big(1 - \text{Pearson}(\hat{\mathbf{p}}_{p, M_p},\; \mathbf{p}_{p, M_p})\big) + \lambda_{\text{list}} \cdot \mathcal{L}_{\text{PairwiseRank}}(\hat{\mathbf{p}}_{p, M_p},\; \mathbf{p}_{p, M_p})$$
   * Le terme $1 - \text{Pearson}$ force explicitement les poids d’interaction image × culture à classer correctement *quelles cultures réagissent le plus positivement à ce tableau précis*.
2. **Factorisation hiérarchique des cultures (Partage statistique anti-overfitting)**
   * Avec ~1 572 tableaux de train, un produit extérieur complet (`25 × 512 = 12 800` paramètres dans la baseline) surapprend sur les langues rares et ne partage aucune structure culturelle.
   * Modéliser les poids visuels par langue de manière hiérarchique et basse-rang :
     $$\text{logit}(\hat{p}_{p, l}) = \big(b_{\text{img}}(I_p) + b_l\big) + \Big\langle \phi(I_p),\; w_{\text{region}(l)} + U e_l + \delta_l \Big\rangle$$
     * $b_{\text{img}}(I_p)$ : valence universelle du tableau (optimise la log loss).
     * $b_l$ : prior culturel de la langue $l$ (déjà `0.364` de contraste à lui seul).
     * $w_{\text{region}(l)}$ : vecteur partagé par macro-région (Afrique Ouest, Est, Sud, Asie Est, Centrale, SE, Sud, Moyen-Orient).
     * $U e_l$ : factorisation basse-rang ($r \in \{8, 16\}$) où les embeddings culturels $e_l$ peuvent être initialisés par la **SVD de la matrice `(painting × language)` centrée** sur le train (capturant les axes latents de divergence culturelle, ex. sensibilité au réalisme sombre, au sacré, à l’abstraction).
     * $\delta_l$ : résidu spécifique à la langue avec forte régularisation L2.
3. **Distillation d’information privilégiée (LUPI) depuis les captions et les 8 émotions du train**
   * Au test, on n’a que l’image. Mais au **train**, on dispose des **152 447 captions** expliquant *pourquoi* chaque culture aime ou n’aime pas un tableau, ainsi que des **8 émotions fines** !
   * **Tâche auxiliaire 1 (8 émotions par langue)** : prédire les distributions sur les 8 émotions par `(painting, language)` et dériver $\hat{p}_{\text{pos}} = \sum_{e \in \text{pos}} \hat{p}_e$ (ou combiner les deux têtes). Savoir qu’un tableau provoque de la *fear* en Swahili mais de l’*awe* en Anglais est plus structuré qu’un simple scalaire binaire.
   * **Tâche auxiliaire 2 (Alignement vers les centroïdes textuels culturels)** : pour chaque `(painting, language)` du train, calculer le centroïde des embeddings de captions (issus du meilleur encodeur ST1 `Afro-XLMR-Large` fine-tuné !). Entraîner une tête du réseau ST3 à prédire ce centroïde (ou la prédiction moyenne du modèle ST1 texte-seul !) à partir de l’image seule. Cela transfère dans les représentations visuelles la connaissance sémantique fine des réactions culturelles.
4. **Enrichissement massif de la représentation visuelle (légal 100% image-only)**
   * Remplacer `CLIP ViT-B/32` par un ensemble multi-échelle : **`SigLIP-SO400M-384` + `DINOv2-Large` + `OpenCLIP ViT-H/14` + `Color 32D HSV/CIELAB`** (les couleurs chaudes/froides et la luminosité ont une forte charge culturelle !).
   * **Concept Bottleneck Culturel Zero-Shot (SigLIP / CLIP)** : projeter chaque tableau sur un dictionnaire de ~80–150 concepts visuels interprétables et culturellement sensibles (*nudity, religious scene, poverty, suffering, children, portrait, dark shadows, bright nature, floral, war/violence, abstract geometry, calm water, rural life, luxury, grotesque...*). Des modèles linéaires/GBDT sur ces scores de concepts + embeddings denses généralisent remarquablement bien sur les 242 tableaux inédits sans mémoriser les peintures.
   * **Descriptions VLM générées depuis l’image seule** : générer avec un VLM (ex. `Qwen2.5-VL-7B`) une description riche et une liste d’attributs émotionnels/culturels potentiels à partir de l’image seule (sans aucune donnée externe sur le tableau), puis encoder ce texte avec un encodeur texte (ex. `DeBERTa-v3` / `BGE-M3`) et l’ajouter aux features visuelles.
5. **Ensembling diversifié + post-traitement orienté contraste**
   * Combiner **3 familles très diverses** entraînées sur le même 5-Fold `GroupKFold(painting)` :
     1. **Ridge / Logistic Regression multi-kernel hiérarchique** sur `[SigLIP-SO400M + DINOv2-L + Color32D + Concepts]` avec régularisation différentielle ($C_{\text{global}}$ vs $C_{\text{region}}$ vs $C_{\text{lang}}$).
     2. **Réseau Neuronal Bilinéaire/Hypernetwork Multi-Langues** optimisé conjointement en `BCE + (1 - Pearson)`.
     3. **CatBoost / LightGBM** sur `[SVD visuel + Color 32D + Concept Bottleneck + Embeddings VLM + Priors de langue]`.
   * **Post-traitement de contraste** : comme la corrélation de Pearson intra-peinture dépend du rapport d’amplitude entre le prior fixe $b_l$ et l’interaction image×langue $\delta(I_p, l)$, optimiser en OOF un unique scalaire d’amplification $\alpha$ sur la composante centrée : $\hat{p}'_{p,l} = \sigma\big(\text{logit}(\pi_l) + \alpha \cdot (\text{logit}(\hat{p}_{p,l}) - \text{logit}(\pi_l))\big)$, qui améliore souvent significativement le Pearson sans dégrader la log loss.

---

## 4. Architecture cible unifiée et feuille de route priorisée

Pour tirer pleinement parti du matériel multi-GPU déjà en place et respecter le calendrier de SemEval-2027, il est fortement recommandé de factoriser le dépôt autour d’un module partagé **`experiments/artemotion_unified/`** :

```text
experiments/
├── shared/
│   ├── splits.py              # 5-Fold GroupKFold(painting) unifié + masque langues test (hors EN/AR/ZH)
│   ├── visual_cache.py        # Cache mutualisé (--phase dev|test) : SigLIP-SO400M, DINOv2-L, OpenCLIP, Color32D, Concepts, VLM captions
│   └── metrics.py             # Scorers officiels exacts ST1 (Macro-F1 + McNemar), ST2 (LogLoss hiérarchique), ST3 (Pearson intra-peinture)
├── st3_image_cultural/        # PRIORITÉ 1 (Deadline 16 janv. 2027) -> produit aussi les OOF ST3 pour ST2 !
├── st2_divergence/            # PRIORITÉ 2 (Consomme les OOF ST3 + toutes les sources révélées)
└── st1_benchmark/             # PRIORITÉ 3 (Déjà à 0.6166 -> corrections OOF, VLM descriptions, Logit Adj., --phase test)
```

### Ordre d’exécution recommandé
1. **Semaine 1 (Fondations communes)** : paramétrer `--phase dev|test` partout, créer le `GroupKFold(painting)` unifié, et précalculer le cache visuel enrichi (`SigLIP-SO400M-384` + `DINOv2-Large` + `Color 32D` + `Concept Bottleneck` + descriptions VLM).
2. **Semaines 2–3 (ST3 en priorité absolue)** : implémenter la loss composite `BCE + (1 - Pearson)`, la factorisation hiérarchique des cultures, la distillation privilégiée depuis les 8 émotions/captions du train, et l’ensemble (Neural + Ridge hiérarchique + CatBoost). Exporter les prédictions OOF ST3 sur les 1 658 tableaux.
3. **Semaines 4–5 (ST2)** : implémenter l’agrégation multi-sources par peinture, le krigeage résiduel $\Delta_s = \text{logit}(p_s) - \text{logit}(\hat{p}_{\text{ST3}, s})$, le Cross-Cultural Set Transformer et le stacking GBDT en simulant fidèlement le masquage test (EN/AR/ZH toujours sources).
4. **Semaines 6–7 (Finition ST1)** : corriger l’asymétrie decoy dans `train_multimodal.py`, intégrer les descriptions VLM et `SigLIP-SO400M` dans les fusions multimodales, passer les top modèles en 5-fold OOF avec *Logit Adjustment* par langue, et optimiser l’ensemble final sur les 20 langues évaluées au test.
