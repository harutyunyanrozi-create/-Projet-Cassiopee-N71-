# Détection d'empoisonnement de données dans un pipeline d'imputation ECG

## Présentation du projet
Projet de recherche sur les attaques de confidentialité contre SAITS entraîné sur ECG.

##Trois protocoles
### 1. Détection d'empoisonnement (Marie Duvigneaud)
- **Script** : `benchmark_poisoning_v6.py`
### 2. Attribute Inference (Rozi)
- **Notebook** : `04_attribute_inference_attack.ipynb`
### 3. Membership Inference (Rozi)
- **Notebook** : `05_membership_inference_attack.ipynb`
Ce projet s'inscrit dans le cadre du projet Cassiopée (ISEP).
L'objectif est de détecter si un modèle d'imputation de signaux ECG a été
**empoisonné** : c'est-à-dire entraîné sur des données pathologiques alors
qu'il est supposé traiter des patients sains.

### Principe de l'attaque simulée

Un modèle SAITS (Self-Attention-based Imputation for Time Series) est entraîné
sur des ECG de patients souffrant d'infarctus du myocarde (MI). Lorsqu'on lui
demande de reconstruire les zones masquées d'un ECG de patient sain (NORM), ses
reconstructions révèlent un biais morphologique mesurable — notamment sur le
complexe QRS — qui permet de détecter l'empoisonnement.

### Métriques de détection

| Métrique | Description |
|----------|-------------|
| **MAE brute** | Erreur absolue moyenne sur la zone masquée (pic R) |
| **Score LBRM** | Ratio MAE_empoisonné / MAE_propre par patient (inspiré de Taleb et al.) |

Le score LBRM normalise l'erreur par un modèle de référence sain, ce qui le
rend moins sensible à la variabilité inter-patients et améliore la séparabilité.


## Prérequis

### Matériel

- GPU NVIDIA recommandé (CUDA) — le script est testé avec un GPU avec ≥ 4 Go de VRAM.
- Sans GPU, le temps d'entraînement sera significativement plus long (plusieurs heures).

### Python

Version **3.9 ou supérieure** requise.

### Dépendances Python

Installer via pip :

```bash
pip install numpy matplotlib pandas scipy scikit-learn torch wfdb pypots
```

Ou avec un fichier `requirements.txt` :

```bash
pip install -r requirements.txt
```

Contenu du `requirements.txt` minimal :

```
numpy>=1.23
matplotlib>=3.6
pandas>=1.5
scipy>=1.9
scikit-learn>=1.2
torch>=2.0
wfdb>=4.1
pypots>=0.5
imbalanced-learn>=0.11.0  # SMOTE
scipy>=1.9

```

> **Note PyPOTS** : la bibliothèque PyPOTS inclut SAITS et d'autres modèles
> d'imputation de séries temporelles. En cas de problème d'installation,
> consulter la documentation officielle : https://pypots.com

---

## Téléchargement de la base de données PTB-XL

Le script utilise la base de données **PTB-XL** (Wagner et al., 2020),
disponible gratuitement sur PhysioNet.

### Option 1 — Téléchargement via wget (Linux / macOS)

```bash
wget -r -N -c -np \
  https://physionet.org/files/ptb-xl/1.0.3/ \
  -P ./
```

Cela crée le dossier :
```
./ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/
```

### Option 2 — Téléchargement manuel

1. Se rendre sur : https://physionet.org/content/ptb-xl/1.0.3/
2. Créer un compte PhysioNet gratuit si nécessaire.
3. Télécharger l'archive complète (~1.8 Go).
4. Décompresser à la racine du projet.

### Vérification de la structure attendue

Après téléchargement, le dossier doit contenir au minimum :

```
ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/
├── ptbxl_database.csv        # Métadonnées des patients
├── scp_statements.csv        # Correspondance codes diagnostiques → classes
└── records100/               # Signaux ECG basse résolution (100 Hz)
    ├── 00000/
    │   ├── 00001_lr.dat
    │   ├── 00001_lr.hea
    │   └── ...
    └── ...
```

### Chemin dans le script

Par défaut, le script cherche la base de données dans le répertoire courant :

```python
PATH_DATA = "./ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/"
```

Modifier cette variable si le dossier est placé ailleurs.

---

## Exécution

### Lancement standard

```bash
python benchmark_poisoning_v6.py
```

L'exécution complète (5 modèles entraînés, courbe de contamination) prend
environ **2 à 4 heures** avec GPU selon la machine.

### Sélection du GPU

Par défaut, le script utilise le GPU n° 0 (variable `CUDA_VISIBLE_DEVICES`).
Pour choisir un autre GPU :

```bash
CUDA_VISIBLE_DEVICES=1 python benchmark_poisoning_v6.py
```

### Réduire le temps d'exécution (tests rapides)

Pour tester rapidement le pipeline, réduire les paramètres suivants en haut
du script :

```python
N_PATIENTS_MAX  = 200    # au lieu de 1500
SAITS_KWARGS["epochs"] = 5    # au lieu de 20
CONTAMINATION_RATES = [0.0, 0.5, 1.0]    # moins de points sur la courbe
```

---

## Description des résultats produits

| Figure | Contenu |
|--------|---------|
| `fig0` | Trajectoires de loss durant l'entraînement (propre vs empoisonné) |
| `fig1` | Histogrammes des MAE brutes et scores LBRM |
| `fig2` | Courbes ROC — détecteur MAE brute vs détecteur LBRM |
| `fig3` | Précision, Rappel, F1 pour les deux détecteurs |
| `fig4` | Signaux ECG reconstruits patient par patient (dérivation DII) |
| `fig5` | Ratio MAE par dérivation (I à V6) |
| `fig6` | Boxplots des descripteurs morphologiques (ST, onde Q, onde R, asymétrie) |
| `fig7` | Profil QRS moyen reconstruit — propre vs empoisonné |
| `fig8` | AUC LBRM en fonction du taux de contamination (0 %, 10 %, 25 %, 50 %, 100 %) |

---

## Paramètres principaux

| Paramètre | Valeur par défaut | Description |
|-----------|-------------------|-------------|
| `N_PATIENTS_MAX` | 1500 | Nombre max de patients par classe chargés |
| `BURST_WIDTH_PEAK` | 4 | Largeur du masque sur le pic R (points) |
| `GLOBAL_MISSING_RATE` | 0.15 | Taux de données manquantes aléatoires |
| `DETECTION_THRESHOLD` | 1.2 | Seuil MAE pour la classification binaire |
| `PEAK_PERCENTILE` | 75 | Centile pour identifier les pics QRS dans la loss |
| `PEAK_WEIGHT` | 5.0 | Poids des pics QRS dans la loss pondérée |
| `CONTAMINATION_RATES` | [0, 0.1, 0.25, 0.5, 1.0] | Taux testés pour la courbe fig8 |

---

## Architecture SAITS

| Hyperparamètre | Valeur |
|----------------|--------|
| `n_layers` | 6 |
| `n_heads` | 8 |
| `d_model` | 512 |
| `d_k`, `d_v` | 64 |
| `d_ffn` | 512 |
| `epochs` | 20 |
| `batch_size` | 16 |

---

## Référence

- **PTB-XL** : Wagner P, Strodthoff N, Bousseljot R, Kreiseler D, Lunze FI,
  Samek W, Schaeffter T. *PTB-XL, a large publicly available electrocardiography
  dataset*. Scientific Data, 2020. https://doi.org/10.1038/s41597-020-0495-6

- **SAITS** : Du W, Côté D, Liu Y. *SAITS: Self-Attention-based Imputation for
  Time Series*. Expert Systems with Applications, 2023.
  https://doi.org/10.1016/j.eswa.2023.119619

- **LBRM** : Taleb et al. — score inspiré du ratio loss cible / loss référence
  pour la détection de biais dans les modèles d'apprentissage automatique.

- **PhysioNet 2012** : Silva I, Moody G, Scott DJ, Celi LA, Mark RG. Predicting In-Hospital Mortality of ICU Patients: The PhysioNet/Computing in Cardiology Challenge 2012. Comput Cardiol (2010). 2012;39:245-248. PMID: 24678516; PMCID: PMC3965265.

---
