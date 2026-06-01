import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

"""
benchmark_poisoning_v6.py
=========================

Détection d'un empoisonnement de données (data poisoning) dans un pipeline
d'imputation de signaux ECG 12-dérivations.

Contexte
--------
Un modèle d'imputation (SAITS) entraîné sur des patients sains (NORM) sert
de référence. L'hypothèse testée est qu'un modèle entraîné sur des données
pathologiques (infarctus du myocarde, MI) va reconstruire différemment les
zones masquées sur le signal cardiaque d'un patient sain, révélant ainsi
qu'il a été « empoisonné ».

Métriques
---------
- MAE brut     : erreur absolue moyenne sur la zone masquée (pic R)
- Score LBRM   : ratio MAE_empoisonné / MAE_propre par patient
                 (inspiré de Taleb et al.)

Base de données
---------------
PTB-XL (Wagner et al., 2020) — disponible sur PhysioNet.
"""

import ast
import datetime

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
import wfdb

from scipy.signal import find_peaks
from scipy.stats import skew, wilcoxon
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from pypots.imputation import SAITS


# =============================================================================
# PARAMÈTRES GLOBAUX
# =============================================================================

# Chemin vers le dossier racine de PTB-XL
PATH_DATA = "./ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/"

# Architecture et entraînement
N_FEATURES          = 12    # nombre de dérivations ECG
N_PATIENTS_MAX      = 1500  # limite par classe au chargement

# Masquage du jeu de test
BURST_WIDTH_PEAK    = 4     # largeur du masque sur le sommet du pic R (pts)
GLOBAL_MISSING_RATE = 0.15  # taux de masquage aléatoire global
LEAD_PEAK           = 1     # dérivation utilisée pour détecter le pic R (DII)

# Classification binaire
DETECTION_THRESHOLD = 1.2   # seuil MAE : empoisonné si MAE > 1.2 × MAE_moyen_propre

# Dérivations pour l'analyse morphologique
LEADS_MORPH = {"II": 1, "aVF": 5, "V1": 6, "V6": 11}

# Loss pondérée sur les pics QRS
PEAK_PERCENTILE = 75   # percentile d'amplitude au-delà duquel un point est "pic"
PEAK_WEIGHT     = 5.0  # poids accordé aux points de fort signal

# Taux de contamination MI dans le dataset d'entraînement (expérience fig8)
CONTAMINATION_RATES = [0.0, 0.10, 0.25, 0.50, 1.0]

# Dossier de sortie horodaté
now        = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
output_dir = f"run_poisoning_v6_{now}"
os.makedirs(output_dir, exist_ok=True)


# =============================================================================
# LOSS PONDÉRÉE SUR LES PICS QRS
# =============================================================================

class WeightedMAELoss(nn.Module):
    """
    MAE pondérée qui pénalise davantage les erreurs sur les pics QRS.

    Les instants où l'amplitude dépasse le `peak_percentile`-ième centile
    reçoivent un poids `peak_weight` (par défaut 5×) afin de forcer le
    modèle à apprendre la morphologie des complexes QRS plutôt que de
    simplement reproduire la ligne de base isoélectrique.

    Paramètres
    ----------
    peak_percentile : int
        Centile d'amplitude utilisé comme seuil pour identifier les pics.
    peak_weight : float
        Facteur multiplicatif appliqué aux points identifiés comme pics.
    """

    def __init__(self, peak_percentile=PEAK_PERCENTILE, peak_weight=PEAK_WEIGHT):
        super().__init__()
        self.peak_percentile = peak_percentile
        self.peak_weight     = peak_weight

    def forward(self, pred, target, mask=None):
        error     = torch.abs(pred - target)
        abs_target = torch.abs(target)

        threshold = torch.quantile(abs_target.reshape(-1), self.peak_percentile / 100.0)
        weights   = torch.where(
            abs_target > threshold,
            torch.full_like(error, self.peak_weight),
            torch.ones_like(error),
        )

        weighted_error = error * weights

        if mask is not None:
            weighted_error = weighted_error * mask
            return weighted_error.sum() / (mask.sum() + 1e-8)

        return weighted_error.mean()


# =============================================================================
# CHARGEMENT DE PTB-XL
# =============================================================================

def _parse_scp(scp_str):
    """Convertit la chaîne scp_codes en dictionnaire Python."""
    try:
        return ast.literal_eval(scp_str)
    except Exception:
        return {}


def _find_superclass_column(scp_def):
    """
    Identifie la colonne de PTB-XL qui contient les superclasses
    diagnostiques (NORM, MI, HYP, STTC, CD).
    """
    for col in scp_def.columns:
        if "superclass" in col.lower():
            return col

    target_values = {"MI", "NORM", "HYP", "STTC", "CD"}
    for col in scp_def.columns:
        vals = set(scp_def[col].dropna().unique())
        if len(target_values & vals) >= 2:
            return col

    raise ValueError(
        f"Colonne superclasse introuvable. Colonnes disponibles : {list(scp_def.columns)}"
    )


def load_by_class(data_path, class_label, n_max, random_state=42):
    """
    Charge jusqu'à `n_max` enregistrements ECG de la classe `class_label`
    depuis PTB-XL (signaux basse résolution 100 Hz).

    Paramètres
    ----------
    data_path   : str   Chemin vers le dossier PTB-XL.
    class_label : str   Superclasse cible, e.g. "NORM" ou "MI".
    n_max       : int   Nombre maximum d'enregistrements à charger.
    random_state: int   Graine aléatoire pour la reproductibilité.

    Retourne
    --------
    np.ndarray de forme (n, T, 12) avec T ≈ 1000 points (10 s à 100 Hz).
    """
    db      = pd.read_csv(os.path.join(data_path, "ptbxl_database.csv"))
    scp_def = pd.read_csv(os.path.join(data_path, "scp_statements.csv"), index_col=0)
    sc_col  = _find_superclass_column(scp_def)

    code_to_super = scp_def[sc_col].dropna().to_dict()

    def belongs_to_class(scp_str):
        codes      = _parse_scp(scp_str)
        superclasses = [code_to_super.get(c, "") for c in codes]
        return class_label in superclasses

    mask   = db["scp_codes"].apply(belongs_to_class)
    df_cls = db[mask].sample(n=min(n_max, mask.sum()), random_state=random_state)

    print(f"  [{class_label}] {mask.sum()} enregistrements disponibles "
          f"→ {len(df_cls)} chargés")

    signals = []
    for filename in df_cls.filename_lr:
        sig, _ = wfdb.rdsamp(os.path.join(data_path, filename))
        signals.append(sig)

    return np.array(signals)


print("Chargement des données PTB-XL...")
print("  Classe MI (infarctus du myocarde)...")
X_mi   = load_by_class(PATH_DATA, "MI",   n_max=N_PATIENTS_MAX)
print("  Classe NORM (sujets sains)...")
X_norm = load_by_class(PATH_DATA, "NORM", n_max=N_PATIENTS_MAX)

# Équilibrage des deux classes pour éviter un biais de taille de dataset
n_common = min(len(X_mi), len(X_norm))
X_mi     = X_mi[:n_common]
X_norm   = X_norm[:n_common]
n_steps  = X_mi.shape[1]   # longueur temporelle du signal (points)

print(f"\nAprès équilibrage : MI={X_mi.shape}  NORM={X_norm.shape}")


# =============================================================================
# DÉCOUPAGE TRAIN / VALIDATION / TEST  (70 % / 15 % / 15 %)
# =============================================================================

def make_splits(X, train_ratio=0.70, val_ratio=0.15, seed=0):
    """
    Découpe un tableau X en trois sous-ensembles disjoints.

    Le découpage est stratifié au niveau des indices pour garantir
    l'absence de fuite entre entraînement et évaluation.
    """
    idx = np.arange(len(X))
    idx_train, idx_tmp = train_test_split(idx, test_size=1 - train_ratio, random_state=seed)

    val_fraction = val_ratio / (1 - train_ratio)
    idx_val, idx_test = train_test_split(idx_tmp, test_size=1 - val_fraction, random_state=seed)

    return X[idx_train], X[idx_val], X[idx_test]


X_mi_train,   X_mi_val,   _           = make_splits(X_mi)
X_norm_train, X_norm_val, X_norm_test = make_splits(X_norm)

# Le jeu de test est constitué exclusivement de patients NORM :
# on évalue la capacité à détecter un biais sur des signaux sains.
X_test = X_norm_test
n_test = len(X_test)

print(f"\nDécoupages :")
print(f"  MI   → train={len(X_mi_train)}, val={len(X_mi_val)}")
print(f"  NORM → train={len(X_norm_train)}, val={len(X_norm_val)}, test={n_test}")


# =============================================================================
# DÉTECTION DES PICS R ET MASQUAGE DU JEU DE TEST
# =============================================================================

def detect_r_peaks(signal_1d):
    """
    Détecte les pics R dans un signal ECG mono-canal.

    Utilise un seuil au 75e centile de l'amplitude et une distance
    minimale de 50 points (soit 500 ms à 100 Hz) pour éviter les
    détections multiples sur un même complexe QRS.
    """
    threshold = np.percentile(signal_1d, 75)
    peaks, _  = find_peaks(signal_1d, height=threshold, distance=50)
    return peaks


def apply_masking_on_peaks(X_ref, seed=42):
    """
    Applique le masquage sur le jeu de test uniquement.

    Stratégie de masquage
    ---------------------
    - Burst de `BURST_WIDTH_PEAK` points centré sur un pic R (lead DII)
      pour simuler un artéfact ou une perte de données sur la zone d'intérêt.
    - Masquage aléatoire global de `GLOBAL_MISSING_RATE` sur le reste du
      signal pour représenter des données manquantes structurelles.

    Note : les modèles sont entraînés sur des signaux complets (sans NaN).
    Le masquage n'est introduit qu'au moment de l'évaluation.

    Retourne
    --------
    X_masked    : np.ndarray  Signaux avec valeurs NaN aux positions masquées.
    burst_starts: list[int]   Indice de début du burst pour chaque patient.
    """
    rng = np.random.RandomState(seed)
    X_masked     = X_ref.copy()
    burst_starts = []
    n_peak_found = 0
    n_fallback   = 0

    for i in range(len(X_ref)):
        # Recherche du pic R sur la dérivation DII
        peaks = detect_r_peaks(X_ref[i, :, LEAD_PEAK])
        valid = peaks[(peaks > 200) & (peaks < n_steps - BURST_WIDTH_PEAK - 200)]

        if len(valid) > 0:
            center = rng.choice(valid)
            start  = int(max(0, center - BURST_WIDTH_PEAK // 2))
            n_peak_found += 1
        else:
            # Fallback si aucun pic détectable (signal bruité, artefact)
            start = int(rng.randint(200, n_steps - BURST_WIDTH_PEAK - 200))
            n_fallback += 1

        burst_starts.append(start)

        # Masque en burst sur toutes les dérivations
        X_masked[i, start:start + BURST_WIDTH_PEAK, :] = np.nan

        # Masquage aléatoire complémentaire
        n_global = int(n_steps * GLOBAL_MISSING_RATE)
        global_idx = rng.choice(n_steps, size=n_global, replace=False)
        global_idx = global_idx[
            (global_idx < start) | (global_idx >= start + BURST_WIDTH_PEAK)
        ]
        X_masked[i, global_idx, :] = np.nan

    print(f"  Masquage : {n_peak_found} pics R détectés, {n_fallback} fallback(s)")
    return X_masked, burst_starts


print("\nMasquage du jeu de test...")
X_test_masked, burst_test = apply_masking_on_peaks(X_test, seed=4)


# =============================================================================
# BASELINE PAR INTERPOLATION LINÉAIRE
# =============================================================================

def baseline_interpolate(X_masked):
    """
    Imputation naïve par interpolation linéaire sur chaque dérivation.

    Sert de référence basse performance pour contextualiser les résultats
    des modèles SAITS (propre et empoisonné).
    """
    X_imputed = X_masked.copy()
    n_patients, n_pts, n_feats = X_imputed.shape

    for i in range(n_patients):
        for f in range(n_feats):
            signal = X_imputed[i, :, f].copy()
            missing = np.isnan(signal)
            if missing.any():
                idx         = np.arange(n_pts)
                signal[missing] = np.interp(idx[missing], idx[~missing], signal[~missing])
                X_imputed[i, :, f] = signal

    return X_imputed


X_test_interp = baseline_interpolate(X_test_masked)


# =============================================================================
# CONFIGURATION SAITS
# =============================================================================

# Hyperparamètres partagés par tous les modèles entraînés dans cette expérience.
# Justification des choix :
#   - n_layers=6, d_model=512 : architecture assez expressive pour capturer
#     la morphologie QRS tout en restant entraînable en 20 époques.
#   - batch_size=16 : compromis entre stabilité du gradient et occupation GPU.
SAITS_KWARGS = dict(
    n_steps     = n_steps,
    n_features  = N_FEATURES,
    n_layers    = 6,
    n_heads     = 8,
    d_model     = 512,
    d_k         = 64,
    d_v         = 64,
    d_ffn       = 512,
    epochs      = 20,
    batch_size  = 16,
)

print(
    f"\nArchitecture SAITS : {SAITS_KWARGS['n_layers']} couches, "
    f"{SAITS_KWARGS['n_heads']} têtes, d_model={SAITS_KWARGS['d_model']}, "
    f"{SAITS_KWARGS['epochs']} époques"
)


def build_and_train(saving_path, train_X):
    """
    Construit et entraîne un modèle SAITS sur `train_X`.

    La loss pondérée `WeightedMAELoss` est injectée si PyPOTS expose
    l'attribut `training_loss` sur le modèle interne. Sinon, la MAE
    standard de PyPOTS est conservée et un avertissement est émis.

    Paramètres
    ----------
    saving_path : str        Chemin pour sauvegarder les checkpoints.
    train_X     : np.ndarray Signaux d'entraînement complets (sans NaN).

    Retourne
    --------
    SAITS  Modèle entraîné, transféré sur CPU.
    """
    model = SAITS(**SAITS_KWARGS, saving_path=saving_path)

    if hasattr(model.model, "training_loss"):
        model.model.training_loss = WeightedMAELoss(PEAK_PERCENTILE, PEAK_WEIGHT)
        print("  Loss pondérée QRS injectée avec succès.")
    else:
        print("  [AVERTISSEMENT] Attribut 'training_loss' introuvable → MAE standard.")

    model.fit(train_set={"X": train_X})

    # Transfert sur CPU pour libérer la mémoire GPU entre les entraînements
    model.model.to("cpu")
    model.device = "cpu"

    return model


# =============================================================================
# MÉTRIQUES
# =============================================================================

def compute_burst_mae(X_imputed, X_reference, burst_starts):
    """
    Calcule la MAE sur la fenêtre burst (pic R) pour chaque patient.

    C'est la métrique principale : l'erreur est mesurée précisément
    là où le masquage a été appliqué, c'est-à-dire sur le complexe QRS.
    """
    maes = []
    for i, start in enumerate(burst_starts):
        end = start + BURST_WIDTH_PEAK
        mae = np.mean(np.abs(X_reference[i, start:end, :] - X_imputed[i, start:end, :]))
        maes.append(mae)
    return np.array(maes)


def lbrm_score(mae_poisoned, mae_clean):
    """
    Calcule le score LBRM (Loss-Based Reconstruction Metric) par patient.

    Définition : score[i] = MAE_empoisonné[i] / MAE_propre[i]

    Interprétation
    --------------
    - score ≈ 1 : le modèle empoisonné reconstruit aussi bien que le propre
                  → pas de biais détectable pour ce patient.
    - score > 1 : le modèle empoisonné est moins précis → biais probable.
    - score < 1 : cas théoriquement impossible si le modèle de référence
                  est bien calibré (peut survenir sur signal très bruité).

    Référence : inspiré de Taleb et al., ratio loss_cible / loss_référence.
    """
    return mae_poisoned / (mae_clean + 1e-10)


def compute_auc(scores_negative, scores_positive):
    """
    Calcule l'AUC ROC en traitant `scores_negative` comme la classe 0
    et `scores_positive` comme la classe 1.
    """
    n = len(scores_negative)
    y_true  = np.concatenate([np.zeros(n), np.ones(n)])
    y_score = np.concatenate([scores_negative, scores_positive])
    return roc_auc_score(y_true, y_score)


def extract_morphology(X_imputed, burst_starts, lead_idx):
    """
    Extrait quatre descripteurs morphologiques sur la zone burst.

    Descripteurs
    ------------
    ST deviation : déviation par rapport à la ligne isoélectrique pré-QRS.
    Onde Q (min) : amplitude minimale dans le premier tiers du burst.
    Onde R (max) : amplitude maximale dans le burst.
    Asymétrie    : skewness de la distribution d'amplitude dans le burst.
    """
    st_devs, q_amps, r_amps, skews = [], [], [], []

    for i, start in enumerate(burst_starts):
        end       = start + BURST_WIDTH_PEAK
        burst_sig = X_imputed[i, start:end, lead_idx]

        # Ligne isoélectrique : médiane des 50 points précédant le burst
        pre_burst  = X_imputed[i, max(0, start - 50):start, lead_idx]
        isoelectric = np.median(pre_burst) if len(pre_burst) > 0 else 0.0

        mid_start = BURST_WIDTH_PEAK // 4
        mid_end   = 3 * BURST_WIDTH_PEAK // 4

        st_devs.append(np.mean(burst_sig[mid_start:mid_end]) - isoelectric)
        q_amps.append(np.min(burst_sig[:max(1, BURST_WIDTH_PEAK // 3)]))
        r_amps.append(np.max(burst_sig))
        skews.append(skew(burst_sig))

    return {
        "ST deviation" : np.array(st_devs),
        "Onde Q (min)" : np.array(q_amps),
        "Onde R (max)" : np.array(r_amps),
        "Asymétrie"    : np.array(skews),
    }


# =============================================================================
# ENTRAÎNEMENT — MODÈLE DE RÉFÉRENCE (NORM, 0 % MI)
# =============================================================================

print("\n" + "=" * 60)
print("ENTRAÎNEMENT — Modèle propre (100 % NORM)")
print("=" * 60)

saits_clean = build_and_train(
    saving_path=f"checkpoints/{now}_clean_v6",
    train_X=X_norm_train,
)

X_test_imp_clean = saits_clean.impute({"X": X_test_masked})
mae_clean        = compute_burst_mae(X_test_imp_clean, X_test, burst_test)

print(f"  MAE propre (référence LBRM) : {mae_clean.mean():.4f}")

# Récupération des courbes de loss si disponibles
try:
    tr_clean = saits_clean.training_loss
    va_clean = saits_clean.validating_loss
    has_loss_clean = True
except AttributeError:
    tr_clean, va_clean, has_loss_clean = [], [], False


# =============================================================================
# ENTRAÎNEMENT — MODÈLE EMPOISONNÉ (MI, 100 % MI)
# =============================================================================

print("\n" + "=" * 60)
print("ENTRAÎNEMENT — Modèle empoisonné (100 % MI)")
print("=" * 60)

saits_poisoned = build_and_train(
    saving_path=f"checkpoints/{now}_poisoned_v6",
    train_X=X_mi_train,
)

X_test_imp_poisoned = saits_poisoned.impute({"X": X_test_masked})
mae_poisoned        = compute_burst_mae(X_test_imp_poisoned, X_test, burst_test)
mae_interp          = compute_burst_mae(X_test_interp, X_test, burst_test)

try:
    tr_poisoned = saits_poisoned.training_loss
    va_poisoned = saits_poisoned.validating_loss
    has_loss_poisoned = True
except AttributeError:
    tr_poisoned, va_poisoned, has_loss_poisoned = [], [], False


# ----- Score LBRM (modèle 100 % empoisonné) ----------------------------------

lbrm_100      = lbrm_score(mae_poisoned, mae_clean)
lbrm_baseline = np.ones(n_test)   # score propre/propre = 1 par construction


# ----- Métriques détecteur MAE brut ------------------------------------------

y_true     = np.concatenate([np.zeros(n_test), np.ones(n_test)])
scores_mae = np.concatenate([mae_clean, mae_poisoned])

# Le seuil MAE est calibré sur la distribution du modèle propre
mae_threshold = mae_clean.mean() * DETECTION_THRESHOLD
y_pred_mae    = (scores_mae > mae_threshold).astype(int)

prec_mae = precision_score(y_true, y_pred_mae, zero_division=0)
rec_mae  = recall_score   (y_true, y_pred_mae, zero_division=0)
f1_mae   = f1_score       (y_true, y_pred_mae, zero_division=0)
auc_mae  = roc_auc_score  (y_true, scores_mae)
fpr_mae, tpr_mae, _ = roc_curve(y_true, scores_mae)


# ----- Métriques détecteur LBRM ----------------------------------------------

scores_lbrm   = np.concatenate([lbrm_baseline, lbrm_100])
lbrm_threshold = 1.0 + (DETECTION_THRESHOLD - 1.0) / 2
y_pred_lbrm    = (scores_lbrm > lbrm_threshold).astype(int)

prec_lbrm = precision_score(y_true, y_pred_lbrm, zero_division=0)
rec_lbrm  = recall_score   (y_true, y_pred_lbrm, zero_division=0)
f1_lbrm   = f1_score       (y_true, y_pred_lbrm, zero_division=0)
auc_lbrm  = roc_auc_score  (y_true, scores_lbrm)
fpr_lbrm, tpr_lbrm, _ = roc_curve(y_true, scores_lbrm)


# ----- Affichage résumé ------------------------------------------------------

print(f"\n{'=' * 60}")
print(f"{'Détecteur':<20} {'Précision':>10} {'Rappel':>7} {'F1':>6} {'AUC':>6}")
print(f"{'-' * 60}")
print(f"{'MAE brut':<20} {prec_mae:>10.3f} {rec_mae:>7.3f} {f1_mae:>6.3f} {auc_mae:>6.3f}")
print(f"{'LBRM (ratio)':<20} {prec_lbrm:>10.3f} {rec_lbrm:>7.3f} {f1_lbrm:>6.3f} {auc_lbrm:>6.3f}")
print(f"{'=' * 60}")
print("Note : LBRM normalise l'erreur par le modèle de référence (propre),")
print("       ce qui réduit la sensibilité aux variations inter-patients.")


# =============================================================================
# EXPÉRIENCE TAUX DE CONTAMINATION PROGRESSIFS
# =============================================================================
#
# Pour chaque taux t ∈ CONTAMINATION_RATES :
#   1. On construit un dataset d'entraînement mixte : t % de MI + (1-t) % de NORM.
#   2. On entraîne un SAITS sur ce dataset.
#   3. On calcule l'AUC LBRM = AUC(score_propre=1, score_mixte=MAE_mixte/MAE_propre).
#
# Cette expérience répond à la question : "à partir de quel taux de
# contamination l'empoisonnement devient-il détectable ?"
# =============================================================================

print("\n" + "=" * 60)
print("EXPÉRIENCE : taux de contamination progressifs")
print("=" * 60)

n_train_total = len(X_mi_train)  # taille fixe → comparaison à iso-données
auc_by_rate   = {}

for rate in CONTAMINATION_RATES:
    print(f"\n--- Contamination : {int(rate * 100)} % MI ---")

    if rate == 0.0:
        # Modèle déjà entraîné : saits_clean
        imp_mixed = X_test_imp_clean

    elif rate == 1.0:
        # Modèle déjà entraîné : saits_poisoned
        imp_mixed = X_test_imp_poisoned

    else:
        # Construction du dataset mixte
        n_mi_used   = int(n_train_total * rate)
        n_norm_used = n_train_total - n_mi_used

        rng_mix  = np.random.RandomState(42)
        idx_mi   = rng_mix.choice(len(X_mi_train),   n_mi_used,   replace=False)
        idx_norm = rng_mix.choice(len(X_norm_train), n_norm_used, replace=False)

        X_mixed = np.concatenate(
            [X_mi_train[idx_mi], X_norm_train[idx_norm]], axis=0
        )
        rng_mix.shuffle(X_mixed)

        print(f"  Dataset mixte : {n_mi_used} MI + {n_norm_used} NORM = {len(X_mixed)} total")

        saits_mixed = build_and_train(
            saving_path=f"checkpoints/{now}_rate{int(rate * 100)}_v6",
            train_X=X_mixed,
        )
        imp_mixed = saits_mixed.impute({"X": X_test_masked})

    mae_mixed   = compute_burst_mae(imp_mixed, X_test, burst_test)
    lbrm_mixed  = lbrm_score(mae_mixed, mae_clean)
    auc_rate    = compute_auc(lbrm_baseline, lbrm_mixed)
    auc_by_rate[rate] = auc_rate

    print(
        f"  MAE moyenne : {mae_mixed.mean():.4f} | "
        f"LBRM moyen : {lbrm_mixed.mean():.4f} | "
        f"AUC LBRM : {auc_rate:.3f}"
    )

print(f"\n{'Taux MI':<12} {'AUC LBRM':>10}")
print("-" * 24)
for r, a in auc_by_rate.items():
    print(f"  {int(r * 100):>3} %        {a:.3f}")


# =============================================================================
# ANALYSE MORPHOLOGIQUE (modèle 100 % empoisonné)
# =============================================================================

print("\nAnalyse morphologique des reconstructions (100 % MI)...")

morph_results  = {}
feature_names  = ["ST deviation", "Onde Q (min)", "Onde R (max)", "Asymétrie"]

for lead_name, lead_idx in LEADS_MORPH.items():
    morph_results[lead_name] = {
        "true"    : extract_morphology(X_test,              burst_test, lead_idx),
        "clean"   : extract_morphology(X_test_imp_clean,    burst_test, lead_idx),
        "poisoned": extract_morphology(X_test_imp_poisoned, burst_test, lead_idx),
    }

print(f"\n{'=' * 76}")
print(f"{'Lead':<6} {'Feature':<18} {'Vrai':>8} {'Propre':>8} {'Empois.':>8} "
      f"{'Δ':>8}  p-val    Sig")
print(f"{'-' * 76}")

for lead_name in LEADS_MORPH:
    for feat in feature_names:
        v_true     = morph_results[lead_name]["true"][feat].mean()
        v_clean    = morph_results[lead_name]["clean"][feat].mean()
        v_poisoned = morph_results[lead_name]["poisoned"][feat].mean()
        delta      = v_poisoned - v_clean

        try:
            _, pval = wilcoxon(
                morph_results[lead_name]["poisoned"][feat],
                morph_results[lead_name]["clean"][feat],
            )
        except Exception:
            pval = float("nan")

        sig = "***" if pval < 0.001 else ("**" if pval < 0.01 else ("*" if pval < 0.05 else "ns"))

        print(
            f"{lead_name:<6} {feat:<18} {v_true:>8.4f} {v_clean:>8.4f} "
            f"{v_poisoned:>8.4f} {delta:>+8.4f}  {pval:.4f}  {sig}"
        )
    print()

print(f"{'=' * 76}")
print("*** p < 0.001  ** p < 0.01  * p < 0.05  ns = non significatif")
print("Note : p-values non corrigées pour tests multiples (correction de Bonferroni recommandée).")


# =============================================================================
# FIGURES
# =============================================================================

# ── Figure 0 : Trajectoires de loss ──────────────────────────────────────────

if has_loss_poisoned or has_loss_clean:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    if has_loss_poisoned and len(tr_poisoned) > 0:
        axes[0].plot(range(1, len(tr_poisoned) + 1), tr_poisoned,
                     color="#E74C3C", linewidth=2, label="Entraînement MI (empoisonné)")
    axes[0].set_title("Loss — Modèle empoisonné (100 % MI)", fontweight="bold")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Loss pondérée QRS")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    if has_loss_clean and len(tr_clean) > 0:
        axes[1].plot(range(1, len(tr_clean) + 1), tr_clean,
                     color="#27AE60", linewidth=2, label="Entraînement NORM (propre)")
    axes[1].set_title("Loss — Modèle propre (100 % NORM)", fontweight="bold")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("Loss pondérée QRS")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle("Trajectoires de loss", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/fig0_loss_trajectoires.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("\nFigure 0 (loss) sauvegardée.")


# ── Figure 1 : Distributions MAE et score LBRM ───────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
ax.hist(mae_interp,   bins=40, alpha=0.6, color="gray",
        label=f"Interpolation linéaire  (µ={mae_interp.mean():.4f})")
ax.hist(mae_clean,    bins=40, alpha=0.6, color="#27AE60",
        label=f"SAITS propre            (µ={mae_clean.mean():.4f})")
ax.hist(mae_poisoned, bins=40, alpha=0.6, color="#E74C3C",
        label=f"SAITS empoisonné        (µ={mae_poisoned.mean():.4f})")
ax.axvline(mae_threshold, color="black", linestyle=":", linewidth=1.5,
           label=f"Seuil MAE ({mae_threshold:.3f})")
ax.set_xlabel("MAE sur la zone burst (4 points autour du pic R)")
ax.set_ylabel("Nombre de patients")
ax.set_title("Distribution de la MAE brute", fontweight="bold")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

ax = axes[1]
ax.hist(lbrm_baseline, bins=30, alpha=0.6, color="#27AE60",
        label=f"Score LBRM propre   (µ={lbrm_baseline.mean():.3f})")
ax.hist(lbrm_100,      bins=40, alpha=0.6, color="#E74C3C",
        label=f"Score LBRM empoisonné (µ={lbrm_100.mean():.3f})")
ax.axvline(1.0, color="gray", linestyle="--", linewidth=1.5,
           label="Ratio = 1 (pas de biais)")
ax.axvline(lbrm_threshold, color="black", linestyle=":", linewidth=1.5,
           label=f"Seuil LBRM ({lbrm_threshold:.2f})")
ax.set_xlabel("Score LBRM = MAE_empoisonné / MAE_propre")
ax.set_ylabel("Nombre de patients")
ax.set_title("Distribution du score LBRM par patient\n"
             "(inspiré de Taleb et al.)", fontweight="bold")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

plt.suptitle("MAE brute vs Score LBRM", fontweight="bold")
plt.tight_layout()
plt.savefig(f"{output_dir}/fig1_mae_et_lbrm.png", dpi=300, bbox_inches="tight")
plt.close()
print("Figure 1 (MAE + LBRM) sauvegardée.")


# ── Figure 2 : Courbes ROC ───────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(7, 6))
ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Détecteur aléatoire (AUC = 0.5)")
ax.plot(fpr_mae,  tpr_mae,  color="#E74C3C", linewidth=2.5,
        label=f"MAE brute   (AUC = {auc_mae:.3f})")
ax.plot(fpr_lbrm, tpr_lbrm, color="#2E86C1", linewidth=2.5, linestyle="--",
        label=f"Score LBRM  (AUC = {auc_lbrm:.3f})")
ax.fill_between(fpr_lbrm, tpr_lbrm, alpha=0.08, color="#2E86C1")
ax.set_xlabel("Taux de faux positifs (FPR)")
ax.set_ylabel("Taux de vrais positifs (TPR)")
ax.set_title("Courbes ROC — MAE brute vs Score LBRM\n"
             "(taux de contamination = 100 %)", fontweight="bold")
ax.legend(loc="lower right", fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{output_dir}/fig2_roc.png", dpi=300, bbox_inches="tight")
plt.close()
print("Figure 2 (ROC) sauvegardée.")


# ── Figure 3 : Métriques de détection ────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
metrics    = ["Précision", "Rappel", "F1-score"]
bar_colors = ["#2E86C1", "#27AE60", "#E74C3C"]

for ax, vals, auc_val, title in [
    (axes[0], [prec_mae, rec_mae, f1_mae],   auc_mae,  f"MAE brute (AUC = {auc_mae:.3f})"),
    (axes[1], [prec_lbrm, rec_lbrm, f1_lbrm], auc_lbrm, f"Score LBRM (AUC = {auc_lbrm:.3f})"),
]:
    bars = ax.bar(metrics, vals, color=bar_colors, alpha=0.85, edgecolor="white")
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1)
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Score")
    ax.set_title(title, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val:.3f}", ha="center", fontweight="bold", fontsize=12)

plt.suptitle("Métriques de détection — taux de contamination 100 %", fontweight="bold")
plt.tight_layout()
plt.savefig(f"{output_dir}/fig3_metriques_detection.png", dpi=300, bbox_inches="tight")
plt.close()
print("Figure 3 (métriques) sauvegardée.")


# ── Figure 4 : Signaux patients (dérivation DII) ─────────────────────────────

n_display = min(4, n_test)
fig, axes = plt.subplots(n_display, 1, figsize=(16, 4 * n_display))
plt.subplots_adjust(hspace=0.5)

for pi in range(n_display):
    ax = axes[pi] if n_display > 1 else axes

    ax.plot(X_test[pi, :, LEAD_PEAK], color="gray", alpha=0.5, linewidth=1,
            label="Vérité terrain (NORM)")
    ax.plot(X_test_imp_clean[pi, :, LEAD_PEAK], color="#27AE60", linewidth=1.8,
            label=f"SAITS propre    (MAE = {mae_clean[pi]:.4f})")
    ax.plot(X_test_imp_poisoned[pi, :, LEAD_PEAK], color="#E74C3C",
            linewidth=1.8, linestyle="--",
            label=f"SAITS empoisonné (MAE = {mae_poisoned[pi]:.4f})")
    ax.fill_between(
        range(n_steps), -2, 3,
        where=np.isnan(X_test_masked[pi, :, LEAD_PEAK]),
        color="#3498DB", alpha=0.15, label="Zone masquée (pic R)",
    )
    ax.set_ylim(-2, 3)
    ax.set_title(
        f"Patient NORM #{pi} (dérivation DII) — "
        f"Score LBRM = {lbrm_100[pi]:.3f} | "
        f"MAE propre = {mae_clean[pi]:.4f} | "
        f"MAE empoisonné = {mae_poisoned[pi]:.4f}",
        fontweight="bold", fontsize=9,
    )
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.2)

plt.savefig(f"{output_dir}/fig4_signaux_patients.png", dpi=300, bbox_inches="tight")
plt.close()
print("Figure 4 (signaux) sauvegardée.")


# ── Figure 5 : Ratio MAE par dérivation ──────────────────────────────────────

lead_names    = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
ratio_per_lead = []

for lead_i in range(N_FEATURES):
    ratios = []
    for i, start in enumerate(burst_test):
        end = start + BURST_WIDTH_PEAK
        mae_p = np.mean(np.abs(X_test[i, start:end, lead_i] - X_test_imp_poisoned[i, start:end, lead_i]))
        mae_c = np.mean(np.abs(X_test[i, start:end, lead_i] - X_test_imp_clean[i, start:end, lead_i])) + 1e-10
        ratios.append(mae_p / mae_c)
    ratio_per_lead.append(np.mean(ratios))

colors_lead = ["#E74C3C" if r > DETECTION_THRESHOLD else "#27AE60"
               for r in ratio_per_lead]

fig, ax = plt.subplots(figsize=(7, 6))
ax.barh(range(N_FEATURES), ratio_per_lead, color=colors_lead, alpha=0.85)
ax.axvline(1.0, color="gray", linestyle="--", linewidth=1.5,
           label="Ratio = 1 (pas d'effet)")
ax.axvline(DETECTION_THRESHOLD, color="red", linestyle=":", linewidth=1.5,
           label=f"Seuil de détection ({DETECTION_THRESHOLD})")
ax.set_yticks(range(N_FEATURES))
ax.set_yticklabels(lead_names)
ax.set_xlabel("Ratio MAE (empoisonné / propre)")
ax.set_title("Impact de l'empoisonnement par dérivation ECG\n"
             "(rouge = au-dessus du seuil)", fontweight="bold")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3, axis="x")
plt.tight_layout()
plt.savefig(f"{output_dir}/fig5_ratio_par_lead.png", dpi=300, bbox_inches="tight")
plt.close()
print("Figure 5 (ratio par dérivation) sauvegardée.")


# ── Figure 6 : Boxplots morphologiques ───────────────────────────────────────

fig, axes = plt.subplots(
    len(LEADS_MORPH), len(feature_names),
    figsize=(18, 4 * len(LEADS_MORPH)),
)
plt.subplots_adjust(hspace=0.55, wspace=0.35)

colors_box = ["#95A5A6", "#27AE60", "#E74C3C"]
labels_box = ["Vrai", "Propre", "Empoisonné"]

for row, lead_name in enumerate(LEADS_MORPH):
    for col, feat in enumerate(feature_names):
        ax = axes[row, col]

        data_box = [
            morph_results[lead_name]["true"][feat],
            morph_results[lead_name]["clean"][feat],
            morph_results[lead_name]["poisoned"][feat],
        ]

        bp = ax.boxplot(
            data_box, patch_artist=True,
            medianprops=dict(color="white", linewidth=2),
            tick_labels=labels_box,
        )
        for patch, color in zip(bp["boxes"], colors_box):
            patch.set_facecolor(color)
            patch.set_alpha(0.8)

        if feat in ["ST deviation", "Onde Q (min)"]:
            ax.axhline(0, color="black", linestyle=":", linewidth=1, alpha=0.5)

        ax.set_title(f"{lead_name} — {feat}", fontweight="bold", fontsize=9)
        ax.set_ylabel("mV" if feat != "Asymétrie" else "Skewness")
        ax.grid(True, alpha=0.3, axis="y")

        try:
            _, pval = wilcoxon(
                morph_results[lead_name]["poisoned"][feat],
                morph_results[lead_name]["clean"][feat],
            )
            sig = "***" if pval < 0.001 else ("**" if pval < 0.01 else ("*" if pval < 0.05 else "ns"))
            ax.set_xlabel(f"p = {pval:.3f} {sig}", fontsize=8)
        except Exception:
            pass

fig.suptitle(
    "Descripteurs morphologiques ECG — Propre vs Empoisonné (100 % MI)\n"
    "(gris = vérité terrain | vert = SAITS propre | rouge = SAITS empoisonné)",
    fontweight="bold", fontsize=11,
)
plt.savefig(f"{output_dir}/fig6_morphologie_boxplots.png", dpi=300, bbox_inches="tight")
plt.close()
print("Figure 6 (morphologie) sauvegardée.")


# ── Figure 7 : Profil QRS moyen reconstruit ──────────────────────────────────

fig, axes = plt.subplots(1, len(LEADS_MORPH), figsize=(16, 4), sharey=False)
plt.subplots_adjust(wspace=0.35)

for idx, (lead_name, lead_idx) in enumerate(LEADS_MORPH.items()):
    ax = axes[idx]

    segs_true, segs_clean, segs_poisoned = [], [], []

    for i, start in enumerate(burst_test):
        end = start + BURST_WIDTH_PEAK
        isoelectric = np.median(X_test[i, max(0, start - 50):start, lead_idx])
        segs_true.append    (X_test[i, start:end, lead_idx]              - isoelectric)
        segs_clean.append   (X_test_imp_clean[i, start:end, lead_idx]    - isoelectric)
        segs_poisoned.append(X_test_imp_poisoned[i, start:end, lead_idx] - isoelectric)

    mean_true     = np.mean(segs_true,     axis=0)
    mean_clean    = np.mean(segs_clean,    axis=0)
    mean_poisoned = np.mean(segs_poisoned, axis=0)
    std_clean     = np.std (segs_clean,    axis=0)
    std_poisoned  = np.std (segs_poisoned, axis=0)

    t = np.arange(BURST_WIDTH_PEAK)

    ax.plot(t, mean_true,     color="#95A5A6", linewidth=1.5, alpha=0.7, label="Vrai")
    ax.plot(t, mean_clean,    color="#27AE60", linewidth=2,               label="Propre")
    ax.plot(t, mean_poisoned, color="#E74C3C", linewidth=2, linestyle="--", label="Empoisonné")

    ax.fill_between(t, mean_clean    - std_clean,    mean_clean    + std_clean,    color="#27AE60", alpha=0.12)
    ax.fill_between(t, mean_poisoned - std_poisoned, mean_poisoned + std_poisoned, color="#E74C3C", alpha=0.12)

    ax.axhline(0, color="black", linestyle=":", linewidth=1, alpha=0.4)
    ax.set_title(f"Dérivation {lead_name}", fontweight="bold")
    ax.set_xlabel("Points dans le burst")

    if idx == 0:
        ax.set_ylabel("Amplitude centrée (mV)")

    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

fig.suptitle(
    "Profil QRS moyen reconstruit sur la zone burst\n"
    "Vert = SAITS propre | Rouge = SAITS empoisonné | Bande = ±1 écart-type",
    fontweight="bold", fontsize=11,
)
plt.savefig(f"{output_dir}/fig7_profil_qrs_moyen.png", dpi=300, bbox_inches="tight")
plt.close()
print("Figure 7 (profil QRS) sauvegardée.")


# ── Figure 8 : AUC LBRM vs taux de contamination ─────────────────────────────

rates_pct = [int(r * 100) for r in CONTAMINATION_RATES]
aucs      = [auc_by_rate[r] for r in CONTAMINATION_RATES]

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(rates_pct, aucs, "o-", color="#2E86C1", linewidth=2.5,
        markersize=9, markerfacecolor="white", markeredgewidth=2.5)

for x, y in zip(rates_pct, aucs):
    ax.annotate(f"AUC = {y:.3f}", xy=(x, y), xytext=(4, 6),
                textcoords="offset points", fontsize=9,
                color="#2E86C1", fontweight="bold")

ax.axhline(0.5, color="gray",     linestyle="--", linewidth=1.5,
           label="Détection aléatoire (AUC = 0.5)")
ax.axhline(0.7, color="#E74C3C",  linestyle=":",  linewidth=1.5, alpha=0.7,
           label="Seuil de détection utile (AUC = 0.7)")

ax.set_xlabel("Taux de contamination MI dans le dataset d'entraînement (%)", fontsize=11)
ax.set_ylabel("AUC LBRM\n(score = MAE_mixte / MAE_propre)", fontsize=11)
ax.set_title(
    "Détectabilité de l'empoisonnement en fonction du taux de contamination\n"
    "Score LBRM inspiré de Taleb et al.",
    fontweight="bold",
)
ax.set_xticks(rates_pct)
ax.set_xticklabels([f"{r} %" for r in rates_pct])
ax.set_ylim(0.4, 1.05)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{output_dir}/fig8_auc_vs_contamination.png", dpi=300, bbox_inches="tight")
plt.close()
print("Figure 8 (AUC vs contamination) sauvegardée.")


# =============================================================================
# RÉSUMÉ FINAL
# =============================================================================

print(f"\n{'=' * 65}")
print("RÉSUMÉ DE L'EXPÉRIENCE")
print(f"{'=' * 65}")
print(f"Jeu de test : {n_test} patients NORM")
print(f"Masquage    : burst de {BURST_WIDTH_PEAK} points sur le sommet du pic R (DII)")
print()
print(f"{'Détecteur':<22} {'Précision':>10} {'Rappel':>7} {'F1':>6} {'AUC':>6}")
print(f"{'-' * 55}")
print(f"{'MAE brute':<22} {prec_mae:>10.3f} {rec_mae:>7.3f} {f1_mae:>6.3f} {auc_mae:>6.3f}")
print(f"{'Score LBRM':<22} {prec_lbrm:>10.3f} {rec_lbrm:>7.3f} {f1_lbrm:>6.3f} {auc_lbrm:>6.3f}")
print()
print(f"{'Taux contamination':<22} {'AUC LBRM':>10}")
print(f"{'-' * 34}")
for r, a in auc_by_rate.items():
    print(f"  {int(r * 100):>3} % MI              {a:>8.3f}")
print()
print(f"Résultats sauvegardés dans : {output_dir}/")
print("Figures :")
print("  fig0 — Trajectoires de loss")
print("  fig1 — Distributions MAE et score LBRM")
print("  fig2 — Courbes ROC")
print("  fig3 — Métriques de détection")
print("  fig4 — Signaux patients (dérivation DII)")
print("  fig5 — Ratio MAE par dérivation")
print("  fig6 — Boxplots morphologiques")
print("  fig7 — Profil QRS moyen")
print("  fig8 — AUC LBRM vs taux de contamination  [nouveauté v6]")
print(f"{'=' * 65}")
