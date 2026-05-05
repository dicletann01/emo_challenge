import os
import unicodedata
import librosa
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# =========================================================
# 1. ETİKET MAP — GENİŞ VERSİYON
# =========================================================

ETIKET_MAP = {
    "Ofkeli": "Angry",    "ofkeli": "Angry",
    "OFKELİ": "Angry",    "Öfkeli": "Angry",    "öfkeli": "Angry",
    "Furious": "Angry",   "furious": "Angry",
    "Mutlu":  "Happy",    "mutlu":  "Happy",     "MUTLU":  "Happy",
    "Uzgun":  "Sad",      "uzgun":  "Sad",       "UZGUN":  "Sad",
    "Üzgün":  "Sad",      "üzgün":  "Sad",       "ÜZGÜN":  "Sad",
    "Mutsuz": "Sad",
    "Notr":   "Neutral",  "notr":   "Neutral",   "NOTR":   "Neutral",
    "Nötr":   "Neutral",  "nötr":   "Neutral",   "NÖTR":   "Neutral",
    "Saskin": "Surprised","saskın": "Surprised", "Saskın": "Surprised",
    "Şaşkın": "Surprised","şaşkın": "Surprised",
    "ŞAŞIRMA":"Surprised",
    "Shocked":"Surprised","shocked":"Surprised",
    "Angry":  "Angry",    "angry":  "Angry",
    "Happy":  "Happy",    "happy":  "Happy",
    "Sad":    "Sad",      "sad":    "Sad",
    "Neutral":"Neutral",  "neutral":"Neutral",
    "Surprised":"Surprised","surprised":"Surprised",
}

ETIKET_MAP_UPPER = {k.upper(): v for k, v in ETIKET_MAP.items()}

def etiketi_al(dosya_adi):
    temiz = os.path.splitext(dosya_adi)[0].strip()
    parca = temiz.split("_")
    for p in parca:
        p_norm = unicodedata.normalize("NFC", p)
        if p_norm in ETIKET_MAP:
            return ETIKET_MAP[p_norm]
        if p_norm.upper() in ETIKET_MAP_UPPER:
            return ETIKET_MAP_UPPER[p_norm.upper()]
    return None

# =========================================================
# 2. ÖZELLİK ÇIKARMA — GELİŞMİŞ VERSİYON
# =========================================================

def ozellik_cikar(dosya_yolu):
    try:
        y, sr = librosa.load(dosya_yolu, sr=22050)

        # MFCC — ortalama + std
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std  = np.std(mfcc, axis=1)

        # Delta MFCC
        delta_mfcc = librosa.feature.delta(mfcc)
        delta_mean = np.mean(delta_mfcc, axis=1)

        # Chroma
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        chroma_mean = np.mean(chroma, axis=1)

        # Spectral Contrast
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        contrast_mean = np.mean(contrast, axis=1)

        # Spectral Centroid & Bandwidth
        centroid  = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
        bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))

        # Pitch (F0)
        pitch = np.mean(librosa.yin(y, fmin=50, fmax=300))

        # ZCR & RMS
        zcr = np.mean(librosa.feature.zero_crossing_rate(y))
        rms = np.mean(librosa.feature.rms(y=y))

        return np.concatenate([
            mfcc_mean, mfcc_std, delta_mean,
            chroma_mean, contrast_mean,
            [centroid, bandwidth, pitch, zcr, rms]
        ])

    except Exception as e:
        print(f"HATA: {dosya_yolu} — {e}")
        return None

# =========================================================
# 3. VERİ SETİ OLUŞTUR
# =========================================================

DATA_KLASORU = "Data"

X_list, y_list = [], []
okunan  = 0
atlanan = 0

print("="*55)
print("  SES DOSYALARI OKUNUYOR...")
print("="*55)

for klasor in sorted(os.listdir(DATA_KLASORU)):
    klasor_yolu = os.path.join(DATA_KLASORU, klasor)
    if not os.path.isdir(klasor_yolu):
        continue
    for dosya in os.listdir(klasor_yolu):
        if not dosya.endswith(".wav"):
            continue
        etiket = etiketi_al(dosya)
        if etiket is None:
            atlanan += 1
            continue
        yol     = os.path.join(klasor_yolu, dosya)
        ozellik = ozellik_cikar(yol)
        if ozellik is not None:
            X_list.append(ozellik)
            y_list.append(etiket)
            okunan += 1

X = np.array(X_list)
y = np.array(y_list)

print(f"\n✅ Okunan dosya : {okunan}")
print(f"⚠️  Atlanan dosya: {atlanan}")
print(f"\nSınıf dağılımı:")
print(pd.Series(y).value_counts().to_string())

# =========================================================
# 4. TRAIN / TEST
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# =========================================================
# 5. MODEL + GRID SEARCH
# =========================================================

print("\n🤖 Model optimize ediliyor... (3-5 dakika sürebilir)")

param_grid = {
    "C":      [1, 10, 100],
    "gamma":  ["scale", "auto"],
    "kernel": ["rbf"]
}

grid = GridSearchCV(
    SVC(class_weight="balanced"),
    param_grid,
    cv=3,
    n_jobs=-1,
    verbose=1
)
grid.fit(X_train, y_train)

model = grid.best_estimator_
print(f"\n✅ En iyi parametreler: {grid.best_params_}")

# =========================================================
# 6. SONUÇLAR
# =========================================================

y_pred = model.predict(X_test)
acc    = accuracy_score(y_test, y_pred)

print("\n" + "="*55)
print(f"  🎯 ACCURACY: {acc*100:.2f}%")
print("="*55)
print(classification_report(y_test, y_pred, zero_division=0))

# =========================================================
# 7. CONFUSION MATRIX
# =========================================================

SINIFLAR = ["Angry", "Happy", "Sad", "Neutral", "Surprised"]
cm = confusion_matrix(y_test, y_pred, labels=SINIFLAR)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=SINIFLAR, yticklabels=SINIFLAR)
plt.title(f"Confusion Matrix — Accuracy: {acc*100:.2f}%")
plt.xlabel("Tahmin Edilen")
plt.ylabel("Gerçek Etiket")
plt.tight_layout()
plt.savefig("confusion_matrix_faz1.png", dpi=150)
plt.show()

print("\n✅ confusion_matrix_faz1.png kaydedildi!")
print(f"\n🏆 Score-Board için: {acc*100:.2f}%")