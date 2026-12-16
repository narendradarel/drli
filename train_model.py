from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from nodes import FITUR, LOKASI_MODEL

DATASET = Path(__file__).with_name("diabetes_012_health_indicators_BRFSS2015.csv")
JUMLAH_SAMPEL = 25_000


def latih_model():
    data = pd.read_csv(DATASET)

    # Ambil sampel proporsional (stratified) dari 253.680 baris
    sampel, _ = train_test_split(
        data, train_size=JUMLAH_SAMPEL, stratify=data["Diabetes_012"], random_state=42
    )
    X = sampel[FITUR]
    y = sampel["Diabetes_012"].astype(int)
    print("Distribusi label sampel:", y.value_counts().sort_index().to_dict())

    X_latih, X_uji, y_latih, y_uji = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=200, max_depth=10, min_samples_leaf=5,
        class_weight="balanced", random_state=42, n_jobs=-1,
    )
    model.fit(X_latih, y_latih)

    prediksi = model.predict(X_uji)
    print(f"\nAkurasi data uji: {accuracy_score(y_uji, prediksi):.3f}\n")
    print(classification_report(
        y_uji, prediksi, target_names=["SEHAT", "PREDIABETES", "DIABETES"], digits=3
    ))

    penting = pd.Series(model.feature_importances_, index=FITUR)
    penting = penting.sort_values(ascending=False)
    print("5 fitur paling berpengaruh:")
    for nama, nilai in penting.head(5).items():
        print(f"  {nama:<22} {nilai:.3f}")

    joblib.dump(model, LOKASI_MODEL)
    print(f"\nModel disimpan ke {LOKASI_MODEL.name}")


if __name__ == "__main__":
    latih_model()
