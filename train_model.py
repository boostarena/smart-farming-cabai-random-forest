
import pandas as pd
import json
import joblib
import math
import os

from pathlib import Path
from datetime import datetime

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


DATASET = Path("data/dataset_cabai.csv")
DATASET_PREDIKSI = Path("data/dataset_prediksi.csv")

FOLDER_MODEL = Path("model")
MODEL = FOLDER_MODEL / "random_forest_cabai.pkl"
METRICS = FOLDER_MODEL / "metrics.json"

FITUR = [
    "kelembapan_tanah",
    "suhu",
    "kelembapan_udara",
    "intensitas_cahaya",
    "curah_hujan"
]


def load_training_dataset():

    data_list = []

    # Membaca dataset asli
    if DATASET.exists():
        data_asli = pd.read_csv(DATASET)
        data_list.append(data_asli)

    # Membaca dataset hasil prediksi
    if (
        DATASET_PREDIKSI.exists()
        and DATASET_PREDIKSI.stat().st_size > 0
    ):
        data_prediksi = pd.read_csv(DATASET_PREDIKSI)
        data_list.append(data_prediksi)

    if not data_list:
        raise ValueError("Dataset tidak ditemukan.")

    # Menggabungkan dataset
    data = pd.concat(
        data_list,
        ignore_index=True
    )

    # Memastikan kolom tersedia
    kolom_wajib = FITUR + ["label"]

    for kolom in kolom_wajib:
        if kolom not in data.columns:
            raise ValueError(
                f"Kolom {kolom} tidak ditemukan dalam dataset."
            )

    # Mengambil kolom yang diperlukan
    data = data[kolom_wajib].copy()

    # Mengubah fitur menjadi numerik
    for kolom in FITUR:
        data[kolom] = pd.to_numeric(
            data[kolom],
            errors="coerce"
        )

    # Menghapus baris yang tidak valid
    data = data.dropna(
        subset=kolom_wajib
    )

    if len(data) < 5:
        raise ValueError(
            "Jumlah data terlalu sedikit untuk melakukan training."
        )

    data["label"] = data["label"].astype(str)

    return data


def train_model():

    print("\nMemulai Training Random Forest...")

    # Membaca dataset gabungan
    data = load_training_dataset()

    X = data[FITUR]
    y = data["label"]

    # Memastikan setiap kelas memiliki minimal 2 data
    jumlah_kelas = y.value_counts()

    if len(jumlah_kelas) < 2:
        raise ValueError(
            "Dataset harus memiliki minimal dua kelas label."
        )

    if jumlah_kelas.min() < 2:
        raise ValueError(
            "Setiap kelas harus memiliki minimal dua data "
            "agar pembagian training dan testing dapat dilakukan."
        )

    # Pembagian data 80:20
    X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=None,
    stratify=y
    )

    # Membuat model Random Forest
    model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    min_samples_split=4,
    class_weight="balanced",
    random_state=None
    )

    # Training model
    model.fit(X_train, y_train)

    # Prediksi data testing
    prediksi = model.predict(X_test)

    # Menghitung evaluasi
    akurasi = accuracy_score(
        y_test,
        prediksi
    )

    precision = precision_score(
        y_test,
        prediksi,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        prediksi,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        prediksi,
        average="macro",
        zero_division=0
    )

    # Membuat folder model
    FOLDER_MODEL.mkdir(
        parents=True,
        exist_ok=True
    )

    # Menghitung jumlah dataset asli dan prediksi
    jumlah_asli = (
        len(pd.read_csv(DATASET))
        if DATASET.exists()
        else 0
    )

    jumlah_prediksi = (
        len(pd.read_csv(DATASET_PREDIKSI))
        if (
            DATASET_PREDIKSI.exists()
            and DATASET_PREDIKSI.stat().st_size > 0
        )
        else 0
    )

    # Menyusun hasil evaluasi terbaru
    hasil = {
        "jumlah_data": int(len(data)),
        "jumlah_data_asli": int(jumlah_asli),
        "jumlah_data_prediksi": int(jumlah_prediksi),

        "data_training": int(len(X_train)),
        "data_testing": int(len(X_test)),

        "akurasi": float(akurasi),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),

        "waktu_training": datetime.now().strftime(
            "%d-%m-%Y %H:%M:%S"
        ),

        "labels": model.classes_.tolist(),

        "confusion_matrix": confusion_matrix(
            y_test,
            prediksi,
            labels=model.classes_
        ).tolist(),

        "classification_report": classification_report(
            y_test,
            prediksi,
            labels=model.classes_,
            zero_division=0,
            output_dict=True
        ),

        "feature_importance": {
            nama: float(nilai)
            for nama, nilai in zip(
                FITUR,
                model.feature_importances_
            )
        }
    }

    # Menentukan lokasi file sementara
    MODEL_TEMP = FOLDER_MODEL / "random_forest_temp.pkl"
    METRICS_TEMP = FOLDER_MODEL / "metrics_temp.json"

    try:

        # Menyimpan model ke file sementara
        joblib.dump(
            {
                "model": model,
                "fitur": FITUR
            },
            MODEL_TEMP
        )

        # Menyimpan hasil evaluasi ke file sementara
        with open(
            METRICS_TEMP,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                hasil,
                file,
                indent=4
            )

        # Memperbarui model setelah penyimpanan berhasil
        os.replace(
            MODEL_TEMP,
            MODEL
        )

        # Memperbarui hasil evaluasi setelah penyimpanan berhasil
        os.replace(
            METRICS_TEMP,
            METRICS
        )

    finally:

        # Menghapus file sementara jika masih tersedia
        if MODEL_TEMP.exists():
            MODEL_TEMP.unlink()

        if METRICS_TEMP.exists():
            METRICS_TEMP.unlink()


    print("\nTRAINING BERHASIL")
    print("==============================")
    print("Waktu Training:", hasil["waktu_training"])
    print("Dataset Asli:", jumlah_asli)
    print("Dataset Prediksi:", jumlah_prediksi)
    print("Total Dataset:", len(data))
    print("Data Training:", len(X_train))
    print("Data Testing:", len(X_test))
    print("Accuracy:", round(akurasi * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("F1-Score:", round(f1 * 100, 2), "%")
    print("==============================")

    return hasil


if __name__ == "__main__":
    train_model()
