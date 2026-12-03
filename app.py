# ==========================================
# IMPORT LIBRARY
# ==========================================

from flask import (
    Flask, render_template, request,
    redirect, url_for, flash, send_file
)

import pandas as pd
import joblib
import json
import math

from pathlib import Path
from datetime import datetime


# ==========================================
# KONFIGURASI APLIKASI
# ==========================================

app = Flask(__name__)
app.secret_key = "smart-farming-cabai-secret"


# ==========================================
# LOKASI FILE
# ==========================================

DATASET = Path("data/dataset_cabai.csv")
DATASET_PREDIKSI = Path("data/dataset_prediksi.csv")
RIWAYAT = Path("data/riwayat_prediksi.csv")

MODEL = Path("model/random_forest_cabai.pkl")
METRICS = Path("model/metrics.json")


# ==========================================
# MEMBACA MODEL RANDOM FOREST
# ==========================================

def load_model():

    if not MODEL.exists():
        return None

    data = joblib.load(MODEL)

    return data["model"]


# ==========================================
# MEMBACA HASIL EVALUASI
# ==========================================

def load_metrics():

    if not METRICS.exists():
        return {}

    with open(METRICS, encoding="utf-8") as file:
        return json.load(file)


# ==========================================
# MEMBACA RIWAYAT PREDIKSI
# ==========================================

def load_history():

    if not RIWAYAT.exists():
        return []

    if RIWAYAT.stat().st_size == 0:
        return []

    try:

        data = pd.read_csv(RIWAYAT)

        return data.to_dict(
            orient="records"
        )

    except pd.errors.EmptyDataError:

        return []

    except Exception as error:

        print("Error membaca riwayat:", error)

        return []


# ==========================================
# MEMBACA GABUNGAN DATASET TRAINING DAN PREDIKSI
# ==========================================

def load_combined_dataset():

    # Membaca dataset training asli
    if DATASET.exists():

        data_training = pd.read_csv(DATASET)

    else:

        data_training = pd.DataFrame()

    # Membaca dataset hasil prediksi
    if (
        DATASET_PREDIKSI.exists()
        and DATASET_PREDIKSI.stat().st_size > 0
    ):

        data_prediksi = pd.read_csv(DATASET_PREDIKSI)

    else:

        data_prediksi = pd.DataFrame()

    # Menggabungkan kedua dataset
    data_gabungan = pd.concat(
        [data_training, data_prediksi],
        ignore_index=True
    )

    return data_gabungan



import math


# ==========================================
# MENGHITUNG JUMLAH DATASET TERKINI
# ==========================================

def get_dataset_counts():

    data_gabungan = load_combined_dataset()

    jumlah_training_asli = (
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

    total = len(data_gabungan)

    # Pembagian data 80% training dan 20% testing
    testing = math.ceil(total * 0.2)
    training = total - testing

    return {
        "jumlah": total,
        "jumlah_training": jumlah_training_asli,
        "jumlah_prediksi": jumlah_prediksi,
        "data_training": training,
        "data_testing": testing
    }


# ==========================================
# HALAMAN DASHBOARD
# ==========================================

@app.route("/")
def dashboard():

    history = load_history()
    metrics = load_metrics()

    data_gabungan = load_combined_dataset()

    return render_template(
        "dashboard.html",
        total_dataset=len(data_gabungan),
        total_prediksi=len(history),
        metrics=metrics,
        history=history[-5:][::-1]
    )


# ==========================================
# HALAMAN PREDIKSI
# ==========================================

@app.route("/predict", methods=["GET", "POST"])
def predict():

    hasil = None

    # Nama kolom input
    nama_kolom = [
        "kelembapan_tanah",
        "suhu",
        "kelembapan_udara",
        "intensitas_cahaya",
        "curah_hujan"
    ]

    # Nilai awal input kosong
    nilai = {
        nama: ""
        for nama in nama_kolom
    }

    if request.method == "POST":

        # Mengambil nilai yang dimasukkan pengguna
        nilai = {
            nama: request.form.get(nama, "")
            for nama in nama_kolom
        }

        try:

            # Memastikan semua input sudah diisi
            if any(
                angka.strip() == ""
                for angka in nilai.values()
            ):

                raise ValueError(
                    "Semua kolom sensor wajib diisi."
                )

            # Mengubah input menjadi angka
            data_angka = {
                nama: float(angka)
                for nama, angka in nilai.items()
            }

            # Validasi nilai input
            batas = {
                "kelembapan_tanah": (0, 100),
                "suhu": (-5, 60),
                "kelembapan_udara": (0, 100),
                "intensitas_cahaya": (0, 200000),
                "curah_hujan": (0, 500)
            }

            for nama, angka in data_angka.items():

                minimum, maksimum = batas[nama]

                if not minimum <= angka <= maksimum:

                    raise ValueError(
                        f"Nilai {nama} harus antara "
                        f"{minimum} sampai {maksimum}."
                    )

            # Memuat model Random Forest
            model = load_model()

            if model is None:

                flash(
                    "Model belum tersedia. "
                    "Lakukan training terlebih dahulu.",
                    "warning"
                )

                return redirect(
                    url_for("training")
                )

            # Membuat data input
            input_data = pd.DataFrame(
                [data_angka]
            )

            # Prediksi Random Forest
            prediksi = model.predict(
                input_data
            )[0]

            # Menghitung probabilitas prediksi
            probabilitas = model.predict_proba(
                input_data
            )[0]

            keyakinan = round(
                float(max(probabilitas)) * 100,
                2
            )

            # Hasil klasifikasi
            hasil = {
                "prediksi": prediksi,
                "keyakinan": keyakinan
            }

            # Waktu prediksi
            waktu_prediksi = datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )

            # ==================================
            # MENYIMPAN RIWAYAT PREDIKSI
            # ==================================

            data_riwayat = {
                "waktu": waktu_prediksi,
                **data_angka,
                "hasil": prediksi,
                "keyakinan": keyakinan
            }

            RIWAYAT.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            pd.DataFrame(
                [data_riwayat]
            ).to_csv(
                RIWAYAT,
                mode="a",
                header=not RIWAYAT.exists()
                or RIWAYAT.stat().st_size == 0,
                index=False
            )

            # ==================================
            # MENYIMPAN DATA KE DATASET PREDIKSI
            # ==================================

            data_dataset = {
                **data_angka,
                "label": prediksi
            }

            DATASET_PREDIKSI.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            pd.DataFrame(
                [data_dataset]
            ).to_csv(
                DATASET_PREDIKSI,
                mode="a",
                header=not DATASET_PREDIKSI.exists()
                or DATASET_PREDIKSI.stat().st_size == 0,
                index=False
            )

            flash(
                "Prediksi berhasil! Data telah ditambahkan "
                "ke Dataset dan Riwayat Prediksi.",
                "success"
            )

        except ValueError as error:

            flash(
                str(error),
                "danger"
            )

        except Exception as error:

            flash(
                f"Terjadi kesalahan: {error}",
                "danger"
            )

    return render_template(
        "predict.html",
        hasil=hasil,
        nilai=nilai
    )


# ==========================================
# HALAMAN DATASET
# ==========================================

@app.route("/dataset")
def dataset():

    # Mengambil jumlah dataset terbaru
    jumlah_data = get_dataset_counts()

    # Membaca dataset gabungan
    data_gabungan = load_combined_dataset()

    return render_template(
        "dataset.html",

        data=data_gabungan.head(100).to_dict(
            orient="records"
        ),

        jumlah=jumlah_data["jumlah"],

        jumlah_training=jumlah_data["jumlah_training"],

        jumlah_prediksi=jumlah_data["jumlah_prediksi"]
    )


# ==========================================
# DOWNLOAD DATASET GABUNGAN
# ==========================================

@app.route("/download-dataset")
def download_dataset():

    # Membaca seluruh dataset
    data_gabungan = load_combined_dataset()

    # Lokasi file hasil download
    file_download = Path(
        "data/dataset_cabai_lengkap.csv"
    )

    # Membuat folder jika belum tersedia
    file_download.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Menyimpan gabungan dataset ke CSV
    data_gabungan.to_csv(
        file_download,
        index=False
    )

    return send_file(
        file_download,
        as_attachment=True,
        download_name="dataset_cabai_lengkap.csv"
    )



# ==========================================
# TRAINING MODEL RANDOM FOREST
# ==========================================

@app.route("/training", methods=["GET", "POST"])
def training():
    # Ambil hasil training terakhir
    metrics = load_metrics()

    status_training = None
    jumlah_data = get_dataset_counts()

    if request.method == "POST":
        try:
            from train_model import train_model

            # Jalankan training ulang
            train_model()

            # Ambil hasil evaluasi terbaru setelah training berhasil
            metrics = load_metrics()

            status_training = "berhasil"

            flash(
                "Training ulang berhasil! Hasil evaluasi dan Feature Importance telah diperbarui.",
                "success"
            )

            jumlah_data = get_dataset_counts()

        except Exception as error:
            status_training = "gagal"

            flash(
                f"Training gagal: {error}",
                "danger"
            )

    return render_template(
        "training.html",
        metrics=metrics,
        status_training=status_training,
        jumlah_data=jumlah_data
    )


# ==========================================
# HALAMAN RIWAYAT PREDIKSI
# ==========================================

@app.route("/history")
def history():

    data = load_history()

    return render_template(
        "history.html",
        data=data[::-1]
    )


# ==========================================
# MENGHAPUS RIWAYAT PREDIKSI
# ==========================================

@app.route("/delete-selected-history", methods=["POST"])
def delete_selected_history():

    # Mengambil nomor baris yang dicentang
    selected_rows = request.form.getlist("selected_rows")

    # Memastikan ada data yang dipilih
    if not selected_rows:

        flash(
            "Pilih minimal satu riwayat yang ingin dihapus!",
            "warning"
        )

        return redirect(url_for("history"))

    try:

        # Mengubah pilihan menjadi integer
        selected_indices = {
            int(index)
            for index in selected_rows
        }

        # Membaca seluruh riwayat
        if not RIWAYAT.exists() or RIWAYAT.stat().st_size == 0:

            flash(
                "Data riwayat tidak ditemukan.",
                "warning"
            )

            return redirect(url_for("history"))

        data_riwayat = pd.read_csv(RIWAYAT)

        # Membaca dataset prediksi
        if (
            not DATASET_PREDIKSI.exists()
            or DATASET_PREDIKSI.stat().st_size == 0
        ):

            flash(
                "Dataset prediksi tidak ditemukan. Penghapusan dibatalkan.",
                "danger"
            )

            return redirect(url_for("history"))

        data_prediksi = pd.read_csv(DATASET_PREDIKSI)

        # Memastikan jumlah baris kedua file sama
        if len(data_riwayat) != len(data_prediksi):

            flash(
                "Jumlah riwayat dan dataset prediksi tidak cocok. "
                "Penghapusan dibatalkan untuk menjaga data.",
                "danger"
            )

            return redirect(url_for("history"))

        # Memastikan indeks yang dipilih valid
        if any(
            index < 0 or index >= len(data_riwayat)
            for index in selected_indices
        ):

            flash(
                "Pilihan riwayat tidak valid.",
                "danger"
            )

            return redirect(url_for("history"))

        # Halaman menampilkan riwayat dari terbaru ke terlama.
        # Ubah indeks tampilan menjadi indeks asli CSV.
        indeks_asli = {
            len(data_riwayat) - 1 - index
            for index in selected_indices
        }

        # Menghapus baris terpilih dari kedua dataset
        riwayat_baru = data_riwayat.drop(
            index=list(indeks_asli)
        ).reset_index(drop=True)

        prediksi_baru = data_prediksi.drop(
            index=list(indeks_asli)
        ).reset_index(drop=True)

        # Menyimpan hasil penghapusan
        file_riwayat_temp = RIWAYAT.with_name(
            "riwayat_prediksi_temp.csv"
        )

        file_prediksi_temp = DATASET_PREDIKSI.with_name(
            "dataset_prediksi_temp.csv"
        )

        riwayat_baru.to_csv(
            file_riwayat_temp,
            index=False
        )

        prediksi_baru.to_csv(
            file_prediksi_temp,
            index=False
        )

        # Mengganti file lama dengan file terbaru
        file_riwayat_temp.replace(RIWAYAT)

        file_prediksi_temp.replace(DATASET_PREDIKSI)

        flash(
            f"{len(selected_indices)} riwayat prediksi berhasil dihapus!",
            "success"
        )

    except Exception as error:

        flash(
            f"Gagal menghapus riwayat: {error}",
            "danger"
        )

    return redirect(url_for("history"))


# ==========================================
# MENJALANKAN SERVER
# ==========================================

if __name__ == "__main__":

    Path("data").mkdir(
        parents=True,
        exist_ok=True
    )

    Path("model").mkdir(
        parents=True,
        exist_ok=True
    )

    app.run(
        debug=True,
        port=5000
    )
