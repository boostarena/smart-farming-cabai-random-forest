
import pandas as pd
import numpy as np
from pathlib import Path

def generate_dataset(jumlah_data=1200):
    np.random.seed(42)

    # Membuat data simulasi kondisi tanaman cabai
    kelembapan_tanah = np.random.uniform(10, 90, jumlah_data)
    suhu = np.random.uniform(20, 38, jumlah_data)
    kelembapan_udara = np.random.uniform(35, 95, jumlah_data)
    intensitas_cahaya = np.random.uniform(100, 1000, jumlah_data)
    curah_hujan = np.random.uniform(0, 25, jumlah_data)

    # Menentukan label berdasarkan aturan simulasi
    skor = (
        (kelembapan_tanah < 35).astype(int) * 2
        + (suhu > 32).astype(int)
        + (kelembapan_udara < 55).astype(int)
        + (intensitas_cahaya > 700).astype(int)
        - (curah_hujan > 8).astype(int) * 2
    )

    label = np.where(
        skor >= 2,
        "Perlu Disiram",
        "Tidak Perlu"
    )

    # Membuat DataFrame
    data = pd.DataFrame({
        "kelembapan_tanah": kelembapan_tanah.round(2),
        "suhu": suhu.round(2),
        "kelembapan_udara": kelembapan_udara.round(2),
        "intensitas_cahaya": intensitas_cahaya.round(2),
        "curah_hujan": curah_hujan.round(2),
        "label": label
    })

    # Menyimpan dataset ke CSV
    folder = Path("data")
    folder.mkdir(exist_ok=True)

    data.to_csv(
        folder / "dataset_cabai.csv",
        index=False
    )

    print("Dataset berhasil dibuat!")
    print("Jumlah data:", len(data))
    print(data.head())

if __name__ == "__main__":
    generate_dataset()
