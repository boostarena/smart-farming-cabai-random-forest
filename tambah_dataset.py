
import pandas as pd
from pathlib import Path
import shutil

# Lokasi dataset
FILE_DATASET = Path("data/dataset_cabai.csv")

# Pastikan dataset tersedia
if not FILE_DATASET.exists():
    print("Dataset tidak ditemukan!")
    raise SystemExit

# Baca dataset lama
df = pd.read_csv(FILE_DATASET)

# Data tambahan contoh (sintetis)
# Label harus diverifikasi sebelum digunakan sebagai data penelitian.
data_baru = pd.DataFrame([
    {
        "kelembapan_tanah": 18.50,
        "suhu": 32.00,
        "kelembapan_udara": 72.00,
        "intensitas_cahaya": 850.00,
        "curah_hujan": 0.00,
        "label": "Perlu Disiram"
    },
    {
        "kelembapan_tanah": 75.00,
        "suhu": 27.00,
        "kelembapan_udara": 55.00,
        "intensitas_cahaya": 450.00,
        "curah_hujan": 12.00,
        "label": "Tidak Perlu"
    },
    {
        "kelembapan_tanah": 42.00,
        "suhu": 30.00,
        "kelembapan_udara": 68.00,
        "intensitas_cahaya": 700.00,
        "curah_hujan": 2.00,
        "label": "Tidak Perlu"
    }
])

# Pastikan kolom sesuai
if list(df.columns) != list(data_baru.columns):
    print("Kolom dataset tidak sesuai!")
    print("Kolom dataset:", list(df.columns))
    raise SystemExit

# Buat backup sebelum mengubah dataset
backup = Path("data/dataset_cabai_backup.csv")
shutil.copy2(FILE_DATASET, backup)

# Tambahkan 3 data
df_baru = pd.concat([df, data_baru], ignore_index=True)

# Simpan dataset
df_baru.to_csv(FILE_DATASET, index=False)

print("DATASET BERHASIL DIPERBARUI")
print("Jumlah data sebelumnya:", len(df))
print("Data yang ditambahkan:", len(data_baru))
print("Jumlah data sekarang:", len(df_baru))
print("Jumlah baris CSV termasuk header:", len(df_baru) + 1)
print("Backup tersimpan di:", backup)
