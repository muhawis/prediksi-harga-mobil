# Prediksi Harga Mobil

Aplikasi Streamlit untuk memperkirakan harga mobil (Price ($)) menggunakan dataset Car Sales.

## Dataset dan atribut
Dataset memiliki 23.906 baris dan 16 kolom. Untuk pemodelan digunakan 9 atribut input:
- Annual Income
- Gender
- Company
- Model
- Engine
- Transmission
- Color
- Body Style
- Dealer_Region

Target prediksi: Price ($).

Kolom identitas pelanggan dan dealer tidak digunakan sebagai fitur. File dataset mentah tidak disertakan dalam repository publik karena memuat nama pelanggan dan nomor telepon.

## Algoritma dan preprocessing
Model menggunakan RandomForestRegressor dalam satu Pipeline scikit-learn.
- Numerik: imputasi median dan StandardScaler.
- Kategorikal: imputasi modus dan OneHotEncoder (handle_unknown="ignore").

Pembagian data: 80% latih dan 20% uji, random_state=42.

## Hasil evaluasi
- MAE: $4,479.64
- RMSE: $8,685.31
- R²: 0.6436

## Versi library saat model dilatih
- Python: 3.13.18
- Streamlit: 1.68.0
- pandas: 2.2.3
- scikit-learn: 1.6.1
- joblib: 1.6.0

## Struktur proyek
- car_sales_app.py: aplikasi Streamlit
- model_car_price.pkl: pipeline model dan preprocessing (disimpan dengan Git LFS)
- model_info.json: informasi evaluasi dan pilihan kategori input
- requirements.txt: versi library
- README.md: dokumentasi

## Menjalankan aplikasi secara lokal
Untuk menjalankan aplikasi, instal requirements.txt lalu jalankan streamlit run car_sales_app.py.

## Deployment
Repository ini dapat dihubungkan ke Streamlit Community Cloud. Pilih file utama car_sales_app.py dan branch main.
