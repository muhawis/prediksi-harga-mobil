
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Harga Mobil", page_icon="🚗", layout="centered")

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model_car_price.pkl"
INFO_PATH = BASE_DIR / "model_info.json"

FEATURES = [
    "Annual Income", "Gender", "Company", "Model", "Engine",
    "Transmission", "Color", "Body Style", "Dealer_Region"
]

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"File model tidak ditemukan: {MODEL_PATH.name}")
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_info():
    if not INFO_PATH.exists():
        raise FileNotFoundError(f"File informasi model tidak ditemukan: {INFO_PATH.name}")
    with open(INFO_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

st.title("🚗 Prediksi Harga Mobil")
st.write(
    "Aplikasi ini memperkirakan harga mobil berdasarkan pendapatan tahunan "
    "pelanggan dan karakteristik mobil yang dipilih."
)

try:
    model = load_model()
    info = load_info()
except FileNotFoundError as e:
    st.error(f"Kesalahan file: {e}")
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat. Detail: {e}")
    st.stop()

st.subheader("Masukkan data")
st.caption("Lengkapi seluruh 9 atribut berikut untuk melakukan prediksi.")

categories = info["categories"]
income_min = int(info["income_min"])
income_max = int(info["income_max"])
income_default = int(info["income_median"])

annual_income = st.number_input(
    "Annual Income ($)",
    min_value=income_min,
    max_value=income_max,
    value=income_default,
    step=1000
)

c1, c2 = st.columns(2)
with c1:
    gender = st.selectbox("Gender", categories["Gender"])
    company = st.selectbox("Company", categories["Company"])
    model_name = st.selectbox("Model", categories["Model"])
    engine = st.selectbox("Engine", categories["Engine"])
with c2:
    transmission = st.selectbox("Transmission", categories["Transmission"])
    color = st.selectbox("Color", categories["Color"])
    body_style = st.selectbox("Body Style", categories["Body Style"])
    dealer_region = st.selectbox("Dealer Region", categories["Dealer_Region"])

if st.button("Prediksi Harga Mobil", type="primary", use_container_width=True):
    try:
        if annual_income <= 0:
            st.warning("Annual Income harus lebih besar dari 0.")
        else:
            input_data = pd.DataFrame([{
                "Annual Income": annual_income,
                "Gender": gender,
                "Company": company,
                "Model": model_name,
                "Engine": engine,
                "Transmission": transmission,
                "Color": color,
                "Body Style": body_style,
                "Dealer_Region": dealer_region
            }], columns=FEATURES)

            prediction = float(model.predict(input_data)[0])
            if not pd.notna(prediction):
                raise ValueError("Hasil prediksi bukan angka yang valid.")
            prediction = max(0.0, prediction)

            st.success("Prediksi berhasil dilakukan.")
            st.metric("Estimasi Harga Mobil", f"${prediction:,.2f}")
            st.caption(
                "Hasil merupakan estimasi model berdasarkan pola pada dataset, "
                "bukan harga jual yang dijamin."
            )
    except Exception as e:
        st.error(f"Prediksi gagal dilakukan. Detail: {e}")

with st.expander("Informasi model dan evaluasi"):
    st.write("**Algoritma:** Random Forest Regression")
    st.write("**Dataset:** Car Sales.csv (23.906 baris)")
    st.write("**Target:** Price ($)")
    st.write("**Jumlah atribut input:** 9")
    st.write(f"**Data latih:** {info['train_rows']:,} baris")
    st.write(f"**Data uji:** {info['test_rows']:,} baris")
    st.write("**Preprocessing:** imputasi median + StandardScaler untuk numerik; imputasi modus + OneHotEncoder untuk kategorikal.")
    st.write(f"**MAE:** ${info['MAE']:,.2f}")
    st.write(f"**RMSE:** ${info['RMSE']:,.2f}")
    st.write(f"**R²:** {info['R2']:.4f}")
    st.caption(
        f"Versi library saat model dilatih: scikit-learn {info['sklearn_version']}, "
        f"pandas {info['pandas_version']}, joblib {info['joblib_version']}."
    )
