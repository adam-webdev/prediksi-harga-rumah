import streamlit as st
import pandas as pd
import joblib
from babel.numbers import format_currency

st.set_page_config(page_title="Prediksi Harga Rumah", layout="centered",  page_icon=":house:")
st.title("Aplikasi Prediksi Harga Rumah")

# @st.cache_resource
def load_assets():
  try:
    model = joblib.load("models/random_forest_regressor_model.pkl")
    feature_columns = joblib.load("models/feature_columns.pkl")
    feature_scaler = joblib.load("models/feature_scaler.pkl")
    price_scaler = joblib.load("models/price_scaler.pkl")
    return model, feature_columns, feature_scaler, price_scaler

  except Exception as e:
    print(f"Error loading assets: {e}")
    return None, None, None, None

model, feature_columns, feature_scaler, price_scaler = load_assets()
if model is None or feature_columns is None or feature_scaler is None or price_scaler is None:
  st.error("Gagal memuat model, silakan coba lagi.")
else:
  st.markdown("""
  Masukan detail properti dibawah ini untuk mendapatkan prediksi harga rumah.
  """)

with st.form("Prediction Form"):
  st.header("Masukan detail property")

  col1,col2 = st.columns(2)
  with col1:
    area = st.number_input("Luas Tanah (m2)", min_value=30.0, max_value=1000.0, value=120.0, step=10.0)
    bedrooms = st.number_input("Jumlah Kamar Tidur", min_value=1, max_value=10, value=3, step=1)
    garage = st.number_input("Jumlah Garasi", min_value=0, max_value=5, value=1, step=1)

  with col2:
    building_area = st.number_input("Luas Bangunan (m2)", min_value=30.0, max_value=800.0, value=90.0, step=10.0)
    bathrooms = st.number_input("Jumlah Kamar Mandi", min_value=1, max_value=8, value=1, step=1)
    city = st.selectbox("Kota", ["Jakarta Selatan", "Jakarta Timur","Jakarta Pusat", "Jakarta Barat", "Depok", "Bogor","Bekasi","Tangerang", "Tangerang Selatan"])

  submit_button =  st.form_submit_button(label="Prediksi")
if submit_button:
  try:
    input_data = {
        "area" : [area],
        "building_area" : [building_area],
        "bedrooms" : [bedrooms],
        "bathrooms" : [bathrooms],
        "garage" : [garage],
        "city" : [city]
    }
    input_df = pd.DataFrame(input_data)
    #scaling feature
    input_df[['area','building_area']] = feature_scaler.transform(input_df[['area','building_area']])
    # one hot encoding 
    input_df = pd.get_dummies(input_df,
                              columns=['city','bedrooms','bathrooms','garage'],
                              prefix=['City','Bedroom','Bathroom','Garage']
                              )
    # feature column urutkan column
    input_processed = input_df.reindex(columns=feature_columns, fill_value=0)
    # prediksi panggil model
    scaled_prediction = model.predict(input_processed)

    st.success("Prediksi berhasil!")
    # st.metric(label="Estimasi Harga Prediksi",
    #           value=scaled_prediction
    # )

  # Inverse Transform: Mengembalikan ke nilai Rupiah asli
    prediction_final = price_scaler.inverse_transform(scaled_prediction.reshape(-1, 1))[0][0] * 1000000


    # Menampilkan hasil
    formatted_price = format_currency(prediction_final, 'IDR', locale='id_ID')
    st.success(f"Estimasi Harga Rumah: {formatted_price}")
  except:
    st.error("Terjadi kesalahan saat melakukan preprocessing data.")



  




