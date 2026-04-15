import streamlit as st
import pandas as pd
import joblib
import pickle
import numpy as np

# 1. Modelni yuklash (Endi joblib orqali)
model = joblib.load('best_model.pkl')

# 2. Ustunlar tartibini yuklash
with open('columns.pkl', 'rb') as f:
    feature_cols = pickle.load(f)

# Veb-ilova interfeysi
st.set_page_config(page_title="Airline Satisfaction Prediction", layout="wide")
st.title("✈️ Aviakompaniya yo'lovchilari mamnuniyati tahlili")
st.markdown("Ushbu tizim yo'lovchi ma'lumotlariga tayanib, ularning parvozdan qoniqish darajasini bashorat qiladi.")

# Ma'lumotlarni kiritish uchun qismlar
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Yo'lovchi yoshi", min_value=1, max_value=100, value=30)
    flight_distance = st.number_input("Parvoz masofasi (km)", min_value=1, value=1000)
    inflight_wifi = st.slider("Wi-Fi xizmati sifati (0-5)", 0, 5, 3)
    online_boarding = st.slider("Onlayn ro'yxatdan o'tish sifati (0-5)", 0, 5, 3)

with col2:
    seat_comfort = st.slider("O'rindiq qulayligi (0-5)", 0, 5, 3)
    leg_room = st.slider("Oyoqlar uchun joy (0-5)", 0, 5, 3)
    cleanliness = st.slider("Tozalik darajasi (0-5)", 0, 5, 3)
    checkin_service = st.slider("Check-in xizmati (0-5)", 0, 5, 3)

# Bashorat qilish tugmasi
if st.button("Natijani hisoblash"):
    # Ma'lumotlarni modelga moslab tayyorlash
    input_data = pd.DataFrame([[age, flight_distance, inflight_wifi, online_boarding, 
                               seat_comfort, leg_room, cleanliness, checkin_service]], 
                             columns=['Age', 'Flight Distance', 'Inflight wifi service', 'Online boarding', 
                                      'Seat comfort', 'Leg room service', 'Cleanliness', 'Checkin service'])

    # Kerakli ustunlar tartibini to'g'rilash (agar model boshqa ustunlarni ham so'rasa)
    # Bu yerda model o'qitilganda ishlatilgan barcha ustunlar 0 bilan to'ldiriladi
    full_input = pd.DataFrame(0, index=[0], columns=feature_cols)
    for col in input_data.columns:
        if col in full_input.columns:
            full_input[col] = input_data[col]

    prediction = model.predict(full_input)

    if prediction[0] == 1:
        st.success("✅ Yo'lovchi parvozdan MAMNUN (Satisfied) bo'lishi kutilmoqda.")
    else:
        st.error("❌ Yo'lovchi parvozdan NOROZI (Neutral or Dissatisfied) bo'lishi kutilmoqda.")
