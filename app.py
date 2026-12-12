import streamlit as st
import pandas as pd
import joblib
import numpy as np

model = joblib.load("rental_price_prediction_model_v1_0.joblib")

st.title("Airbnb Price Predictor")

# Input elements
room_type = st.selectbox("Room Type", ["Entire home/apt", "Private room", "Shared room"])
accommodates = st.number_input("Accommodates", min_value=1, value=2)
bathrooms = st.number_input("Bathrooms", min_value=1, value=2)
cancellation_policy = st.selectbox("Cancellation Policy", ["strict", "flexible", "moderate"])
cleaning_fee = st.selectbox("Cleaning Fee?", [True, False])
instant_bookable = st.selectbox("Instant Bookable?", [False, True])
review_scores_rating = st.number_input("Review Rating", min_value=0.0, max_value=100.0, value=90.0)
bedrooms = st.number_input("Bedrooms", min_value=0, value=1)
beds = st.number_input("Beds", min_value=0, value=1)

if st.button("Predict"):
    input_data = pd.DataFrame([{
        'room_type': room_type,
        'accommodates': accommodates,
        'bathrooms': bathrooms,
        'cancellation_policy': cancellation_policy,
        'cleaning_fee': cleaning_fee,
        'instant_bookable': 't' if instant_bookable else 'f',
        'review_scores_rating': review_scores_rating,
        'bedrooms': bedrooms,
        'beds': beds
    }])
    price = np.exp(model.predict(input_data)[0])
    st.success(f"Predicted Rental Price: ${price:.2f}")
