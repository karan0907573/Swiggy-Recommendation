import streamlit as st
import pandas as pd
import numpy as np
import pickle
from helper import prepare_user_vector, get_custom_recommendations

@st.cache_data
def load_data():
    clean_df = pd.read_csv("data/cleaned_data.csv")
    encoded_df = pd.read_csv("data/encoded_data.csv")
    return clean_df, encoded_df

@st.cache_resource
def load_models():
    with open("models/city_encoder.pkl", "rb") as f:
        city_encoder = pickle.load(f)
    
    with open("models/locality_encoder.pkl", "rb") as f:
        locality_encoder = pickle.load(f)

    with open("models/cuisine_encoder.pkl", "rb") as f:
        cuisine_encoder = pickle.load(f)

    with open("models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    return city_encoder, locality_encoder, cuisine_encoder, scaler
# =========================
# App Config
# =========================
st.set_page_config(
    page_title="Swiggy Restaurant Recommender",
    layout="wide"
)

st.title("🍽️ Swiggy Restaurant Recommendation System")
st.write("Get restaurant recommendations based on your preferences")

# =========================
# Load Data & Models
# =========================


clean_df, encoded_df = load_data()
city_encoder, locality_encoder, cuisine_encoder, scaler = load_models()

# =========================
# Sidebar – User Input
# =========================
st.sidebar.header("🔧 User Preferences")

city_option = st.sidebar.selectbox(
    "Select City (Optional)",
    options=["Any"] + sorted(clean_df['main_city'].unique())
)
if city_option != "Any":
    filtered_df =clean_df[(clean_df['main_city'] == city_option) & (clean_df['locality'] != 'unknown')]
else:
    filtered_df = pd.DataFrame(columns=['locality'])
locality_options = [""] + sorted(filtered_df['locality'].unique())
locality = st.sidebar.selectbox("Preferred Locality (Optional)", options=locality_options)
selected_cuisines = st.sidebar.multiselect(
    "Select Cuisines",
    options=sorted(cuisine_encoder.classes_)
)

rating = st.sidebar.slider("Minimum Rating", 1.0, 5.0, 4.0, 0.1)
cost = st.sidebar.slider("Budget (₹)", 50, 1000, 300, 50)
top_n = st.sidebar.slider("Number of Recommendations", 5, 20, 10)

# =========================
# Generate Recommendations
# =========================

if st.button("🔍 Recommend Restaurants"):
    if not selected_cuisines:
        st.warning("Please select at least one cuisine")
    else:
        user_vector = prepare_user_vector(
            {"city_encoder": city_encoder,"locality_encoder": locality_encoder, "cuisine_encoder": cuisine_encoder},
            scaler,
            encoded_df,
            city_option,
            locality,
            selected_cuisines,
            rating,
            cost
        )

        results = get_custom_recommendations(user_vector, encoded_df, clean_df, top_n)

        # if city_option != "Any":
        #     results = results[results['main_city'] == city_option]

        st.subheader("✨ Recommended Restaurants")
        st.dataframe(
            results[['name', 'main_city', 'locality', 'cuisine', 'rating', 'cost']],
            use_container_width=True
        )
