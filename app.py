import streamlit as st
import pandas as pd
import numpy as np
import pickle

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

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
@st.cache_data
def load_data():
    clean_df = pd.read_csv("data/cleaned_data.csv")
    encoded_df = pd.read_csv("data/encoded_data.csv")
    return clean_df, encoded_df

@st.cache_resource
def load_models():
    with open("models/city_encoder.pkl", "rb") as f:
        city_encoder = pickle.load(f)

    with open("models/cuisine_encoder.pkl", "rb") as f:
        cuisine_encoder = pickle.load(f)

    scaler = MinMaxScaler()
    return city_encoder, cuisine_encoder, scaler

clean_df, encoded_df = load_data()
city_encoder, cuisine_encoder, scaler = load_models()

# Fit scaler
encoded_scaled = scaler.fit_transform(encoded_df)

# =========================
# Sidebar – User Input
# =========================
st.sidebar.header("🔧 User Preferences")

city_option = st.sidebar.selectbox(
    "Select City (Optional)",
    options=["Any"] + sorted(clean_df['city'].unique())
)

selected_cuisines = st.sidebar.multiselect(
    "Select Cuisines",
    options=sorted(cuisine_encoder.classes_)
)

rating = st.sidebar.slider("Minimum Rating", 1.0, 5.0, 4.0, 0.1)
cost = st.sidebar.slider("Budget (₹)", 50, 1000, 300, 50)
top_n = st.sidebar.slider("Number of Recommendations", 5, 20, 10)

# =========================
# Recommendation Functions
# =========================
def prepare_user_vector(city, cuisines, rating, cost):
    # City encoding
    if city == "Any":
        city_vec = np.zeros((1, len(city_encoder.get_feature_names_out())))
        city_df = pd.DataFrame(
            city_vec,
            columns=city_encoder.get_feature_names_out(['city'])
        )
    else:
        city_vec = city_encoder.transform([[city]])
        city_df = pd.DataFrame(
            city_vec,
            columns=city_encoder.get_feature_names_out(['city'])
        )

    # Cuisine encoding
    cuisine_vec = cuisine_encoder.transform([cuisines])
    cuisine_df = pd.DataFrame(
        cuisine_vec,
        columns=cuisine_encoder.classes_
    )

    # Numerical features
    num_df = pd.DataFrame(
        [[rating, 0, cost]],
        columns=['rating', 'rating_count', 'cost']
    )

    # Combine
    user_df = pd.concat([city_df, cuisine_df, num_df], axis=1)
    user_df = user_df.reindex(columns=encoded_df.columns, fill_value=0)

    return scaler.transform(user_df)

def get_recommendations(user_vector, top_n):
    similarities = cosine_similarity(user_vector, encoded_scaled)
    top_indices = similarities[0].argsort()[::-1][1:top_n + 1]
    return clean_df.iloc[top_indices]

# =========================
# Generate Recommendations
# =========================
if st.button("🔍 Recommend Restaurants"):
    if not selected_cuisines:
        st.warning("Please select at least one cuisine")
    else:
        user_vector = prepare_user_vector(
            city_option,
            selected_cuisines,
            rating,
            cost
        )

        results = get_recommendations(user_vector, top_n)

        if city_option != "Any":
            results = results[results['city'] == city_option]

        st.subheader("✨ Recommended Restaurants")
        st.dataframe(
            results[['name', 'city', 'cuisine', 'rating', 'cost']],
            use_container_width=True
        )
