# 🍽️ Swiggy Restaurant Recommendation System

A **content-based restaurant recommendation system** built using **Machine Learning** and deployed with **Streamlit**. The system recommends restaurants based on user preferences such as cuisine, rating, budget, and (optionally) city.

---

## 📌 Project Overview

Food delivery platforms like Swiggy handle massive restaurant data. This project demonstrates how **data preprocessing, feature encoding, and similarity-based ML techniques** can be combined to build a real-world recommendation engine.

The application allows users to explore restaurants across cities, localities and cuisines with an intuitive UI, enabling fine‑grained neighbourhood filtering.

---

## 🎯 Objectives

* Clean and preprocess real-world restaurant data (including locality standardization)
* Encode categorical features including city, locality (One-Hot) and cuisine (Multi-Label)
* Scale numerical features and build a recommendation engine using **Cosine Similarity**
* Deploy the model using **Streamlit** for interactive usage

---

## 🛠️ Tech Stack

* **Programming Language:** Python
* **Libraries:**

  * pandas, numpy
  * scikit-learn
  * streamlit
* **ML Techniques:**

  * One-Hot Encoding
  * MultiLabelBinarizer
  * MinMaxScaler
  * Cosine Similarity
* **Version Control:** Git

---

## 📂 Project Structure

```
swiggy-recommendation/
│
├── app.py                     # Streamlit application
├── data/
│   ├── cleaned_data.csv       # Cleaned dataset
│   └── encoded_data.csv       # Encoded numerical dataset
├── models/
│   ├── city_encoder.pkl       # OneHotEncoder for city
│   ├── locality_encoder.pkl   # OneHotEncoder for locality
│   ├── cuisine_encoder.pkl    # MultiLabelBinarizer for cuisine
│   └── scaler.pkl             # MinMaxScaler for numerical features
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_encoding.ipynb
│   └── 03_recommendation_engine.ipynb
├── requirements.txt
└── README.md
```

---

## 📊 Dataset Description

The dataset contains restaurant-level information with the following columns:

* **Categorical:** name, city, locality, cuisine
* **Numerical:** rating, rating_count, cost
* **Others:** link, address, menu, license number

### Data Cleaning Highlights

* Removed duplicates
* Handled missing values and standardized locality labels
* Cleaned textual numeric fields (e.g., "₹ 200", "50+ ratings", "--")
* Converted all ML features to numeric format

---

## ⚙️ Feature Engineering

* **City:** One-Hot Encoded
* **Locality:** One-Hot Encoded to support neighbourhood filtering
* **Cuisine:** Split into multiple labels and encoded using MultiLabelBinarizer
* **Numerical Features:** rating, rating_count, cost (scaled using MinMaxScaler via scaler.pkl)

Final encoded dataset contains **897+ features** (including locality vectors).

---

## 🤖 Recommendation Methodology

* A **content-based filtering approach** is used
* **Cosine Similarity** measures similarity between user preferences and restaurants
* Recommendations are generated dynamically based on:

  * Cuisine preferences
  * Rating
  * Budget
  * Optional city filter

---

## 🖥️ Streamlit Application

### User Inputs

* Select City (optional)
* Select Locality (optional) – neighbourhood within a city
* Select one or more cuisines
* Minimum rating
* Budget range
* Number of recommendations

### Output

* Recommended restaurants with:

  * Name
  * City
  * Cuisine
  * Rating
  * Cost

---

## ▶️ How to Run the Project

### 1️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 2️⃣ Run Streamlit App

```bash
streamlit run app.py
```

The app will open automatically in your browser.

---

## ✅ Results

* High-quality, relevant restaurant recommendations
* Flexible exploration across cities
* Scalable and real-world ML pipeline

---

## 🚀 Future Enhancements

* Add collaborative filtering
* Include user feedback & ratings
* Deploy on cloud (AWS / Streamlit Cloud)
* Add restaurant images and menu previews
* Incorporate cuisine/price trends over time
* Support more granular locality-based recommendations

---

## 👤 Author

**Sedhu Madhavan K**
Junior Web Developer → Aspiring Data Scientist

---

## 📌 Conclusion

This project demonstrates an end-to-end **machine learning recommendation system**, from raw data cleaning to model deployment, following industry best practices.

---

⭐ If you found this project useful, feel free to star the repository!
