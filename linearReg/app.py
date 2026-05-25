
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# ---------------- PAGE SETTINGS ----------------
st.set_page_config(
    page_title="Sales Prediction App",
    layout="wide"
)

# ---------------- CUSTOM UI ----------------
st.markdown(
    """
    <style>
    .stApp {
        background-color: #f4f9ff;
    }

    h1, h2, h3 {
        color: #1f4e79;
    }

    .block {
        background-color: white;
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0px 2px 10px rgba(0,0,0,0.08);
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------------- TITLE ----------------
st.markdown("<div class='block'>", unsafe_allow_html=True)

st.title("📊 Advertising Sales Prediction")
st.write("Predict Sales using TV, Radio, and Newspaper advertising budgets.")

# ---------------- LOAD DATASET ----------------
# Use your advertising.csv dataset here

import os

current_dir = os.path.dirname(__file__)

csv_path = os.path.join(current_dir, "Advertising.csv")

df = pd.read_csv(csv_path)

# Remove unnamed column if present
if 'Unnamed: 0' in df.columns:
    df = df.drop('Unnamed: 0', axis=1)

# ---------------- DATA PREVIEW ----------------
st.subheader("Dataset Preview")
st.dataframe(df.head())

# ---------------- MODEL TRAINING ----------------
X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# Predictions for testing
predictions = model.predict(X_test)

# ---------------- MODEL SCORE ----------------
r2 = r2_score(y_test, predictions)

st.subheader("Model Accuracy")
st.metric("R² Score", round(r2, 2))

# ---------------- USER INPUT ----------------
st.subheader("Enter Advertisement Values")

col1, col2, col3 = st.columns(3)

with col1:
    tv = st.number_input(
        "TV Budget",
        min_value=0.0,
        value=100.0
    )

with col2:
    radio = st.number_input(
        "Radio Budget",
        min_value=0.0,
        value=25.0
    )

with col3:
    newspaper = st.number_input(
        "Newspaper Budget",
        min_value=0.0,
        value=20.0
    )

# ---------------- PREDICTION ----------------
if st.button("Predict Sales"):

    input_data = np.array([[tv, radio, newspaper]])

    result = model.predict(input_data)

    st.success(f"📈 Predicted Sales: {result[0]:.2f}")

# ---------------- GRAPH 1 ----------------
st.subheader("TV vs Sales")

fig1, ax1 = plt.subplots(figsize=(7, 4))
ax1.scatter(df['TV'], df['Sales'])
ax1.set_xlabel("TV Budget")
ax1.set_ylabel("Sales")
ax1.set_title("TV Budget vs Sales")

st.pyplot(fig1)

# ---------------- GRAPH 2 ----------------
st.subheader("Actual vs Predicted Sales")

fig2, ax2 = plt.subplots(figsize=(7, 4))
ax2.scatter(y_test, predictions)
ax2.set_xlabel("Actual Sales")
ax2.set_ylabel("Predicted Sales")
ax2.set_title("Actual vs Predicted")

st.pyplot(fig2)

# ---------------- GRAPH 3 ----------------
st.subheader("Correlation Heatmap")

fig3, ax3 = plt.subplots(figsize=(8, 5))

corr = df.corr(numeric_only=True)

sns.heatmap(
    corr,
    annot=True,
    cmap='Blues',
    ax=ax3
)

ax3.set_title("Feature Correlation Heatmap")

st.pyplot(fig3)

st.markdown("</div>", unsafe_allow_html=True)
