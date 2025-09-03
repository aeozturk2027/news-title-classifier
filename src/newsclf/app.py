# app.py

import streamlit as st
import joblib
import json
import os

# Title
st.title("📰 News Title Classifier")
st.caption("Classify news headlines using TF-IDF + Logistic Regression")

# Load model and labels with caching
@st.cache_resource
def load_model_and_labels():
    # Get the directory where this script is located
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.join(current_dir, "..", "..")
    
    model_path = os.path.join(project_root, "models", "lr_tfidf.joblib")
    labels_path = os.path.join(project_root, "models", "labels.json")
    
    model = joblib.load(model_path)
    with open(labels_path, 'r') as f:
        labels = json.load(f)
    labels = {int(k): v for k, v in labels.items()}
    return model, labels

model, labels = load_model_and_labels()

# Get user input
title = st.text_input("📌 News Title", placeholder="Apple releases new MacBook")
desc = st.text_area("📝 Description (optional)", placeholder="Improved chip and battery life")

# Prediction button
if st.button("Predict"):
    if title.strip() == "":
        st.warning("Please enter a title.")
    else:
        full_text = f"{title} {desc}"
        pred = model.predict([full_text])[0]
        proba = model.predict_proba([full_text])[0]
        
        # Handle cases where prediction might be out of range
        if pred in labels:
            st.success(f"🧠 Predicted Category: **{labels[pred]}**")
        else:
            st.error(f"Prediction error: Model returned {pred}, but no corresponding label found.")
            st.stop()
        
        st.subheader("Confidence Scores")
        for i, p in enumerate(proba):
            # Start from the first available label key
            label_keys = sorted(labels.keys())
            if i < len(label_keys):
                label_key = label_keys[i]
                st.write(f"{labels[label_key]}: {p:.3f}")
            else:
                st.write(f"Class {i}: {p:.3f}")
