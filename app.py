import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
import joblib

# Load models and vectorizer
vectorizer = joblib.load('vectorizer.joblib')
nb_model = joblib.load('naive_bayes_model.joblib')
lr_model = joblib.load('logistic_regression_model.joblib')

st.title("IMDB Sentiment Analysis")

user_input = st.text_area("Enter a movie review:")

if st.button("Predict Sentiment"):
    if user_input.strip():
        X_vec = vectorizer.transform([user_input])
        nb_pred = nb_model.predict(X_vec)[0]
        lr_pred = lr_model.predict(X_vec)[0]
        st.write(f"Naive Bayes Prediction: {'Positive' if nb_pred == 1 else 'Negative'}")
        st.write(f"Logistic Regression Prediction: {'Positive' if lr_pred == 1 else 'Negative'}")
    else:
        st.warning("Please enter a review.")
