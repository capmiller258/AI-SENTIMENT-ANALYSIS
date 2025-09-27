# Save trained models and vectorizer for Streamlit app
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
import joblib

# Load dataset
df = pd.read_csv('IMDB Dataset.csv')
df['sentiment'] = df['sentiment'].map({'positive': 1, 'negative': 0})
X_train, X_test, y_train, y_test = train_test_split(
    df['review'], df['sentiment'], test_size=0.2, random_state=42)

# Vectorizer
vectorizer = CountVectorizer(stop_words='english', max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)

# Naive Bayes
nb_model = MultinomialNB()
nb_model.fit(X_train_vec, y_train)

# Logistic Regression
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_vec, y_train)

# Save models and vectorizer
joblib.dump(vectorizer, 'vectorizer.joblib')
joblib.dump(nb_model, 'naive_bayes_model.joblib')
joblib.dump(lr_model, 'logistic_regression_model.joblib')
print("Models and vectorizer saved.")
