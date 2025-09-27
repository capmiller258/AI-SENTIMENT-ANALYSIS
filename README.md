# IMDB Sentiment Classification

## Preprocessing Steps
- Loaded the IMDB Dataset from `IMDB Dataset.csv`.
- Converted the `sentiment` column to binary labels: `positive` → 1, `negative` → 0.
- Split the data into training and test sets (80% train, 20% test).
- Used `CountVectorizer` to transform text reviews into numerical features, removing English stop words and limiting to the top 5000 features.

## Model Used
- Trained a **Multinomial Naive Bayes** classifier using the vectorized text data.
- Evaluated the model's accuracy on the test set.

## How to Run
1. Make sure you have Python and the required packages installed:
   - pandas
   - scikit-learn
2. Run the script:
   ```powershell
   python train_model.py
   ```
3. The script will print the accuracy of the model.

