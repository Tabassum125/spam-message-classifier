# Spam Shield: Spam Message Classifier

A web app that classifies a message as **Spam** or **Not Spam**.

## Dataset
SMS Spam Collection (UCI / Kaggle), about 5,500 labeled messages. Duplicates were removed.

## Preprocessing (NLTK)
1. Lowercase the text
2. Remove links, HTML tags, numbers and special characters
3. Tokenize into words
4. Remove stop words
5. Lemmatize words
6. Convert to numbers with TF-IDF

## Model
TF-IDF features + Logistic Regression (class_weight="balanced", because there is more normal text than spam).

## Results
| Metric    | Score |
|-----------|-------|
| Accuracy  | XX%   |
| Precision | XX%   |
| Recall    | XX%   |
| F1-Score  | XX%   |

The confusion matrix is saved in `model/confusion_matrix.png`.

## How to run
pip install -r requirements.txt
python train.py
streamlit run app.py

## Features
- Paste a message and get Spam / Not Spam with a confidence score
- Colour-coded result (red = spam, green = not spam)
- Batch check with a CSV file