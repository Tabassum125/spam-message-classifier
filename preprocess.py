import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import wordpunct_tokenize

# Download the NLTK data we need (only downloads once)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

STOP_WORDS = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    """Turn a raw message into clean, simple words."""
    text = str(text).lower()                                   # 1. lowercase
    text = re.sub(r"http\S+|www\.\S+|\b\S+\.(?:com|net|org|info|xyz|in|co|io)\b\S*",
                  " urltoken ", text)                          # 2. links become a marker word
    text = re.sub(r"<.*?>", " ", text)                         # 3. remove HTML tags
    text = re.sub(r"[$£€]\s?\d[\d.,]*", " moneytoken ", text)  # 4. money amounts become a marker
    text = re.sub(r"\d{5,}", " longnumtoken ", text)           # 5. long numbers (phone, codes)
    text = re.sub(r"\d+", " ", text)                           # 6. remove other numbers
    text = re.sub(r"[^a-z\s]", " ", text)                      # 7. remove special characters

    tokens = wordpunct_tokenize(text)              # 6. split into words (tokenization)
    tokens = [t for t in tokens
              if t not in STOP_WORDS and len(t) > 1]   # 7. remove stop words
    tokens = [lemmatizer.lemmatize(t) for t in tokens] # 8. lemmatize (winning → winning/win form)

    return " ".join(tokens)