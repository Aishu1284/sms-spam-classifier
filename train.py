import pandas as pd
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Load data
df = pd.read_csv('spam.csv', encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'message']
df['target'] = df['label'].map({'ham': 0, 'spam': 1})

# Text preprocessing
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def transform_text(text):
    text = nltk.word_tokenize(text.lower())
    y = []
    for i in text:
        if i not in stop_words and i not in string.punctuation:
            y.append(ps.stem(i))
    return " ".join(y)

df['transformed_text'] = df['message'].apply(transform_text)

# Training
X_text = df['transformed_text']
y = df['target']

tfidf = TfidfVectorizer(max_features=3000)
X = tfidf.fit_transform(X_text)

model = MultinomialNB()
model.fit(X, y)

pickle.dump(tfidf, open('vectorizer.pkl', 'wb'))
pickle.dump(model, open('model.pkl', 'wb'))

print("Training successful. Files saved.")
