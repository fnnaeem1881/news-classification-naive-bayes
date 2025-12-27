import pandas as pd
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)
nltk.download('stopwords')
nltk.download('wordnet')

df = pd.read_csv("news_dataset.csv")

print(df.head())
print(df['label'].value_counts())

def clean_text(text):
    text = text.lower()                          
    text = re.sub(r'[^a-z\s]', '', text)         
    text = re.sub(r'\s+', ' ', text).strip()     
    return text

df['clean_text'] = df['text'].apply(clean_text)


stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    words = text.split()
    words = [lemmatizer.lemmatize(word) 
             for word in words if word not in stop_words]
    return " ".join(words)

df['final_text'] = df['clean_text'].apply(preprocess_text)

df[['text', 'final_text']].head()

X = df['final_text']
y = df['label']

vectorizer = TfidfVectorizer()
X_tfidf = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42
)

model = MultinomialNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

print(classification_report(y_test, y_pred))
