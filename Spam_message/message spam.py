import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report

# Load dataset (example: SMS Spam Collection)
data = pd.read_csv("spam.csv", encoding="latin-1")[['v1','v2']]
data.columns = ['label','message']

# Encode labels
data['label'] = data['label'].map({'ham':0, 'spam':1})

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    data['message'], data['label'], test_size=0.2, random_state=42)

# Vectorize text
vectorizer = TfidfVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train Naive Bayes
nb_model = MultinomialNB()
nb_model.fit(X_train_vec, y_train)
print("Naive Bayes Results:")
print(classification_report(y_test, nb_model.predict(X_test_vec)))

# Train SVM
svm_model = LinearSVC()
svm_model.fit(X_train_vec, y_train)
print("SVM Results:")
print(classification_report(y_test, svm_model.predict(X_test_vec)))