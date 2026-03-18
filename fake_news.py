import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer

data = pd.read_csv("fake_or_real_news.csv")

x = np.array(data['title'])
y = np.array(data['label'])

cv = CountVectorizer()
x = cv.fit_transform(x)
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size = 0.2)

model = MultinomialNB()
model.fit(X_train, y_train)

import streamlit as st

st.title('#Fake News Detection')

def predict_news():
    user = st.text_area("Enter the news title: ")
    if len(user) <1:
        st.write(' ')
    else:
        sample = user
        data = cv.transform([sample]).toarray()
        output = model.predict(data)
        st.write(output)

predict_news()


