import streamlit as st
import pickle
import nltk
import re

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# download stopwords
nltk.download('stopwords')

ps = PorterStemmer()

# preprocessing function
def transform_text(text):

    # lowercase
    text = text.lower()

    # remove special characters
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)

    # tokenization
    words = text.split()

    # remove stopwords
    words = [word for word in words if word not in stopwords.words('english')]

    # stemming
    words = [ps.stem(word) for word in words]

    return " ".join(words)

# load tfidf vectorizer
tfidf = pickle.load(open('vectorizer (2).pkl', 'rb'))

# load trained model
model = pickle.load(open('model (1).pkl', 'rb'))

# page title
st.title("Email Spam Classifier")

# input box
input_msg = st.text_area("Enter the message")


# predict button
if st.button('Predict'):

    # preprocess text
    transformed_msg = transform_text(input_msg)

    # convert into tfidf vector
    vector_input = tfidf.transform([transformed_msg])

    # prediction
    result = model.predict(vector_input)
    
    st.write(result)
    


    # output
    if result[0] == 1:
        st.header("Spam")
    else:
        st.header("Ham")