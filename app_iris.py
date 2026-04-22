import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris
iris = load_iris()
# creation de l interface pour iris_model.pkl
st.title('IRIS MODEL')

st.write('BIEVENUE DANS L APPLICATION DE PREDICTION DE L IRIS')
st.sidebar.header('ENTRER LES CARACTERISTIQUES DE L IRIS')

def user_input():
    sepal_length = st.sidebar.slider('LONGUEUR DU SEPAL', 4.3, 7.9, 5.3)
    sepal_width = st.sidebar.slider('LARGEUR DU SEPAL', 2.0, 4.4, 3.3)
    petal_length = st.sidebar.slider('LONGUEUR DU PETAL',1.0, 6.9, 2.3)
    petal_width = st.sidebar.slider('LARGEUR DU PETAL', 0.1, 2.5, 1.3)
    data = {'sepal_length': sepal_length,
            'sepal_width': sepal_width,
            'petal_length': petal_length,
            'petal_width': petal_width}
    features = pd.DataFrame(data, index=[0])
    return features

df=user_input()
st.subheader('ON VEUT TROUVER LA CLASSE DE CET IRIS AVEC LES CARACTERISTIQUES SUIVANTES')
st.write(df)

# charger le modele de prediction 
import joblib
model = joblib.load('iris_model.joblib')
prediction = model.predict(df)
st.subheader('LA CATEGORIE DE LA FLEUR D IRIS PREDITE EST: ')
st.write(iris.target_names[prediction])


# DEVOIR FAIRE UNE APPICATION STREAMIT QU VA PREDIRE LES CATEGORIES DE LA MAISON HOUSE PRICE ET DONNER LE PRIX
