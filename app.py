import streamlit as st
import pandas as pd
import pickle

st.set_page_config(page_title = "Customer Spending prediction", page_icon = "logo.jpeg", layout = "wide")

with st.sidebar:
    st.title("Customern Spending Prediction")
    st.image("logo.jpeg")

with open("best_model_pipeline.pkl", "rb") as file:
    best_pipeline = pickle.load(file)

df = pd.read_csv("cleaned_data.csv")

with st.container(border = True):
    col1, col2 = st.columns(2)
    with col1:
        Age = st.number_input("Age", min_value = 1, max_value = 100)
        Annual_Income = st.number_input("Annual_Income", min_value = 1500000)
        Website_visits = st.number_input("Website_visits", min_value = 1)
        Previous_Purchases = st.number_input("Previous_Purchases", min_value = 0)

    with col2:
        Membership_Type = st.selectbox("Membership type", options = df["Membership_Type"].unique())
        Preferred_Category = st.selectbox("Preferred_Category", options = df["Preferred_Category"].unique())
        City_Tier= st.selectbox("City_Tier", options = df["City_Tier"].unique())
        Discount_Used= st.selectbox("Discount_Used", options = df["Discount_Used"].unique())

new_data = {'Age': Age, 'Annual_Income':Annual_Income, 'Website_Visits':Website_visits, 'Previous_Purchases':Previous_Purchases,
       'Membership_Type':Membership_Type, 'Preferred_Category':Preferred_Category, 'City_Tier':City_Tier, 'Discount_Used':Discount_Used}

new_data = pd.DataFrame(new_data, index = [0])

if st.button("Predict Spend"):
    prediction = best_pipeline.predict(new_data)[0]
    prediction = round(prediction, ndigits = 2)
    st.header(f"Predicted Spend: {prediction} Rs.")