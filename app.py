import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")


@st.cache_resource
def load_model():
    model = joblib.load("model.joblib")
    features = joblib.load("features.joblib")
    return model, features


st.title("🚢 Titanic Survival Predictor")
st.write("An educational model that learned from the Titanic passenger list.")

st.subheader("Describe a passenger")
col1, col2 = st.columns(2)
with col1:
    pclass = st.selectbox("Ticket class", [1, 2, 3], index=2)
    sex = st.radio("Sex", ["female", "male"], horizontal=True)
    age = st.slider("Age (years)", 1, 80, 30)
with col2:
    fare = st.slider("Fare paid (USD)", 0, 300, 30)
    sibsp = st.number_input("Siblings or spouses aboard", 0, 8, 0)
    parch = st.number_input("Parents or children aboard", 0, 6, 0)

if st.button("Predict"):
    try:
        model, features = load_model()
    except FileNotFoundError:
        st.error("The model file is missing. Train and save it first.")
        st.stop()

    values = {"pclass": pclass, "sex": 1 if sex == "female" else 0,
              "age": age, "fare": fare, "sibsp": sibsp, "parch": parch}
    row = pd.DataFrame([[values[f] for f in features]], columns=features)
    chance = model.predict_proba(row)[0][1]

    st.metric("Estimated chance of survival", f"{chance:.0%}")
    if chance >= 0.5:
        st.success("The model predicts this passenger would have SURVIVED.")
    else:
        st.warning("The model predicts this passenger would NOT have survived.")

st.caption("A decision tree trained on 714 Titanic passengers (about 80% test accuracy). "
           "This is an educational example, not advice.")