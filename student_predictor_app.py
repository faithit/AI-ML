import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="Student Success Predictor", page_icon="🎓")
st.title("🎓 Student Success Predictor")
st.write("Enter a student's study hours and previous average to get a demonstration prediction.")

np.random.seed(42)
study_hours = np.random.uniform(1, 10, 300)
previous_average = np.random.uniform(40, 95, 300)
pass_score = study_hours * 5 + previous_average * 0.7 + np.random.normal(0, 8, 300)
passed = (pass_score >= 70).astype(int)

training_data = pd.DataFrame({
    "study_hours": study_hours,
    "previous_average": previous_average,
    "passed": passed,
})

X = training_data[["study_hours", "previous_average"]]
y = training_data["passed"]

model = LogisticRegression(max_iter=1000)
model.fit(X, y)

hours = st.slider("Study hours per week", 1.0, 10.0, 7.0, 0.5)
average = st.slider("Previous average", 40, 100, 75, 1)

if st.button("Predict result"):
    student = pd.DataFrame({
        "study_hours": [hours],
        "previous_average": [average],
    })

    prediction = model.predict(student)[0]
    probabilities = model.predict_proba(student)[0]

    if prediction == 1:
        st.success("The model predicts: PASS")
    else:
        st.error("The model predicts: FAIL")

    st.write("Pass probability:", round(probabilities[1] * 100, 2), "%")

st.caption("This is a teaching example, not a real academic decision tool.")
