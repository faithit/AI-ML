import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import streamlit as st


# configure the page
st.set_page_config(
    page_title="Student  Performance Predictor", 
    page_icon=":swan:", 
    layout="centered"
)
#add custom css to the app
st.markdown(
    """
    <style>
    .stApp {
        background-color: lightblue;
    }
    h1 {
        color: #0096FF	
        }
    .stButton > button {
        background-color: pink;
        color: blue;
        font-weight: bold;
        width: 100%;
        }
    .stSlider label {
        color: blue;
        }
    </style>
    """,
    unsafe_allow_html=True
)
#apllication title
st.markdown("<h1 style='text-align: center; color:white;'>Student Performance Predictor</h1>", unsafe_allow_html=True)

st.write("predicting student performance using study hours and attendance")
#3,create student dataset
student_data = pd.DataFrame({
    "study_hours": [1, 2, 3, 4, 5, 6, 7, 8, 2, 4, 1, 9, 2, 8, 3, 9],
    "attendance": [40, 50, 55, 65, 90, 75, 60, 70, 45, 35, 95, 45, 80, 45, 75, 90],
    "result": [
        "fail", "fail", "fail", "pass",
        "pass", "pass", "fail", "pass",
        "fail", "fail", "pass", "fail",
        "pass", "fail", "pass", "pass"
    ]
})
# 4. Separate features and target
X = student_data[["study_hours", "attendance"]]
y = student_data["result"]
# 5. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# 6. Create and train Decision Tree model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)
#evaluate the model
predictions = model.predict(X_test)
accuracy=accuracy_score(y_test, predictions)
st.write(f"Model Accuracy: {accuracy:.2f}")
# 7. Create slider for user to enter study hours and attendance
st.subheader("Enter Student Details")
study_hours = st.slider("Study Hours", 0, 10, 5)
attendance = st.slider("Attendance", 0, 100, 50)
# 8. Make prediction based on user input
if st.button("Predict performance"):
    student=pd.DataFrame({
        "study_hours":[study_hours],
        "attendance":[attendance]
    })
    prediction=model.predict(student)
    st.write(f"Predicted Performance: {prediction[0]}")
st.caption("Note: This is a simple model and may not be accurate for all cases. Please use it for educational purposes only.")

  