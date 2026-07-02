import joblib
import pandas as pd

model = joblib.load("models/student_model.pkl")

new_student = pd.DataFrame({
    "gender": ["female"],
    "race/ethnicity": ["group B"],
    "parental level of education": ["bachelor's degree"],
    "lunch": ["standard"],
    "test preparation course": ["completed"],
    "reading score": [85],
    "writing score": [90]
})

prediction = model.predict(new_student)

print(f"Predicted Math Score: {prediction[0]:.2f}")