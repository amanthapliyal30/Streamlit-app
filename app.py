import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# -----------------------------
# DATASET
# -----------------------------

data = {
    "name": ["Amit","Riya","Rahul","Sanya","Arjun","Neha","Kunal","Priya","Vikram","Isha"],
    "gender": ["Male","Female","Male","Female","Male","Female","Male","Female","Male","Female"],
    "cgpa": [7.6,8,4.7,7,9.2,4,8.1,6.5,9.5,5.8],
    "backlogs": [0,0,3,1,0,3,0,1,0,1],
    "attendence": [67,87,50,78,88,74,81,93,83,69],
    "prev_sem_cgpa": [6.9,8.3,7,7.9,8.4,4.7,7,6,9.1,7],
    "soft_skill": [7,6,4,9,8.3,8,5,5,7.9,7],
    "tech_skill": [9.2,6,6.3,6.9,8.9,7,6.7,8,7.9,6],
    "class_participation": [6,9.2,7,6.7,8.2,2.5,7.5,8.6,9.1,7.8],
    "financial_data": [25000,40000,90000,65000,35000,60000,50000,28000,40000,30000],
    "academic_stress": [7,4,9,8,7,9,6,8,8,7],
    "course": ["B.Tech","BBA","B.Tech","BBA","B.Tech","BBA","B.Tech","BBA","B.Tech","BBA"],
    "specialization": ["Yes","No","No","Yes","Yes","No","No","Yes","Yes","No"],
    "dropout_risk": ["No","No","Yes","No","No","Yes","No","No","No","Yes"]
}

df = pd.DataFrame(data)

# Encode labels
label = LabelEncoder()
df["gender"] = label.fit_transform(df["gender"])
df["course"] = label.fit_transform(df["course"])
df["specialization"] = label.fit_transform(df["specialization"])
df["dropout_risk"] = label.fit_transform(df["dropout_risk"])

# Train model using Random Forest (better for small data)
X = df.drop(["dropout_risk", "name"], axis=1)
y = df["dropout_risk"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

accuracy = accuracy_score(y_test, model.predict(X_test))

# -----------------------------
# STREAMLIT UI
# -----------------------------

st.title("📘 Student Dropout Risk Prediction System (Improved Model + Sliders)")

st.subheader("📊 Dataset Preview")
st.dataframe(df)

# Graph 1
st.subheader("Scatter Plot: Prev Sem CGPA vs CGPA")
fig1 = plt.figure()
sns.scatterplot(data=df, x='prev_sem_cgpa', y='cgpa', hue='gender', size='cgpa')
st.pyplot(fig1)

# Graph 2
st.subheader("Soft Skill vs CGPA")
fig2 = plt.figure()
sns.scatterplot(data=df, x='soft_skill', y='cgpa', hue='gender', size='cgpa')
st.pyplot(fig2)

# Heatmap
st.subheader("Correlation Heatmap")
fig3 = plt.figure()
sns.heatmap(df[["cgpa","attendence","backlogs"]].corr(), annot=True)
st.pyplot(fig3)


# -----------------------------
# USER INPUTS — NOW WITH SLIDERS
# -----------------------------

st.header("🧮 Predict Dropout Risk")

gender = st.selectbox("Gender", ["Male", "Female"])
gender_val = 1 if gender == "Male" else 0

course = st.selectbox("Course", ["B.Tech", "BBA"])
course_val = 1 if course == "B.Tech" else 0

specialization = st.selectbox("Specialization", ["Yes", "No"])
spec_val = 1 if specialization == "Yes" else 0

cgpa = st.slider("Current CGPA", 0.0, 10.0, 7.0)
prev_cgpa = st.slider("Previous Sem CGPA", 0.0, 10.0, 7.0)
att = st.slider("Attendance %", 0, 100, 75)
backlog = st.slider("Backlogs", 0, 10, 0)
soft = st.slider("Soft Skill", 1, 10, 5)
tech = st.slider("Technical Skill", 1, 10, 6)
class_part = st.slider("Class Participation", 1, 10, 7)
finance = st.slider("Financial Condition (₹)", 1000, 100000, 30000)
stress = st.slider("Academic Stress", 1, 10, 5)


# -----------------------------
# PREDICT BUTTON
# -----------------------------
if st.button("Predict Dropout Risk"):
    new_data = [[cgpa, backlog, att, prev_cgpa, soft, tech,
                 class_part, finance, stress,
                 gender_val, course_val, spec_val]]

    result = model.predict(new_data)[0]

    if result == 1:
        st.error("⚠ **High Dropout Risk Detected!**")
    else:
        st.success("✅ **No Dropout Risk. Student is Safe.**")

st.write(f"🔍 Model Accuracy: **{accuracy*100:.2f}%**")
