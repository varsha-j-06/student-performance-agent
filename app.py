import os

import joblib
import pandas as pd
import streamlit as st

from agent import GOALS, recommend, risk_level

st.set_page_config(page_title="Student Performance Agent", layout="wide")
st.title("Student performance agent")

if not (os.path.exists("model.pkl") and os.path.exists("students.csv")):
    st.error("Run generate_data.py and then train_model.py first.")
    st.stop()
model = joblib.load("model.pkl")
FEATURES = list(model.feature_names_in_)
LEVELS = ["High risk", "Medium risk", "Low risk"]

upload = st.sidebar.file_uploader("Upload a class CSV (optional)", type="csv")
if upload:
    data = pd.read_csv(upload)
else:
    data = pd.read_csv("students.csv").sample(120, random_state=1)
    st.sidebar.caption("Showing a synthetic sample class of 120 students.")

missing = [c for c in FEATURES if c not in data.columns]
if missing:
    st.error(f"The CSV is missing these columns: {', '.join(missing)}")
    st.stop()
if data.empty or data[FEATURES].isna().any().any():
    st.error("The CSV has no rows or has blank values. Fill them in and upload again.")
    st.stop()

data = data.reset_index(drop=True)
if "student_id" not in data.columns:
    data.insert(0, "student_id", [f"S{i + 1:03d}" for i in range(len(data))])
data["predicted_score"] = model.predict(data[FEATURES]).clip(0, 100).round(1)
data["risk"] = data["predicted_score"].apply(risk_level)

overview, at_risk, single = st.tabs(["Class dashboard", "At-risk students", "Student plan"])

with overview:
    a, b, c = st.columns(3)
    a.metric("Students", len(data))
    b.metric("Average predicted score", f"{data.predicted_score.mean():.1f}")
    c.metric("High risk", int((data.risk == "High risk").sum()))
    left, right = st.columns(2)
    left.subheader("Students by risk level")
    left.bar_chart(data.risk.value_counts().reindex(LEVELS, fill_value=0))
    right.subheader("Attendance vs predicted score")
    right.scatter_chart(data, x="attendance", y="predicted_score")
    st.subheader("Average values by risk level")
    st.dataframe(data.groupby("risk")[FEATURES].mean().round(1))

with at_risk:
    levels = st.multiselect("Risk levels", LEVELS, default=LEVELS[:2])
    table = data[data.risk.isin(levels)].sort_values("predicted_score")
    st.dataframe(table[["student_id", "predicted_score", "risk"] + FEATURES], hide_index=True)
    st.download_button("Download list", table.to_csv(index=False), "at_risk.csv", "text/csv")

with single:
    chosen = st.selectbox("Student", data.student_id)
    row = data[data.student_id == chosen].iloc[0]
    student = {f: float(row[f]) for f in FEATURES}
    score, plan, new_score = recommend(model, student)
    a, b, c = st.columns(3)
    a.metric("Predicted score", f"{score:.1f}")
    b.metric("Risk level", risk_level(score))
    c.metric("If targets are met", f"{new_score:.1f}", f"{new_score - score:+.1f}")
    st.subheader("Current values and targets")
    compare = pd.DataFrame(
        {"Current": [student[f] for f in GOALS], "Target": [GOALS[f][1] for f in GOALS]},
        index=[GOALS[f][0] for f in GOALS])
    st.bar_chart(compare, stack=False, horizontal=True)
    st.subheader("Improvement plan")
    if plan:
        st.table(pd.DataFrame(plan))
    else:
        st.success("No major weak areas found. Keep up the current routine.")

st.caption("Estimates come from a model trained on synthetic data.")
