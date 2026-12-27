"""The improvement agent: predict -> diagnose -> simulate -> recommend."""
import pandas as pd

# feature: (label, target value, advice)
GOALS = {
    "attendance": ("Attendance (%)", 85, "Attend every class this month and note any missed topics."),
    "study_hours": ("Study hours per day", 4, "Add focused study blocks of 45 minutes with short breaks."),
    "internal_marks": ("Internal marks", 75, "Revise weak units and solve previous question papers."),
    "assignment_score": ("Assignment score", 80, "Start assignments early and ask for feedback."),
    "sleep_hours": ("Sleep hours", 7.5, "Keep a fixed bedtime and aim for 7 to 8 hours."),
}

def predict(model, student):
    value = model.predict(pd.DataFrame([student]))[0]
    return float(max(0, min(100, value)))

def risk_level(score):
    if score < 50:
        return "High risk"
    if score < 70:
        return "Medium risk"
    return "Low risk"

def needs_work(feature, value, target):
    if feature == "sleep_hours":
        return value < 7 or value > 8.5
    return value < target

def recommend(model, student):
    """Try each improvement on the model and rank by predicted gain."""
    current = predict(model, student)
    plan, improved = [], dict(student)
    for feature, (label, target, advice) in GOALS.items():
        if not needs_work(feature, student[feature], target):
            continue
        gain = predict(model, {**student, feature: target}) - current
        if gain > 0:
            improved[feature] = target
            plan.append({"Area": label, "Now": student[feature], "Target": target,
                         "Predicted gain": round(gain, 1), "Action": advice})
    plan.sort(key=lambda p: p["Predicted gain"], reverse=True)
    return current, plan, predict(model, improved)
