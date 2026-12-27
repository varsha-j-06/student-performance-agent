"""Creates a synthetic (artificial) student dataset for this project."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 1000

df = pd.DataFrame({
    "attendance": rng.uniform(40, 100, n).round(1),
    "study_hours": rng.uniform(0, 8, n).round(1),
    "internal_marks": rng.uniform(30, 100, n).round(1),
    "assignment_score": rng.uniform(30, 100, n).round(1),
    "previous_gpa": rng.uniform(4, 10, n).round(2),
    "sleep_hours": rng.uniform(4, 10, n).round(1),
})

score = (0.20 * df.attendance + 2.0 * df.study_hours + 0.30 * df.internal_marks
         + 0.15 * df.assignment_score + 2.0 * df.previous_gpa
         - 1.5 * (df.sleep_hours - 7.5).abs() + rng.normal(0, 4, n) - 4)
df["final_score"] = score.clip(0, 100).round(1)

df.to_csv("students.csv", index=False)
print("Saved students.csv with", len(df), "rows")
