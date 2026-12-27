# AI-Based Student Performance Prediction and Improvement Agent

**Live demo:** https://student-performance-agent-ryuwqitpd29maq9j4dxll5.streamlit.app/

A web app that predicts a student's final score and suggests what to improve.

## Features
- Predicts the final score (0 to 100) using machine learning
- Identifies at-risk students across a class, with a downloadable list
- Gives each student a personalised improvement plan
- Shows dashboards for risk levels, attendance and student targets
- Accepts a class CSV with the same columns as students.csv
- Finds weak areas and ranks actions by predicted gain
- Compares Linear Regression and Random Forest, and keeps the better one

## How it works
1. Observe: take the student's details
2. Predict: estimate the final score with a machine learning model
3. Diagnose: find values below the target
4. Simulate: test each improvement on the model
5. Recommend: show a ranked action plan

The agent uses fixed goals combined with model simulation. It does not use a large language model.

## Tech stack
Python, pandas, NumPy, scikit-learn, Streamlit

## Run it
    python -m venv venv
    venv\Scripts\activate          # Windows
    source venv/bin/activate       # macOS / Linux
    pip install -r requirements.txt
    python generate_data.py
    python train_model.py
    streamlit run app.py

## Project files
| File | Purpose |
|---|---|
| generate_data.py | Creates the dataset |
| train_model.py | Trains and evaluates the models |
| agent.py | Prediction and recommendation logic |
| app.py | Web interface |

## Limitations
The data is synthetic, so the results do not describe real students. The model must be retrained and tested on real, consented, anonymised data before any actual use.

## Future scope
Real college data, progress tracking, teacher dashboard, chatbot guidance.
