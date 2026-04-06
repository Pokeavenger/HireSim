# Resume Screening RL OpenEnv Implementation Plan

This project aims to build an OpenEnv-compliant Reinforcement Learning environment where an agent learns to act as a recruiter by scoring and shortlisting/rejecting resumes against a Job Description (JD). 

**Pivoting to Gradio for Hugging Face Spaces Deployment**: To ensure seamless deployment on HF Spaces and focus heavily on complex model logic and environment robustness, the UI will be built natively in Python using **Gradio**. We will no longer use React or FastAPI. 

## Architecture Briefly

1. **Environment (env/)**: A robust Python class `ResumeScreenEnv` conforming to OpenEnv specifications (`reset`, `step`, `state`).
   * **Enhanced Action Space**: Action model evaluating continuous `score` (0.0-1.0) and discrete `shortlist_decision` (bool).
   * **Explainable Rewards**: Features extraction of matched skills, missing skills, and detailed penalty/reward logic which can be passed to the UI.
   * **Multi-Resume Episodic Flow**: An episode consists of screening a batch of $N$ resumes for Top-K rankings.
2. **Gradio Application (`app.py`)**: The Hugging Face entry point that acts as both the backend server and frontend web interface. It will feature:
   * **Interaction Panel**: To read JDs and Resumes, and manually step the environment for debug/demo purposes.
   * **Explainability Console**: Showing matched skills, missed skills, and reasoning given by the environment.
   * **Leaderboard / Dashboard**: Grabbing metrics and displaying accuracy, precision, and recall via matplotlib/plotly embedded in Gradio.
3. **Data Generation (data/)**: Advanced dataset loader featuring robust synthetic generation, including synonyms ("JS" vs "JavaScript") and noisy resumes (superfluous skills, typos) categorized into Easy, Medium, and Hard tasks.
4. **Baselines (scripts/)**: Python scripts implementing a Random Agent and a Heuristic (keyword-overlap) Agent to benchmark against the `ResumeScreenEnv`.

## User Review Required

> [!IMPORTANT]
> Since we are using Gradio which operates purely in Python, the architecture is hugely simplified. Do you want me to write an automated script that also runs on app startup to generate the "Random vs Heuristic" baseline charts so they are visible right away in the HF space?

## Proposed Changes

### Core Environment & Data
#### [NEW] `env/environment.py`
The core RL environment class `ResumeScreenEnv` computing metrics on-the-fly.
#### [NEW] `env/models.py`
Pydantic typed models for Observation and expanded Action spaces.
#### [NEW] `env/openenv.yaml`
OpenEnv metadata file.
#### [NEW] `data/dataset.py`
Advanced dataset generator with synonyms, noise, and complex job descriptions mapping across 3 difficulties.

### Evaluation Baselines
#### [NEW] `evaluate_baselines.py`
Script to run the Random and Heuristic agents. Evaluates Accuracy, Precision, Recall, F1, and saves to a JSON/PNG which Gradio can read.

### Hugging Face Deployment & Gradio App
#### [NEW] `app.py`
The main Gradio interface containing the Recruiter Dashboard, Explainable Scoring components, Top-K shortlists, and Evaluation Metrics graph.
#### [NEW] `requirements.txt`
Python dependencies (gradio, pydantic, numpy, pandas, matplotlib).
#### [NEW] `README.md`
Documentation describing setup, HF deployment, state space, Action Space, and baseline results.

## Verification Plan

### Automated Tests
- Run `python evaluate_baselines.py` directly to ensure terminal output is valid.

### Manual Verification
- Run `python app.py` (or `gradio app.py`) which will open the UI at `http://127.0.0.1:7860`.
- Verify the interactive Environment step controls work.
- Validate the dataset realism (synonyms handling and noises).
