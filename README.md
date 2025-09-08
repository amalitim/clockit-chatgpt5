
# ClockIt Smart — Local Timesheet Autosuggest App

This is a **local Streamlit web app** that learns from your historical clocking data and **autosuggests the next entry** you’re likely to make (Project, Task Name, Category, Start/End times, Duration, etc.).
It **does not require any cloud services** and runs on your machine.

## Quick start

1) Install dependencies (ideally in a fresh virtual environment):
```
pip install -r requirements.txt
```

2) Put your historical CSV/XLSX exports in: `data/raw/`
   - You can drop files directly from your folder, e.g.:
     `C:\Users\timot\AmaliTech gGmbH\AmaliTech-Brock - Documents\00 AmaliTech INTERNAL\00 Project Admin\Clock-It\Brock\final-data\*.csv`
   - This repo already contains a few sample monthly XLSX files you uploaded, under `data/raw/`.

3) **Train** the suggestion model using history through **June 2025** (or any cutoff you specify):
```
python train.py --cutoff 2025-06-30
```
This builds a lightweight associative model from your data and saves it to `models/suggester.pkl`.

4) **Run the local web app**:
```
streamlit run app.py
```
Open the URL printed in your terminal (usually http://localhost:8501).

## How the model works (high level)

- We build **frequency tables** (global, per-employee, per-project, per-task, per-day-of-week, time buckets) and **pairwise/triwise associations** across fields.
- Given a partial context (e.g., Employee+Project chosen), we compute a **score** for each candidate value of the remaining fields using a **weighted sum of conditional log-frequencies**.
- We then show the **Top-10** suggestions per field. As you confirm some fields, the remaining suggestions refine in real time.

This approach is **fast, transparent, and tunable**. You can tweak weights in `model.py` without retraining.

## Export
After composing entries in the app, click **Export CSV** to download your confirmed rows.

## Notes
- By default, `Billability Status` is carried from historical patterns by Project/Task and is not editable.
- If you later add more data, just re-run the `train.py` step.
