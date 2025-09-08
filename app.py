
import streamlit as st
import pandas as pd
import datetime as dt
import os, pickle
from model import load_model, FIELDS, LOCKED_FIELDS

st.set_page_config(page_title="ClockIt Smart", page_icon="⏱️", layout="wide")
st.title("⏱️ ClockIt Smart — Timesheet Autosuggest")

MODEL_PATH = "models/suggester.pkl"

@st.cache_resource
def get_model():
    if not os.path.exists(MODEL_PATH):
        st.warning("Model not trained yet. Run: `python train.py --cutoff 2025-06-30`")
        return None
    return load_model(MODEL_PATH)

suggester = get_model()

st.sidebar.header("Session Controls")
if st.sidebar.button("Clear composed entries"):
    if "rows" in st.session_state:
        del st.session_state["rows"]
if "rows" not in st.session_state:
    st.session_state["rows"] = []

# Build editable form with suggester
with st.form("entry_form"):
    st.subheader("Compose a new entry")
    # Collect partial inputs
    cols = st.columns(2)
    with cols[0]:
        employee = st.text_input("Employee")
        project  = st.text_input("Project")
        category = st.text_input("Category")
        taskname = st.text_input("Task Name")
        start_date = st.date_input("Start Date", value=dt.date.today())
        start_time = st.time_input("Start Time", value=dt.datetime.now().time())
    with cols[1]:
        end_date   = st.date_input("End Date", value=dt.date.today())
        end_time   = st.time_input("End Time", value=(dt.datetime.now()+dt.timedelta(hours=1)).time())
        duration_h = st.number_input("Duration(h)", min_value=0.0, step=0.25, value=0.0, format="%.2f")
        duration_dec = st.number_input("Duration(decimal)", min_value=0.0, step=0.25, value=0.0, format="%.2f")

    # Billability is not editable, derived later
    submitted = st.form_submit_button("Get Suggestions")
    context = {
        "Employee": employee or None,
        "Project": project or None,
        "Category": category or None,
        "Task Name": taskname or None,
        "Start Date": start_date,
        "Start Time": start_time,
        "End Date": end_date,
        "End Time": end_time,
        "Duration(h)": duration_h if duration_h>0 else None,
        "Duration(decimal)": duration_dec if duration_dec>0 else None,
    }

if suggester is None:
    st.stop()

st.subheader("Suggestions")
suggestions = suggester.suggest(context)

def pick_from_suggestions(field, current_value):
    opts = suggestions.get(field, [])
    labels = [str(v) for v,_ in opts]
    scores = [round(s,3) for _,s in opts]
    if not labels:
        return current_value
    cols = st.columns([1,3])
    with cols[0]:
        st.caption(field)
    with cols[1]:
        return st.selectbox(f"Top suggestions for {field}", options=["(leave as is)"]+labels, format_func=lambda x: x, key=f"sel_{field}", help=f"Scores: {scores}")


with st.form("confirm_form"):
    colL, colR = st.columns(2)
    with colL:
        employee = pick_from_suggestions("Employee", context["Employee"]) or context["Employee"]
        project  = pick_from_suggestions("Project", context["Project"]) or context["Project"]
        category = pick_from_suggestions("Category", context["Category"]) or context["Category"]
        taskname = pick_from_suggestions("Task Name", context["Task Name"]) or context["Task Name"]
    with colR:
        start_date = pick_from_suggestions("Start Date", context["Start Date"]) or context["Start Date"]
        start_time = pick_from_suggestions("Start Time", context["Start Time"]) or context["Start Time"]
        end_date   = pick_from_suggestions("End Date", context["End Date"]) or context["End Date"]
        end_time   = pick_from_suggestions("End Time", context["End Time"]) or context["End Time"]
        duration_h = pick_from_suggestions("Duration(h)", context["Duration(h)"]) or context["Duration(h)"]
        duration_dec = pick_from_suggestions("Duration(decimal)", context["Duration(decimal)"]) or context["Duration(decimal)"]

    # derive billability
    billability = suggester.default_billability(project) if project else None

    confirmed = st.form_submit_button("➕ Add to composed entries")
    if confirmed:
        row = {
            "Employee": employee,
            "Task Name": taskname,
            "Category": category,
            "Project": project,
            "Billability Status": billability,
            "Start Date": start_date,
            "Start Time": start_time,
            "End Date": end_date,
            "End Time": end_time,
            "Duration(h)": duration_h,
            "Duration(decimal)": duration_dec,
        }
        st.session_state["rows"].append(row)
        st.success("Added! Scroll down to review & export.")

st.subheader("Composed entries")
df_rows = pd.DataFrame(st.session_state["rows"])
st.dataframe(df_rows, use_container_width=True)

if not df_rows.empty:
    csv = df_rows.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Export CSV", data=csv, file_name="clockit_composed_entries.csv", mime="text/csv")
