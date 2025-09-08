
import pandas as pd
import numpy as np
import pickle
import datetime as dt
from collections import defaultdict, Counter
import math

FIELDS = ["Employee", "Task Name", "Category", "Project", "Billability Status",
          "Start Date", "Start Time", "End Date", "End Time", "Duration(h)", "Duration(decimal)"]

TIME_FIELDS = ["Start Time", "End Time"]
DATE_FIELDS = ["Start Date", "End Date"]
NUM_FIELDS = ["Duration(h)", "Duration(decimal)"]
LOCKED_FIELDS = ["Billability Status"]  # usually non-editable

def _norm_str(x):
    if pd.isna(x):
        return None
    s = str(x).strip()
    return s if s else None

def _to_date(x):
    if pd.isna(x) or x is None or str(x).strip()=="" :
        return None
    if isinstance(x, (dt.date, dt.datetime, pd.Timestamp)):
        return pd.to_datetime(x).date()
    try:
        return pd.to_datetime(x, dayfirst=False, errors="coerce").date()
    except:
        return None

def _to_time(x):
    if pd.isna(x) or x is None or str(x).strip()=="" :
        return None
    if isinstance(x, (dt.time,)):
        return x
    try:
        ts = pd.to_datetime(x, errors="coerce")
        if pd.isna(ts):
            return None
        return ts.time()
    except:
        try:
            # fallback: HH:MM
            hh, mm = str(x).split(":")[:2]
            return dt.time(int(hh), int(mm))
        except:
            return None

def _to_float(x):
    try:
        return float(x)
    except:
        return None

def _time_bucket(t: dt.time):
    # 6 buckets: 0-4, 4-8, 8-12, 12-16, 16-20, 20-24
    if t is None: return None
    return (t.hour // 4) * 4

def _duration_bucket(h):
    if h is None: return None
    # round to nearest 0.25 hours
    return round(h*4)/4.0

class AssocSuggester:
    """
    Lightweight associative suggester.
    Learns frequency tables & associations across key fields.
    Scoring is a weighted sum of conditional log-frequencies from matched contexts.
    """
    def __init__(self):
        self.global_counts = {f: Counter() for f in FIELDS}
        self.by_emp = {f: defaultdict(Counter) for f in FIELDS}          # value counts conditioned on Employee
        self.by_proj = {f: defaultdict(Counter) for f in FIELDS}         # conditioned on Project
        self.by_task = {f: defaultdict(Counter) for f in FIELDS}         # conditioned on Task Name
        self.by_cat  = {f: defaultdict(Counter) for f in FIELDS}         # conditioned on Category
        self.by_dow  = {f: defaultdict(Counter) for f in FIELDS}         # conditioned on day of week (Start Date)
        self.by_timebucket = {f: defaultdict(Counter) for f in FIELDS}   # conditioned on start time bucket
        self.value_space = {f: set() for f in FIELDS}
        self.default_billability_by_proj = {}
        self.weights = {
            "global": 0.5,
            "emp": 1.2,
            "proj": 1.6,
            "task": 1.4,
            "cat": 1.0,
            "dow": 0.8,
            "timeb": 0.6
        }

    def fit(self, df: pd.DataFrame):
        # Normalize columns
        rename_map = {}
        for col in df.columns:
            c = col.strip()
            if c.lower() in ["employee","employees","user","user name","user_name"]:
                rename_map[col] = "Employee"
            elif c.lower() in ["task","task name","task_name"]:
                rename_map[col] = "Task Name"
            elif c.lower() in ["category","type"]:
                rename_map[col] = "Category"
            elif c.lower() in ["project","project name","project_name"]:
                rename_map[col] = "Project"
            elif c.lower() in ["billability","billability status","billable","billability_status"]:
                rename_map[col] = "Billability Status"
            elif c.lower() in ["start date","start_date","date","date start"]:
                rename_map[col] = "Start Date"
            elif c.lower() in ["start time","start_time"]:
                rename_map[col] = "Start Time"
            elif c.lower() in ["end date","end_date","date end"]:
                rename_map[col] = "End Date"
            elif c.lower() in ["end time","end_time"]:
                rename_map[col] = "End Time"
            elif c.lower() in ["duration(h)","duration (h)","duration hours","duration"]:
                rename_map[col] = "Duration(h)"
            elif c.lower() in ["duration(decimal)","duration dec","duration_decimal"]:
                rename_map[col] = "Duration(decimal)"

        df = df.rename(columns=rename_map)

        # Only keep known fields
        keep = [c for c in FIELDS if c in df.columns]
        df = df[keep].copy()

        # Normalize field values
        if "Employee" in df: df["Employee"] = df["Employee"].map(_norm_str)
        if "Task Name" in df: df["Task Name"] = df["Task Name"].map(_norm_str)
        if "Category" in df: df["Category"] = df["Category"].map(_norm_str)
        if "Project" in df: df["Project"] = df["Project"].map(_norm_str)
        if "Billability Status" in df: df["Billability Status"] = df["Billability Status"].map(_norm_str)
        if "Start Date" in df: df["Start Date"] = df["Start Date"].map(_to_date)
        if "End Date" in df: df["End Date"] = df["End Date"].map(_to_date)
        if "Start Time" in df: df["Start Time"] = df["Start Time"].map(_to_time)
        if "End Time" in df: df["End Time"] = df["End Time"].map(_to_time)

        # Durations
        if "Duration(h)" in df:
            df["Duration(h)"] = df["Duration(h)"].map(_to_float)
        if "Duration(decimal)" in df:
            df["Duration(decimal)"] = df["Duration(decimal)"].map(_to_float)

        # derive helpers
        if "Start Date" in df:
            df["DOW"] = df["Start Date"].map(lambda d: d.weekday() if d else None)
        else:
            df["DOW"] = None
        if "Start Time" in df:
            df["StartBucket"] = df["Start Time"].map(_time_bucket)
        else:
            df["StartBucket"] = None

        # Fill value space
        for f in self.value_space.keys():
            if f in df.columns:
                vs = set(v for v in df[f].dropna().unique().tolist())
                self.value_space[f].update(vs)

        # default billability by project
        if "Project" in df.columns and "Billability Status" in df.columns:
            self.default_billability_by_proj = (
                df.dropna(subset=["Project","Billability Status"])
                  .groupby("Project")["Billability Status"]
                  .agg(lambda s: s.value_counts().idxmax())
                  .to_dict()
            )

        # Count stats
        for _, row in df.iterrows():
            for f in self.global_counts.keys():
                val = row.get(f, None)
                if val is not None:
                    self.global_counts[f][val] += 1

            emp = row.get("Employee", None)
            proj = row.get("Project", None)
            task = row.get("Task Name", None)
            cat  = row.get("Category", None)
            dow  = row.get("DOW", None)
            tbin = row.get("StartBucket", None)

            for f in self.by_emp.keys():
                val = row.get(f, None)
                if emp is not None and val is not None:
                    self.by_emp[f][emp][val] += 1
                if proj is not None and val is not None:
                    self.by_proj[f][proj][val] += 1
                if task is not None and val is not None:
                    self.by_task[f][task][val] += 1
                if cat is not None and val is not None:
                    self.by_cat[f][cat][val] += 1
                if dow is not None and val is not None:
                    self.by_dow[f][dow][val] += 1
                if tbin is not None and val is not None:
                    self.by_timebucket[f][tbin][val] += 1

        return self

    def _score_candidates(self, field, context):
        # Candidates from value space
        candidates = list(self.value_space.get(field, []))
        if not candidates:
            return []

        # choose weight dict
        w = self.weights
        scores = defaultdict(float)

        emp = context.get("Employee")
        proj = context.get("Project")
        task = context.get("Task Name")
        cat  = context.get("Category")
        dow  = context.get("DOW")
        tbin = context.get("StartBucket")

        # prefetch counters
        g = self.global_counts.get(field, Counter())
        e = self.by_emp.get(field, {})
        p = self.by_proj.get(field, {})
        t = self.by_task.get(field, {})
        c = self.by_cat.get(field, {})
        d = self.by_dow.get(field, {})
        b = self.by_timebucket.get(field, {})

        for cand in candidates:
            # tiny additive smoothing
            score = w["global"] * math.log(1 + g.get(cand, 0) + 1e-6)
            if emp in e:
                score += w["emp"] * math.log(1 + e[emp].get(cand, 0) + 1e-6)
            if proj in p:
                score += w["proj"] * math.log(1 + p[proj].get(cand, 0) + 1e-6)
            if task in t:
                score += w["task"] * math.log(1 + t[task].get(cand, 0) + 1e-6)
            if cat in c:
                score += w["cat"] * math.log(1 + c[cat].get(cand, 0) + 1e-6)
            if dow in d:
                score += w["dow"] * math.log(1 + d[dow].get(cand, 0) + 1e-6)
            if tbin in b:
                score += w["timeb"] * math.log(1 + b[tbin].get(cand, 0) + 1e-6)
            scores[cand] = score

        out = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return out[:10]

    def suggest(self, partial_row: dict):
        """Given a partial row (some fields provided), produce Top-10 suggestions for each missing field."""
        ctx = dict(partial_row)
        # derive helpers from dates/times
        sd = ctx.get("Start Date"); st = ctx.get("Start Time")
        ctx["DOW"] = sd.weekday() if isinstance(sd, (dt.date, dt.datetime)) else None
        ctx["StartBucket"] = _time_bucket(st) if st else None

        suggestions = {}
        for f in FIELDS:
            if f in LOCKED_FIELDS:
                # predict default if missing
                if f == "Billability Status":
                    proj = ctx.get("Project")
                    if proj and proj in self.default_billability_by_proj:
                        suggestions[f] = [(self.default_billability_by_proj[proj], 1.0)]
                    else:
                        # fall back to global most common
                        mc = next(iter(self.global_counts[f].most_common(1)), (None,0))[0]
                        suggestions[f] = [(mc, 1.0)] if mc else []
                continue

            # if user already provided value, skip
            if ctx.get(f) is not None:
                suggestions[f] = []
                continue

            # numeric/time/date fields: suggest buckets/rounded values seen historically
            if f in ["Duration(h)", "Duration(decimal)"]:
                # Build candidates from assoc scoring on Duration(h) if available else decimal
                ranked = self._score_candidates("Duration(h)" if f=="Duration(h)" else "Duration(decimal)", ctx)
                suggestions[f] = ranked
            elif f in DATE_FIELDS or f in TIME_FIELDS:
                ranked = self._score_candidates(f, ctx)
                suggestions[f] = ranked
            else:
                ranked = self._score_candidates(f, ctx)
                suggestions[f] = ranked

        return suggestions

    def default_billability(self, project_name: str):
        return self.default_billability_by_proj.get(project_name)

def save_model(model, path):
    with open(path, "wb") as f:
        pickle.dump(model, f)

def load_model(path):
    with open(path, "rb") as f:
        return pickle.load(f)
