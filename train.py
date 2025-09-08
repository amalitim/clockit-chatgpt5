
import argparse, glob, os
import pandas as pd
from model import AssocSuggester, save_model

def read_any(path):
    if path.lower().endswith(".csv"):
        return pd.read_csv(path)
    elif path.lower().endswith(".xlsx") or path.lower().endswith(".xls"):
        return pd.read_excel(path)
    else:
        return None

def normalize_dates(df):
    # Try to create Start/End Date/Time columns if combined
    # Common patterns in exports: "Start", "End" combined datetime columns
    if "Start" in df.columns and "Start Date" not in df.columns:
        s = pd.to_datetime(df["Start"], errors="coerce")
        df["Start Date"] = s.dt.date
        df["Start Time"] = s.dt.time
    if "End" in df.columns and "End Date" not in df.columns:
        e = pd.to_datetime(df["End"], errors="coerce")
        df["End Date"] = e.dt.date
        df["End Time"] = e.dt.time
    return df

def main(cutoff: str, raw_dir: str, out_model: str):
    cutoff_ts = pd.to_datetime(cutoff)
    frames = []
    for path in glob.glob(os.path.join(raw_dir, "*")):
        df = read_any(path)
        if df is None or len(df)==0:
            continue
        df = normalize_dates(df)
        # Heuristic: Try to find a date to filter by
        date_col = None
        for c in ["Start Date","Date","Date Start","Start"]:
            if c in df.columns:
                date_col = c
                break
        if date_col is None:
            # include anyway
            frames.append(df)
            continue
        # filter
        dt_series = pd.to_datetime(df[date_col], errors="coerce")
        frames.append(df.loc[dt_series <= cutoff_ts])
    if not frames:
        raise SystemExit("No data files found in raw_dir.")
    all_df = pd.concat(frames, ignore_index=True)
    all_df.to_parquet("data/processed/merged_until_cutoff.parquet", index=False)
    sugg = AssocSuggester().fit(all_df)
    save_model(sugg, out_model)
    print(f"Saved model to: {out_model} ; rows used: {len(all_df)}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", type=str, default="2025-06-30", help="YYYY-MM-DD (inclusive)")
    ap.add_argument("--raw_dir", type=str, default="data/raw")
    ap.add_argument("--out_model", type=str, default="models/suggester.pkl")
    args = ap.parse_args()
    main(args.cutoff, args.raw_dir, args.out_model)
