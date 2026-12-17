"""core.py: validation + feature engineering + prediction (نفس منطق الـ notebook، من غير SQL Server)."""
import json
import os
import numpy as np
import pandas as pd
import joblib

BASE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(BASE, "artifacts")
DATA = os.path.join(BASE, "app_data")

CONFIG = json.load(open(os.path.join(ART, "config.json")))
F, CL_FEATS, K = CONFIG["features"], CONFIG["cluster_features"], CONFIG["K"]
DEFAULT_THR = CONFIG["threshold"]

airlines = pd.read_csv(os.path.join(DATA, "airlines.csv"))
airports = pd.read_csv(os.path.join(DATA, "airports.csv"))
AIRLINE_CODES = set(airlines.IATA_CODE)
AIRPORT_CODES = set(airports.IATA_CODE)
AP = airports.set_index("IATA_CODE")[["LATITUDE", "LONGITUDE", "STATE"]]

SEASON = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
          6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}

REQ = ["AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT", "MONTH", "DAY", "DAY_OF_WEEK",
       "SCHEDULED_DEPARTURE", "SCHEDULED_TIME", "DISTANCE"]
NUM_REQ = ["MONTH", "DAY", "DAY_OF_WEEK", "SCHEDULED_DEPARTURE", "SCHEDULED_TIME", "DISTANCE"]
RULES = {"MONTH": (1, 12), "DAY": (1, 31), "DAY_OF_WEEK": (1, 7), "SCHEDULED_DEPARTURE": (0, 2359),
         "SCHEDULED_TIME": (1, 1500), "DISTANCE": (1, 6000)}


def add_features(d):
    d = d.copy()
    for c in NUM_REQ:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    for side, col in [("ORIGIN", "ORIGIN_AIRPORT"), ("DEST", "DESTINATION_AIRPORT")]:
        j = AP.reindex(d[col].values)
        d[f"{side}_LATITUDE"] = j.LATITUDE.values
        d[f"{side}_LONGITUDE"] = j.LONGITUDE.values
        d[f"{side}_STATE"] = j.STATE.values
    d["sched_dep_hour"] = (d.SCHEDULED_DEPARTURE // 100).clip(0, 23)
    d["dep_minute"] = d.SCHEDULED_DEPARTURE % 100
    d["is_weekend"] = d.DAY_OF_WEEK.isin([6, 7]).astype(int)
    d["day_of_year"] = pd.to_datetime(dict(year=2015, month=d.MONTH, day=d.DAY), errors="coerce").dt.dayofyear
    d["sin_hour"] = np.sin(2 * np.pi * d.sched_dep_hour / 24)
    d["cos_hour"] = np.cos(2 * np.pi * d.sched_dep_hour / 24)
    d["sched_speed"] = d.DISTANCE / d.SCHEDULED_TIME * 60
    d["time_of_day"] = pd.cut(d.sched_dep_hour, [-1, 5, 11, 17, 21, 23],
                              labels=["night", "morning", "afternoon", "evening", "late"]).astype(str)
    d["haul"] = pd.cut(d.DISTANCE, [0, 500, 1500, 1e6], labels=["short", "medium", "long"]).astype(str)
    d["season"] = d.MONTH.map(SEASON)
    return d


def validate_input(raw):
    """بيرجّع (الصفوف الصالحة، رسايل، الصفوف المرفوضة مع السبب)."""
    msgs = []
    missing = [c for c in REQ if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Required: {REQ}")
    d = raw[REQ].copy()
    for c in NUM_REQ:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    for c in ["AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT"]:
        d[c] = d[c].astype("string").str.strip().str.upper()

    reason = pd.Series("", index=d.index)
    for c, (lo, hi) in RULES.items():
        out = d[c].notna() & ~d[c].between(lo, hi)
        reason[out] += f"{c} outside [{lo}, {hi}]; "
        if out.any():
            msgs.append(f"{c}: {int(out.sum())} row(s) outside [{lo}, {hi}] were skipped")
    bad = reason != ""

    for c, valid in [("AIRLINE", AIRLINE_CODES), ("ORIGIN_AIRPORT", AIRPORT_CODES), ("DESTINATION_AIRPORT", AIRPORT_CODES)]:
        unk = d[c].notna() & ~d[c].isin(valid) & ~bad
        if unk.any():
            msgs.append(f"{c}: {int(unk.sum())} unknown value(s) handled as 'other' category")
    n_missing = int((d[REQ].isna().any(axis=1) & ~bad).sum())
    if n_missing:
        msgs.append(f"{n_missing} row(s) have missing values and were filled automatically")

    rejected = raw.loc[bad].assign(reason=reason[bad])
    return d[~bad], msgs, rejected


_cache = {}
def load(name):
    if name not in _cache:
        _cache[name] = joblib.load(os.path.join(ART, name))
    return _cache[name]


def model_files():
    clf = sorted(f for f in os.listdir(ART) if f.startswith("clf_") and "Baseline" not in f)
    reg = sorted(f for f in os.listdir(ART) if f.startswith("reg_") and "Baseline" not in f)
    return clf, reg


def pretty(fname):
    return fname.split("_", 1)[1].replace(".joblib", "").replace("_", " ")


def predict(raw, clf_file, reg_file, thr=None):
    d, msgs, rejected = validate_input(raw)
    if d.empty:
        raise ValueError("No valid rows to predict. " + (msgs[0] if msgs else ""))
    thr = DEFAULT_THR if thr is None else float(thr)
    feats = add_features(d)
    out = d.copy()
    out["delay_probability"] = load(clf_file).predict_proba(feats[F])[:, 1]
    out["delayed_label"] = np.where(out.delay_probability >= thr, "Delayed", "On time")
    out["predicted_delay_min"] = load(reg_file).predict(feats[F])
    out["cluster"] = load("kmeans.joblib").predict(load("cluster_preproc.joblib").transform(feats[CL_FEATS]))
    return out, msgs, rejected