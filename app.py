import json
import os
from datetime import date, time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.io as pio
import streamlit as st

import core

st.set_page_config(page_title="Flight Delay Prediction", page_icon="✈️", layout="wide")

# نص الرسومات بني غامق
BROWN = "#5C3A21"
pio.templates.default = "plotly_white"
pio.templates["plotly_white"].layout.font.color = BROWN
pio.templates["plotly_white"].layout.title.font.color = BROWN


@st.cache_data
def load_data(name, **kw):
    return pd.read_csv(os.path.join(core.DATA, name), **kw)


@st.cache_data
def load_art(name, **kw):
    return pd.read_csv(os.path.join(core.ART, name), **kw)


STATS = json.load(open(os.path.join(core.DATA, "stats.json")))
AIRLINE_NAMES = core.airlines.set_index("IATA_CODE").AIRLINE.to_dict()
AIRPORT_NAMES = core.airports.set_index("IATA_CODE").AIRPORT.to_dict()

# ------------------------------------------------------------------ sidebar
clf_files, reg_files = core.model_files()


def default_idx(files):
    return next((i for i, f in enumerate(files) if "LightGBM_tuned" in f), 0)


with st.sidebar:
    st.header("Settings")
    clf_file = st.selectbox("Classification model", clf_files, index=default_idx(clf_files), format_func=core.pretty)
    reg_file = st.selectbox("Regression model", reg_files, index=default_idx(reg_files), format_func=core.pretty)
    thr = st.slider("Decision threshold (Delayed if probability ≥)", 0.05, 0.90,
                    float(round(core.DEFAULT_THR, 2)), 0.01)
    st.caption("Probability scales differ between models (e.g. AdaBoost outputs a narrow range), "
               "so adjust the threshold when you switch models.")

st.title("✈️ Smart Aviation & Flight Delay Prediction")
tabs = st.tabs(["Overview", "Data exploration", "Predict one flight", "Batch prediction (CSV)",
                "Clusters", "Model comparison", "Threshold analysis", "Explainability"])


# ------------------------------------------------------------------ overview
def overview():
    st.markdown(
        "Predicts whether a US domestic flight will arrive **15+ minutes late**, by how many minutes, "
        "and which **flight profile** it belongs to, using only information known **before departure**.\n\n"
        "**Users:** airline operations teams, airport planners, travelers.\n\n"
        "**Workflow:** new data → input validation → saved preprocessing pipeline → trained model → "
        "prediction / analysis → results."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Flights in database", f"{STATS['n_raw']:,}")
    c2.metric("Modeling sample", f"{STATS['n_sample']:,}")
    c3.metric("After cleaning", f"{STATS['n_clean']:,}")
    c4.metric("Delay rate", f"{STATS['delay_rate']:.1%}")
    st.markdown(
        "**Targets:** regression = arrival delay (min) · classification = delayed (≥ 15 min) · "
        "clustering = flight profiles (no target used).\n\n"
        "**Limitations:** one year of data (2015), no weather or air-traffic information before departure, "
        "so delay-minute predictions are weak (low R²); the classifier mainly ranks risk."
    )
    st.subheader("Data cleaning log")
    st.dataframe(load_data("cleaning_log.csv"), use_container_width=True, hide_index=True)


# ------------------------------------------------------------------ exploration
def exploration():
    eda = load_data("eda_sample.csv.gz")
    picked = st.multiselect("Filter airlines", sorted(eda.AIRLINE_NAME.dropna().unique()))
    if picked:
        eda = eda[eda.AIRLINE_NAME.isin(picked)]
    st.caption(f"{len(eda):,} flights (sample)")

    c1, c2 = st.columns(2)
    g = eda.groupby("AIRLINE_NAME").IS_DELAYED.mean().reset_index().sort_values("IS_DELAYED")
    c1.plotly_chart(px.bar(g, x="IS_DELAYED", y="AIRLINE_NAME", orientation="h", text_auto=".1%",
                           labels={"IS_DELAYED": "Delay rate", "AIRLINE_NAME": "Airline"},
                           title="Delay rate by airline"), use_container_width=True)
    m = eda.groupby("MONTH").IS_DELAYED.mean().reset_index()
    c2.plotly_chart(px.line(m, x="MONTH", y="IS_DELAYED", markers=True,
                            labels={"MONTH": "Month", "IS_DELAYED": "Delay rate"},
                            title="Delay rate by month"), use_container_width=True)

    c3, c4 = st.columns(2)
    h = eda.groupby("sched_dep_hour").IS_DELAYED.mean().reset_index()
    c3.plotly_chart(px.area(h, x="sched_dep_hour", y="IS_DELAYED",
                            labels={"sched_dep_hour": "Scheduled hour", "IS_DELAYED": "Delay rate"},
                            title="Delay rate by departure hour"), use_container_width=True)
    c4.plotly_chart(px.histogram(eda, x="ARRIVAL_DELAY", nbins=100, range_x=[-60, 240], log_y=True,
                                 labels={"ARRIVAL_DELAY": "Arrival delay (min)"},
                                 title="Arrival delay distribution (log count)"), use_container_width=True)

    st.plotly_chart(px.box(eda, x="time_of_day", y="ARRIVAL_DELAY", range_y=[-60, 200],
                           category_orders={"time_of_day": ["night", "morning", "afternoon", "evening", "late"]},
                           labels={"time_of_day": "Time of day", "ARRIVAL_DELAY": "Arrival delay (min)"},
                           title="Delay spread by time of day"), use_container_width=True)
    st.subheader("Summary statistics")
    st.dataframe(eda[["DISTANCE", "SCHEDULED_TIME", "ARRIVAL_DELAY", "IS_DELAYED"]].describe().round(2),
                 use_container_width=True)


# ------------------------------------------------------------------ single prediction
def est_distance(o, d):
    try:
        a, b = core.AP.loc[o], core.AP.loc[d]
        la1, lo1, la2, lo2 = map(np.radians, [a.LATITUDE, a.LONGITUDE, b.LATITUDE, b.LONGITUDE])
        h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
        mi = 3958.8 * 2 * np.arcsin(np.sqrt(h))
        return int(np.clip(mi, 1, 6000)) if np.isfinite(mi) else 500
    except Exception:
        return 500


def show_cluster_profile(cluster_id):
    prof = load_data("cluster_profile.csv", index_col=0)
    if cluster_id in prof.index:
        st.caption("Profile of the assigned cluster (average values):")
        st.dataframe(prof.loc[[cluster_id]], use_container_width=True)


def single_prediction():
    airports_sorted = sorted(core.AIRPORT_CODES)
    c1, c2, c3 = st.columns(3)
    airline = c1.selectbox("Airline", list(AIRLINE_NAMES), format_func=lambda c: f"{c} — {AIRLINE_NAMES[c]}")
    origin = c2.selectbox("Origin airport", airports_sorted,
                          index=airports_sorted.index("JFK") if "JFK" in airports_sorted else 0,
                          format_func=lambda c: f"{c} — {AIRPORT_NAMES.get(c, '')}")
    dest = c3.selectbox("Destination airport", airports_sorted,
                        index=airports_sorted.index("LAX") if "LAX" in airports_sorted else 1,
                        format_func=lambda c: f"{c} — {AIRPORT_NAMES.get(c, '')}")

    dist_default = est_distance(origin, dest)
    c4, c5, c6, c7 = st.columns(4)
    flight_date = c4.date_input("Flight date (2015 data)", value=date(2015, 7, 4),
                                min_value=date(2015, 1, 1), max_value=date(2015, 12, 31))
    dep = c5.time_input("Scheduled departure", value=time(18, 30))
    distance = c6.number_input("Distance (miles)", min_value=1, max_value=6000, value=dist_default)
    sched = c7.number_input("Scheduled duration (min)", min_value=1, max_value=1500,
                            value=int(np.clip(dist_default / 8 + 30, 1, 1500)))

    if st.button("Predict", type="primary"):
        if origin == dest:
            st.error("Origin and destination must be different airports.")
            return
        row = pd.DataFrame([{
            "AIRLINE": airline, "ORIGIN_AIRPORT": origin, "DESTINATION_AIRPORT": dest,
            "MONTH": flight_date.month, "DAY": flight_date.day, "DAY_OF_WEEK": flight_date.weekday() + 1,
            "SCHEDULED_DEPARTURE": dep.hour * 100 + dep.minute, "SCHEDULED_TIME": sched, "DISTANCE": distance}])
        try:
            out, msgs, _ = core.predict(row, clf_file, reg_file, thr)
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            return
        r = out.iloc[0]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Delay probability", f"{r.delay_probability:.1%}")
        m2.metric("Prediction", r.delayed_label)
        m3.metric("Expected delay (min)", f"{r.predicted_delay_min:.1f}")
        m4.metric("Flight profile (cluster)", int(r.cluster))
        st.progress(float(min(max(r.delay_probability, 0), 1)))
        for msg in msgs:
            st.warning(msg)
        show_cluster_profile(int(r.cluster))
        st.caption("Delay minutes are a rough estimate: only pre-departure information is available.")


# ------------------------------------------------------------------ batch prediction
def batch_prediction():
    st.markdown("Required columns (any order): `" + "`, `".join(core.REQ) + "`")
    d1, d2 = st.columns(2)
    for col, name in [(d1, "sample_input.csv"), (d2, "sample_input_messy.csv")]:
        with open(os.path.join(core.DATA, name), "rb") as f:
            col.download_button(f"Download {name}", f.read(), file_name=name, mime="text/csv")

    up = st.file_uploader("Upload a CSV file", type=["csv"])
    if up is None:
        return
    try:
        raw = pd.read_csv(up)
    except Exception as e:
        st.error(f"Could not read the file as CSV: {e}")
        return
    if raw.empty:
        st.error("The file has no rows.")
        return
    try:
        out, msgs, rejected = core.predict(raw, clf_file, reg_file, thr)
    except Exception as e:
        st.error(str(e))
        return

    for msg in msgs:
        st.warning(msg)
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows predicted", f"{len(out):,}")
    c2.metric("Rows rejected", f"{len(rejected):,}")
    c3.metric("Predicted delayed", f"{(out.delayed_label == 'Delayed').mean():.1%}")
    if len(rejected):
        with st.expander("Rejected rows and reasons"):
            st.dataframe(rejected, use_container_width=True)

    st.dataframe(out.round(3), use_container_width=True)
    st.download_button("Download predictions (CSV)", out.to_csv(index=False).encode("utf-8"),
                       file_name="predictions.csv", mime="text/csv")
    c4, c5 = st.columns(2)
    c4.plotly_chart(px.histogram(out, x="delay_probability", nbins=40,
                                 labels={"delay_probability": "Delay probability"},
                                 title="Predicted delay probabilities"), use_container_width=True)
    cc = out.cluster.value_counts().sort_index().reset_index()
    cc.columns = ["cluster", "flights"]
    c5.plotly_chart(px.bar(cc, x="cluster", y="flights", title="Flights per cluster"), use_container_width=True)


# ------------------------------------------------------------------ clusters
def clusters():
    st.markdown("K-Means++ on flight characteristics only (distance, scheduled time, hour, month, weekday, "
                "airport coordinates). Delays are **not** used as input.")
    prof = load_data("cluster_profile.csv", index_col=0)
    st.subheader("Cluster profiles")
    st.dataframe(prof, use_container_width=True)
    view = load_data("cluster_view.csv")
    st.plotly_chart(px.scatter(view, x="PC1", y="PC2", color=view.cluster.astype(str), opacity=0.4,
                               labels={"color": "cluster"}, title="Clusters (PCA projection)"),
                    use_container_width=True)
    st.caption("New flights are assigned to a cluster with K-Means. Hierarchical clustering was evaluated "
               "but cannot assign new records, so it is not used in the app.")


# ------------------------------------------------------------------ model comparison
def comparison():
    st.subheader("Classification (independent test set)")
    tc = load_art("test_clf.csv", index_col=0)
    st.dataframe(tc, use_container_width=True)
    st.plotly_chart(px.bar(tc.drop(index="Baseline (prior)", errors="ignore").reset_index(), x="model", y="roc_auc",
                           text_auto=".3f", labels={"model": "Model", "roc_auc": "ROC-AUC"},
                           title="Test ROC-AUC"), use_container_width=True)
    st.subheader("Regression (independent test set)")
    tr = load_art("test_reg.csv", index_col=0)
    st.dataframe(tr, use_container_width=True)
    st.plotly_chart(px.bar(tr.drop(index="Baseline (mean)", errors="ignore").reset_index(), x="model", y="MAE",
                           text_auto=".2f", labels={"model": "Model", "MAE": "MAE (min)"},
                           title="Test MAE"), use_container_width=True)
    with st.expander("5-fold cross-validation results (model selection)"):
        st.dataframe(load_art("cv_clf.csv", index_col=0), use_container_width=True)
        st.dataframe(load_art("cv_reg.csv", index_col=0), use_container_width=True)
    st.caption("Models were selected with cross-validation, then evaluated once on the test set. "
               "Classification metrics are reported at the threshold chosen on validation data.")






def threshold_analysis():
    st.markdown("Change the decision threshold and see the effect on precision, recall and the confusion matrix, "
                "computed on 20,000 labeled flights from the independent test set.")
    ev = load_data("threshold_eval.csv.gz")
    if clf_file not in ev.columns:
        st.error("No evaluation data for the selected model.")
        return
    y = ev["y"].values
    p = ev[clf_file].values
    t = st.slider("Decision threshold", 0.05, 0.90, float(thr), 0.01, key="thr_eval")

    def counts(th):
        pred = p >= th
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        tn = int((~pred & (y == 0)).sum())
        return tp, fp, fn, tn

    tp, fp, fn, tn = counts(t)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    acc = (tp + tn) / len(y)

    c = st.columns(5)
    c[0].metric("Precision", f"{prec:.3f}")
    c[1].metric("Recall", f"{rec:.3f}")
    c[2].metric("F1", f"{f1:.3f}")
    c[3].metric("Specificity", f"{spec:.3f}")
    c[4].metric("Accuracy", f"{acc:.3f}")

    cm = pd.DataFrame([[tn, fp], [fn, tp]], index=["Actual on time", "Actual delayed"],
                      columns=["Predicted on time", "Predicted delayed"])
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Oranges",
                              title=f"Confusion matrix at threshold {t:.2f}"), use_container_width=True)
    rows = []
    for g in np.arange(0.05, 0.91, 0.025):
        a, b, d, e = counts(g)
        pr = a / (a + b) if a + b else np.nan
        rc = a / (a + d) if a + d else 0.0
        rows.append({"threshold": g, "precision": pr, "recall": rc,
                     "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0})
    curve = pd.DataFrame(rows).melt("threshold", var_name="metric", value_name="score")
    c2.plotly_chart(px.line(curve, x="threshold", y="score", color="metric",
                            title="Precision, recall and F1 vs threshold"), use_container_width=True)
    st.caption("A low threshold catches more delays (high recall) but raises more false alarms (low precision).")


def explainability():
    st.markdown("SHAP values of the tuned LightGBM classifier on 2,000 test flights (log-odds scale). "
                "The most influential features are the day of the year and the scheduled departure time. "
                "Because the data covers a single year, day-specific effects (storms, holidays) are partly "
                "learned, which limits how well they transfer to other years.")
    for f, c in [("shap_bar.png", "Global importance (mean absolute SHAP value)"),
                 ("shap_beeswarm.png", "Direction and size of each feature's effect"),
                 ("shap_waterfall.png", "Explanation of one high-risk flight")]:
        path = os.path.join(core.DATA, f)
        if os.path.exists(path):
            st.image(path, caption=c, width=700)


for tab, fn in zip(tabs, [overview, exploration, single_prediction, batch_prediction, clusters, comparison,
                          threshold_analysis, explainability]):
    with tab:
        fn()