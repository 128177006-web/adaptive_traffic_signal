# Adaptive Traffic Signal Optimization System - results viewer
# Run:  streamlit run app.py
import os
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Adaptive Traffic Signal Optimization", layout="wide")

DATA = "data" if os.path.isdir("data") else "."
LEVELS = ["Low", "Medium", "High"]
SIGNALS = ["Short (20 s)", "Medium (40 s)", "Long (60 s)"]
UTILITY = np.array([[10, 5, 0], [3, 10, 6], [-5, 4, 10]])   # same table as Step 6


@st.cache_data
def load():
    kal = pd.read_csv(f"{DATA}/kalman_traffic_results.csv", parse_dates=["DateTime"])
    fin = pd.read_csv(f"{DATA}/final_traffic_results.csv", parse_dates=["DateTime"])
    ev = pd.read_csv(f"{DATA}/evaluation_results.csv")
    fin = fin.sort_values(["Junction", "DateTime"]).reset_index(drop=True)
    nxt = fin.groupby("Junction")["Traffic_State"].shift(-1)
    T = pd.crosstab(fin["Traffic_State"], nxt, normalize="index").to_numpy()
    return kal, fin, ev, T


kal, fin, ev, T = load()
junctions = sorted(kal["Junction"].unique())

page = st.sidebar.radio(
    "Pages",
    ["Overview", "Dataset", "Kalman filter", "DBN and signal decision", "Fixed vs adaptive", "Try the system"],
)

# ---------------------------------------------------------------- Overview
if page == "Overview":
    st.title("Adaptive Traffic Signal Optimization System")
    st.write(
        "Traffic sensors give noisy vehicle counts. This system cleans the counts with a "
        "**Kalman filter**, predicts the next hour's traffic with a **Dynamic Bayesian Network (DBN)**, "
        "and picks the green-light time that gives the highest expected utility."
    )
    st.code("Sensor count  ->  Kalman filter  ->  Traffic state (Low / Medium / High)  ->  DBN prediction  ->  Green time", language=None)

    st.subheader("Result: average queue length, fixed 40 s vs adaptive")
    cols = st.columns(len(ev))
    for c, (_, r) in zip(cols, ev.iterrows()):
        c.metric(f"Junction {int(r['Junction'])}", f"{r['Adaptive_AvgQueue']:.2f} vehicles",
                 f"{-r['Improvement_%']:.1f}% vs fixed ({r['Fixed_AvgQueue']:.2f})", delta_color="inverse")
    st.caption("Both controllers use the same average green time (about 40 s), so the comparison is fair.")

# ---------------------------------------------------------------- Dataset
elif page == "Dataset":
    st.header("Dataset")
    st.write(
        f"Hourly vehicle counts at {len(junctions)} junctions, "
        f"{kal['DateTime'].min():%d %b %Y} to {kal['DateTime'].max():%d %b %Y}. Source: Kaggle traffic dataset."
    )
    a, b, c = st.columns(3)
    a.metric("Rows", f"{len(kal):,}")
    b.metric("Junctions", len(junctions))
    c.metric("Missing values", int(kal["Vehicle_Count"].isna().sum()))
    st.dataframe(kal[["DateTime", "Junction", "Vehicle_Count"]].head(50))
    st.subheader("Average traffic by hour of day")
    st.line_chart(kal.groupby(["Hour", "Junction"])["Vehicle_Count"].mean().unstack())
    st.subheader("Summary per junction")
    st.dataframe(kal.groupby("Junction")["Vehicle_Count"].describe().round(2))

# ---------------------------------------------------------------- Kalman
elif page == "Kalman filter":
    st.header("Kalman filter")
    st.write(
        "Sensor noise (standard deviation 8 vehicles) is added to the real count. "
        "The Kalman filter then estimates the true count from the noisy readings."
    )
    j = st.selectbox("Junction", junctions)
    d = kal[kal["Junction"] == j].reset_index(drop=True)
    start = st.slider("Start hour", 0, len(d) - 200, 0)
    w = d.iloc[start:start + 200]
    chart = w.set_index("DateTime")[["Vehicle_Count", "Noisy_Count", "Kalman_Estimated_Vehicles"]]
    chart.columns = ["True count", "Noisy sensor", "Kalman estimate"]
    st.line_chart(chart)

    rn = np.sqrt(((kal["Noisy_Count"] - kal["Vehicle_Count"]) ** 2).mean())
    rk = np.sqrt(((kal["Kalman_Estimated_Vehicles"] - kal["Vehicle_Count"]) ** 2).mean())
    a, b, c = st.columns(3)
    a.metric("RMSE, noisy sensor", f"{rn:.2f}")
    b.metric("RMSE, Kalman estimate", f"{rk:.2f}")
    c.metric("Error reduced", f"{100 * (rn - rk) / rn:.1f}%")
    st.caption("RMSE is measured on all junctions against the true count.")

# ---------------------------------------------------------------- DBN
elif page == "DBN and signal decision":
    st.header("DBN and signal decision")
    st.write(
        "The Kalman estimate is converted to a traffic state for each junction: Low (lowest 33%), "
        "Medium (next 33%) and High (top 34%). The DBN learns how the state changes from one hour to the next."
    )
    st.subheader("Learned transition probabilities")
    st.dataframe(pd.DataFrame(T, index=[f"Now: {l}" for l in LEVELS],
                              columns=[f"Next hour: {l}" for l in LEVELS]).round(2))
    st.subheader("Utility of each green time")
    st.write("Long green wastes time when traffic is low, and short green hurts when traffic is high.")
    st.dataframe(pd.DataFrame(UTILITY, index=[f"Traffic {l}" for l in LEVELS], columns=SIGNALS))
    st.write("For each hour the system multiplies the predicted next-hour probabilities by this table and picks the best green time.")
    st.subheader("Decisions made")
    dec = fin.groupby(["Junction", "Signal_Decision"]).size().unstack(fill_value=0)[["Short", "Medium", "Long"]]
    st.bar_chart(dec)

# ---------------------------------------------------------------- Evaluation
elif page == "Fixed vs adaptive":
    st.header("Fixed vs adaptive signal")
    st.dataframe(ev.set_index("Junction"))
    st.bar_chart(ev.set_index("Junction")[["Fixed_AvgQueue", "Adaptive_AvgQueue"]])
    st.subheader("How the test works")
    st.markdown(
        "- Vehicles arrive each hour as recorded in the dataset.\n"
        "- A green time serves vehicles in proportion to its length. Capacity at 40 s is 1.2 times the junction's average hourly traffic.\n"
        "- Unserved vehicles stay in the queue, and the queue clears every night.\n"
        "- The decision made in hour t is applied in hour t+1, so no future data is used.\n"
        "- The fixed controller always gives 40 s."
    )
    st.info("Junction 4 has very low traffic, so changing the signal time makes almost no difference there. "
            "Adaptive control helps most at busy junctions.")
    st.caption("This is a simulation with simplified assumptions, not a test on a real signal controller.")

# ---------------------------------------------------------------- Try it
else:
    st.header("Try the system")
    j = st.selectbox("Junction", junctions)
    d = fin[fin["Junction"] == j].reset_index(drop=True)
    day = st.date_input("Date", d["DateTime"].iloc[0].date(),
                        min_value=d["DateTime"].min().date(), max_value=d["DateTime"].max().date())
    hour = st.slider("Hour of day", 0, 23, 8)
    row = d[(d["DateTime"].dt.date == day) & (d["DateTime"].dt.hour == hour)]
    if row.empty:
        st.warning("No data for this junction at that date and hour. Pick another date.")
    else:
        r = row.iloc[0]
        state = int(r["Traffic_State"])
        p_next = T[state]
        best = int(np.argmax(p_next @ UTILITY))
        a, b, c = st.columns(3)
        a.metric("Recorded vehicles", int(r["Vehicle_Count"]))
        b.metric("Kalman estimate", f"{r['Kalman_Estimated_Vehicles']:.1f}")
        c.metric("Traffic now", LEVELS[state])
        st.subheader("Predicted traffic next hour")
        st.bar_chart(pd.Series(p_next, index=LEVELS, name="Probability"))
        st.success(f"Recommended green time: **{SIGNALS[best]}**")
