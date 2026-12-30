"""Demo: enter a passenger's check-in details and see their delay sensitivity group.

Run:  streamlit run app.py      (after scripts/generate_data.py and scripts/train.py)
The model was trained on synthetic survey data, so the result shows how the method works, not a real prediction.
"""
import os
import sys

import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
from delay_sensitivity.predict import load, score  # noqa: E402

COLOURS = {"Low": "#2A78D6", "Medium": "#6A5ACD", "High": "#E8833A"}
st.set_page_config(page_title="Delay sensitivity at check-in", layout="wide")


@st.cache_resource
def get_model():
    return load(os.path.join(ROOT, "models"))


st.title("Who minds a delay?")
st.caption("Enter a passenger's check-in details to see their delay sensitivity group. "
           "The model is trained on 100,000 synthetic survey answers.")
try:
    model, meta = get_model()
except FileNotFoundError:
    st.error("No trained model yet. Run `python scripts/generate_data.py` and `python scripts/train.py` first.")
    st.stop()

left, right = st.columns([3, 2])
with left:
    st.subheader("This trip")
    c1, c2 = st.columns(2)
    purpose = c1.selectbox("Main purpose of the trip", ["Business", "Leisure or holiday", "Visiting friends or family", "Study", "Other"])
    cabin = c2.selectbox("Cabin", ["Economy", "Premium economy", "Business", "First"])
    connection = c1.selectbox("Connecting flight", ["No", "Yes, less than 1 hour to connect", "Yes, 1-2 hours", "Yes, more than 2 hours"])
    flight_length = c2.selectbox("Flight length", ["Under 2 hours", "2-5 hours", "Over 5 hours"])
    booking = c1.selectbox("Booked", ["0-2 days", "3-7 days", "8-30 days", "More than 30 days"], index=2)
    paid = c2.selectbox("Who paid", ["I did", "My employer", "Someone else"])
    free_change = c1.selectbox("Free ticket change", ["No", "Yes", "Not sure"])
    party = c2.selectbox("People travelling with them", ["0", "1", "2-3", "4 or more"])
    children = c1.radio("Children under 12", ["No", "Yes"], horizontal=True)
    departure = c2.selectbox("Departure time", ["Before 9am", "9am-5pm", "After 5pm"], index=1)

    st.subheader("After landing")
    c3, c4 = st.columns(2)
    commitment = c3.radio("Fixed commitment after landing", ["No", "Yes"], horizontal=True)
    waiting = c4.radio("Someone meeting them", ["No", "Yes"], horizontal=True)
    flexibility = st.slider("How flexible are their plans? (1 very fixed, 5 very flexible)", 1, 5, 3)
    costs = st.multiselect("What would a 2-hour delay cost them?",
                           ["Missed connection", "Missed meeting or event", "Extra costs", "Lost pay"])

    st.subheader("Passenger")
    first_time = st.checkbox("First-time passenger (no travel history on record)")
    c5, c6 = st.columns(2)
    age = c5.selectbox("Age band", ["18-24", "25-34", "35-44", "45-54", "55-64", "65 or older"], index=2)
    work = c6.selectbox("Work type", ["Employee", "Self-employed", "Student", "Retired", "Other"])
    history = {}
    if not first_time:
        history = {"q18_flights_12m": c5.selectbox("Flights in the last 12 months", ["0-1", "2-5", "6-12", "13 or more"], index=1),
                   "q19_loyalty": c6.selectbox("Loyalty level", ["No", "Yes, basic level", "Yes, silver level", "Yes, gold level or higher"]),
                   "q20_delays_12m": c5.selectbox("Delays over 30 minutes in the last 12 months", ["0", "1", "2-3", "4 or more"], index=1),
                   "q21_longest_delay": c6.selectbox("Longest delay", ["No delay", "Under 1 hour", "1-3 hours", "Over 3 hours"], index=1),
                   "q22_past_complaint": c5.selectbox("Complained after a past delay", ["No", "Yes", "I had no delay"])}

answers = {"q1_age_band": age, "q3_work_type": work, "q5_children": children, "q6_assistance": "No", "q7_trip_purpose": purpose,
           "q8_cabin_class": cabin, "q9_free_change": free_change, "q10_who_paid": paid, "q11_booking_lead": booking,
           "q12_flight_length": flight_length, "q13_domestic_intl": "International" if flight_length == "Over 5 hours" else "Domestic",
           "q14_connection": connection, "q15_fixed_commitment": commitment, "q16_party_size": party, "q17_departure_time": departure,
           "q23_nothing_important": int(not costs), "q23_miss_connection": int("Missed connection" in costs),
           "q23_miss_event": int("Missed meeting or event" in costs), "q23_extra_costs": int("Extra costs" in costs),
           "q23_lost_pay": int("Lost pay" in costs), "q24_someone_waiting": waiting, "q25_plan_flexibility": flexibility, **history}
result = score(answers, model, meta)

with right:
    g = result["group"]
    st.markdown(f"<div style='background:{COLOURS[g]};color:white;padding:18px;border-radius:10px;text-align:center;"
                f"font-size:30px;font-weight:700'>{g.upper()} sensitivity</div>", unsafe_allow_html=True)
    st.metric("Confidence", f"{result['confidence']:.2f}")
    st.bar_chart(pd.DataFrame({"chance": result["probabilities"]}), horizontal=True, height=180)
    st.markdown("**Why**")
    for r in result["reasons"]:
        st.markdown(f"- {r}")
    if not result["reasons"]:
        st.markdown("No single answer stands out: this passenger sits between the groups.")
    st.markdown(f"**Suggested action:** {result['suggested_action']}")
    st.caption(f"Logistic regression, test accuracy {meta['test']['accuracy']:.1%}. Gender and income are not used. "
               "Synthetic training data: a real survey sample is the next step.")
