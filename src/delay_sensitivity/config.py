"""Constants shared by every script: answer orders, reference categories, score weights and the selected features."""
SEED = 42
GROUPS = ["Low", "Medium", "High"]          # model classes 0, 1, 2

GRID_COLS = ["q30_sat_15min", "q30_sat_30min", "q30_sat_60min", "q30_sat_120min", "q30_sat_240min"]
SCALE_COLS = ["q25_plan_flexibility", "q26_wait_stress", "q27_updates_help", "q28_fare_vs_ontime", "q32_ontime_importance"]
OTHER_COSTS = ["q23_miss_connection", "q23_miss_event", "q23_extra_costs", "q23_lost_pay"]
HISTORY_COLS = ["q18_flights_12m", "q19_loyalty", "q20_delays_12m", "q21_longest_delay", "q22_past_complaint"]

# Sub-score conversions (0-100, higher = more sensitive) and weights of the Delay Sensitivity Index
Q29_MAP = {"Under 15 minutes": 100, "15-30 minutes": 80, "30-60 minutes": 60, "1-2 hours": 40, "2-4 hours": 20, "Over 4 hours": 0}
Q31_MAP = {"Wait calmly": 0, "Ask staff for help": 20, "Complain to the airline": 60, "Claim compensation": 60,
           "Rebook or cancel the trip": 80, "Avoid this airline next time": 100}
Q33_MAP = {"Nothing": 0, "Up to $10": 25, "$10-25": 50, "$25-50": 75, "More than $50": 100}
WEIGHTS = {"s_tolerance": 0.25, "s_scenario": 0.30, "s_reaction": 0.20, "s_importance": 0.10, "s_pay": 0.15}

# Ordered answers are coded 0, 1, 2, ...
ORDINAL = {
    "q1_age_band": ("age_band_num", ["18-24", "25-34", "35-44", "45-54", "55-64", "65 or older"]),
    "q4_income": ("income_num", ["Under $25,000", "$25,000-49,999", "$50,000-99,999", "$100,000-199,999", "$200,000 or more"]),
    "q11_booking_lead": ("booking_lead_num", ["0-2 days", "3-7 days", "8-30 days", "More than 30 days"]),
    "q12_flight_length": ("flight_length_num", ["Under 2 hours", "2-5 hours", "Over 5 hours"]),
    "q16_party_size": ("party_size_num", ["0", "1", "2-3", "4 or more"]),
    "q18_flights_12m": ("flights_12m_num", ["0-1", "2-5", "6-12", "13 or more"]),
    "q19_loyalty": ("loyalty_num", ["No", "Yes, basic level", "Yes, silver level", "Yes, gold level or higher"]),
    "q20_delays_12m": ("delays_12m_num", ["0", "1", "2-3", "4 or more"]),
    "q21_longest_delay": ("longest_delay_num", ["No delay", "Under 1 hour", "1-3 hours", "Over 3 hours"]),
}
# Unordered answers: one-hot with the reference category dropped; a blank becomes "Missing"
NOMINAL = {
    "q3_work_type": ("work_", "Employee", ["Employee", "Other", "Retired", "Self-employed", "Student"]),
    "q7_trip_purpose": ("purpose_", "Leisure or holiday", ["Business", "Leisure or holiday", "Other", "Study", "Visiting friends or family"]),
    "q8_cabin_class": ("cabin_", "Economy", ["Business", "Economy", "First", "Premium economy"]),
    "q9_free_change": ("free_change_", "No", ["No", "Not sure", "Yes"]),
    "q10_who_paid": ("paid_", "I did", ["I did", "My employer", "Someone else"]),
    "q14_connection": ("connection_", "No", ["No", "Yes, 1-2 hours", "Yes, less than 1 hour to connect", "Yes, more than 2 hours"]),
    "q17_departure_time": ("departure_", "9am-5pm", ["9am-5pm", "After 5pm", "Before 9am"]),
    "q22_past_complaint": ("complaint_", "I had no delay", ["I had no delay", "No", "Yes"]),
}

# Income is asked in the survey for fairness checks only; it is never a model input (gender is not coded at all)
EXCLUDED_PREFIXES = ("income",)
