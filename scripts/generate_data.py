"""Generate the synthetic delay sensitivity survey: 100,000 made-up responses to questions Q1 to Q33.

ALL DATA IS MADE-UP.
  * Shares of trip purpose, age, income, delays and flight frequency follow published statistics where
    available (A4A / Ipsos Air Travelers in America survey, March 2026; US DOT Air Travel Consumer Report,
    Jan-Oct 2025). Everything else is a stated assumption (see ASSUMPTIONS).
  * Gender has no effect on any answer; income only affects willingness to pay (Q33) and ticket choices.
  * Realistic noise: straight-liners, random "speeders", inconsistent answers, and answers that are
    missing NOT at random (for example income skipped more often by high and low earners).
  * A few non-additive effects (business trip x tight connection, children x long flight).
The delay sensitivity questions Q29 to Q33 are complete, because they are required on the form.

Run:  python scripts/generate_data.py [n_rows] [output.csv]     (defaults: 100000, data/raw/delay_survey_raw_responses_100000.csv)
Needs: numpy, pandas.
"""
import sys

import numpy as np
import pandas as pd

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
OUT = sys.argv[2] if len(sys.argv) > 2 else 'data/raw/delay_survey_raw_responses_100000.csv'
SEED = 2027
rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------- published anchors and assumptions
ANCHORS = {
    # A4A/Ipsos 2026 survey (2025 trips): business 26% of trips, personal 74%.
    'trip_purpose': {'Business': 0.26, 'Leisure or holiday': 0.42, 'Visiting friends or family': 0.24,
                     'Study': 0.04, 'Other': 0.04},   # personal split is an assumption
    # Age mix of flyers = US adult population share (approximate) x share who flew in 2025 (A4A:
    # 18-24 59%, 25-39 55%, 40-54 55%, 55+ 45%), then split into the survey's bands.
    'age': {'18-24': 0.13, '25-34': 0.18, '35-44': 0.19, '45-54': 0.17, '55-64': 0.17, '65 or older': 0.16},
    # A4A: 30% of households earn under $50K and they fly far less often (37% vs 73% flew 2021-25).
    'income': {'Under $25,000': 0.07, '$25,000-49,999': 0.13, '$50,000-99,999': 0.31,
               '$100,000-199,999': 0.33, '$200,000 or more': 0.16},
    # US DOT ATCR: 76.8% of flights on time Jan-Oct 2025, so about 23% arrive 15+ minutes late.
    # Assumption: about half of those (12%) are more than 30 minutes late.
    'p_flight_delayed_30': 0.12,
}
ASSUMPTIONS = """connection share 30%; cabin mix about 78% economy, 13% premium economy, 8% business, 1% first;
loyalty membership about 45%; children under 12 in 14% of leisure/VFR parties; split of personal trips into
leisure, VFR, study and other; straight-liners 4%, speeders 1%, inconsistent answers 1-3% per check."""


def pick(options, probs, size=N):
    p = np.asarray(probs, dtype=float)
    return rng.choice(options, size=size, p=p / p.sum())


def pick_rows(options, prob_rows):
    P = np.asarray(prob_rows, dtype=float)
    P = P / P.sum(axis=1, keepdims=True)
    cum = P.cumsum(axis=1)
    u = rng.random(len(P))[:, None]
    return np.asarray(options)[(u > cum).sum(axis=1)]


df = pd.DataFrame({'respondent_id': [f'R{i:06d}' for i in range(1, N + 1)]})

# ---------------------------------------------------------------- trip purpose and profile
purpose = pick(list(ANCHORS['trip_purpose']), list(ANCHORS['trip_purpose'].values()))
biz = purpose == 'Business'
df['q7_trip_purpose'] = purpose

age_opts = list(ANCHORS['age'])
base_age = np.array(list(ANCHORS['age'].values()))
age_rows = np.where(biz[:, None], base_age * np.array([0.4, 1.1, 1.5, 1.6, 1.1, 0.3]), base_age)
age_rows = np.where((purpose == 'Study')[:, None], np.array([0.70, 0.22, 0.05, 0.02, 0.01, 0.0]), age_rows)
age = pick_rows(age_opts, age_rows)
df['q1_age_band'] = age
age_idx = pd.Series(age).map({a: i for i, a in enumerate(age_opts)}).values

df['q2_gender'] = pick(['Female', 'Male', 'Other', 'Prefer not to say'], [0.50, 0.475, 0.01, 0.015])

work = np.where(purpose == 'Study', 'Student',
                np.where(age == '65 or older', pick(['Retired', 'Employee', 'Self-employed', 'Other'], [0.75, 0.10, 0.10, 0.05]),
                         np.where(biz, pick(['Employee', 'Self-employed', 'Other'], [0.76, 0.22, 0.02]),
                                  pick(['Employee', 'Self-employed', 'Student', 'Retired', 'Other'],
                                       [0.64, 0.13, 0.08, 0.06, 0.09]))))
work = np.where((age == '18-24') & (work == 'Retired'), 'Student', work)
df['q3_work_type'] = work

inc_opts = list(ANCHORS['income'])
inc_base = np.array(list(ANCHORS['income'].values()))
inc_rows = np.where(biz[:, None], inc_base * np.array([0.3, 0.6, 0.9, 1.3, 1.5]), inc_base)
inc_rows = np.where((work == 'Student')[:, None], np.array([0.45, 0.25, 0.18, 0.08, 0.04]), inc_rows)
inc_true = pick_rows(inc_opts, inc_rows)
inc_idx = pd.Series(inc_true).map({a: i for i, a in enumerate(inc_opts)}).values

leisure_like = np.isin(purpose, ['Leisure or holiday', 'Visiting friends or family'])
kids = leisure_like & (rng.random(N) < 0.14) & np.isin(age, ['25-34', '35-44', '45-54'])
kids |= leisure_like & (rng.random(N) < 0.03)
df['q5_children'] = np.where(kids, 'Yes', 'No')
assist = rng.random(N) < np.select([age == '65 or older', age == '55-64'], [0.12, 0.04], 0.015)
df['q6_assistance'] = np.where(assist, 'Yes', 'No')

# ---------------------------------------------------------------- this trip
cabin = pick_rows(['Economy', 'Premium economy', 'Business', 'First'],
                  np.where(biz[:, None], [0.66, 0.14, 0.18, 0.02], [0.875, 0.075, 0.045, 0.005]))
up = (inc_idx >= 3) & (rng.random(N) < 0.10)
cabin = np.where(up & (cabin == 'Economy'), 'Premium economy', cabin)
df['q8_cabin_class'] = cabin
p_free = np.select([np.isin(cabin, ['Business', 'First']), biz], [0.80, 0.45], 0.15)
free = rng.random(N) < p_free
df['q9_free_change'] = np.where(rng.random(N) < 0.08, 'Not sure', np.where(free, 'Yes', 'No'))
df['q10_who_paid'] = pick_rows(['I did', 'My employer', 'Someone else'],
                               np.select([biz[:, None], (purpose == 'Study')[:, None]],
                                         [np.array([0.14, 0.83, 0.03]), np.array([0.40, 0.02, 0.58])],
                                         np.array([0.88, 0.01, 0.11])))
lead = pick_rows(['0-2 days', '3-7 days', '8-30 days', 'More than 30 days'],
                 np.where(biz[:, None], [0.18, 0.35, 0.35, 0.12], [0.04, 0.11, 0.35, 0.50]))
length = pick_rows(['Under 2 hours', '2-5 hours', 'Over 5 hours'],
                   np.where(leisure_like[:, None], [0.38, 0.45, 0.17], [0.47, 0.42, 0.11]))
df['q12_flight_length'] = length
intl = rng.random(N) < np.select([length == 'Over 5 hours', length == '2-5 hours'], [0.80, 0.22], 0.06)
df['q13_domestic_intl'] = np.where(intl, 'International', 'Domestic')
conn_p = np.where((length == 'Under 2 hours')[:, None], [0.80, 0.06, 0.09, 0.05], [0.64, 0.11, 0.15, 0.10])
conn = pick_rows(['No', 'Yes, less than 1 hour to connect', 'Yes, 1-2 hours', 'Yes, more than 2 hours'], conn_p)
df['q14_connection'] = conn
fixed = rng.random(N) < np.select([biz, purpose == 'Study', purpose == 'Visiting friends or family'], [0.62, 0.30, 0.20], 0.12)
df['q15_fixed_commitment'] = np.where(fixed, 'Yes', 'No')
party = pick_rows(['0', '1', '2-3', '4 or more'],
                  np.select([biz[:, None], kids[:, None]],
                            [np.array([0.80, 0.15, 0.05, 0.0]), np.array([0.02, 0.20, 0.50, 0.28])],
                            np.array([0.36, 0.38, 0.21, 0.05])))
df['q16_party_size'] = party
df['q17_departure_time'] = pick_rows(['Before 9am', '9am-5pm', 'After 5pm'],
                                     np.where(biz[:, None], [0.45, 0.30, 0.25], [0.24, 0.52, 0.24]))

# ---------------------------------------------------------------- travel history (flights per year from A4A trip rates)
freq = pick_rows(['0-1', '2-5', '6-12', '13 or more'],
                 np.where(biz[:, None], [0.05, 0.33, 0.35, 0.27], [0.36, 0.46, 0.14, 0.04]))
df['q18_flights_12m'] = freq
nflights = pd.Series(freq).map({'0-1': 1, '2-5': 3.5, '6-12': 9, '13 or more': 18}).values
p_mem = np.clip(0.30 + 0.12 * pd.Series(freq).map({'0-1': 0, '2-5': 1, '6-12': 2, '13 or more': 3}).values + 0.08 * biz, 0, 0.95)
member = rng.random(N) < p_mem
tier_u = rng.random(N)
heavy = pd.Series(freq).map({'0-1': 0, '2-5': 0.2, '6-12': 0.55, '13 or more': 0.9}).values
tier = np.where(~member, 'No', np.where(tier_u < 0.65 - 0.4 * heavy, 'Yes, basic level',
                np.where(tier_u < 0.88 - 0.2 * heavy, 'Yes, silver level', 'Yes, gold level or higher')))
df['q19_loyalty'] = tier
ndel = rng.binomial(np.round(nflights).astype(int), ANCHORS['p_flight_delayed_30'])
df['q20_delays_12m'] = np.select([ndel == 0, ndel == 1, ndel <= 3], ['0', '1', '2-3'], '4 or more')
longest = np.where(ndel == 0, 'No delay',
                   pick(['Under 1 hour', '1-3 hours', 'Over 3 hours'], [0.45, 0.42, 0.13]))
df['q21_longest_delay'] = longest

# ---------------------------------------------------------------- consequences
p_mc = np.select([conn == 'Yes, less than 1 hour to connect', conn == 'Yes, 1-2 hours', conn == 'Yes, more than 2 hours'], [0.90, 0.55, 0.15], 0.0)
miss_conn = rng.random(N) < p_mc
miss_event = fixed & (rng.random(N) < 0.78)
extra = rng.random(N) < (0.06 + 0.22 * kids + 0.15 * miss_conn)
lost_pay = rng.random(N) < np.select([work == 'Self-employed', biz], [0.40, 0.22], 0.04)
flex_c = 3.3 - 1.1 * fixed - 0.5 * (conn == 'Yes, less than 1 hour to connect') + 0.4 * (purpose == 'Leisure or holiday') \
         + 0.3 * (age == '65 or older') + rng.normal(0, 0.85, N)
flex = np.clip(np.round(flex_c), 1, 5).astype(int)
waiting = rng.random(N) < np.where(purpose == 'Visiting friends or family', 0.62, 0.22)

# ---------------------------------------------------------------- hidden delay sensitivity trait (no gender term)
z = (-0.50
     + np.select([biz, purpose == 'Study', purpose == 'Visiting friends or family', purpose == 'Leisure or holiday'], [0.65, 0.20, -0.05, -0.35], 0.0)
     + np.select([conn == 'Yes, less than 1 hour to connect', conn == 'Yes, 1-2 hours', conn == 'Yes, more than 2 hours'], [0.70, 0.35, 0.10], 0.0)
     + 0.30 * (biz & (conn == 'Yes, less than 1 hour to connect'))          # interaction
     + 0.55 * fixed + 0.25 * kids + 0.20 * kids * (length == 'Over 5 hours')  # interaction
     + 0.25 * assist
     + pd.Series(tier).map({'No': 0, 'Yes, basic level': 0.05, 'Yes, silver level': 0.25, 'Yes, gold level or higher': 0.40}).values
     + 0.10 * np.minimum(ndel, 4)
     + 0.30 * (lead == '0-2 days') + 0.15 * waiting
     - 0.17 * (flex - 3) - 0.18 * free
     + 0.15 * np.isin(cabin, ['Business', 'First'])
     + 0.15 * lost_pay
     + rng.normal(0, 0.80, N))
trait = 1 / (1 + np.exp(-1.6 * z))


def likert(center, sd=0.9, lo=1, hi=5):
    return np.clip(np.round(center + rng.normal(0, sd, N)), lo, hi).astype(int)


comp = rng.random(N) < (0.06 + 0.40 * trait)
df['q22_past_complaint'] = np.where(ndel == 0, 'I had no delay', np.where(comp, 'Yes', 'No'))
df['q23_nothing_important'] = (~(miss_conn | miss_event | extra | lost_pay)).astype(int)
df['q23_miss_connection'] = miss_conn.astype(int)
df['q23_miss_event'] = miss_event.astype(int)
df['q23_extra_costs'] = extra.astype(int)
df['q23_lost_pay'] = lost_pay.astype(int)
df['q24_someone_waiting'] = np.where(waiting, 'Yes', 'No')
df['q25_plan_flexibility'] = flex
df['q26_wait_stress'] = likert(1.6 + 2.8 * trait)
df['q27_updates_help'] = likert(3.6 + 0.8 * trait)
df['q28_fare_vs_ontime'] = likert(1.7 + 2.4 * trait + 0.4 * (df['q10_who_paid'] == 'My employer'))


def ordinal_from_trait(opts, noise=0.8, shift=0.0):
    k = len(opts) - 1
    idx = np.clip(np.round(trait * k + shift + rng.normal(0, noise, N)), 0, k).astype(int)
    return np.asarray(opts)[idx]


df['q29_accepted_delay'] = ordinal_from_trait(['Over 4 hours', '2-4 hours', '1-2 hours', '30-60 minutes', '15-30 minutes', 'Under 15 minutes'], 0.9)
grid_cols = ['q30_sat_15min', 'q30_sat_30min', 'q30_sat_60min', 'q30_sat_120min', 'q30_sat_240min']
base_sat = rng.normal(0, 0.5, N)   # personal response style
for col, mins in zip(grid_cols, [15, 30, 60, 120, 240]):
    drop = (0.6 + 5.0 * trait) * np.log1p(mins) / np.log1p(240)
    df[col] = np.clip(np.round(6.8 - drop + base_sat + rng.normal(0, 0.75, N)), 1, 7).astype(int)
df['q31_reaction_2h'] = ordinal_from_trait(['Wait calmly', 'Ask staff for help', 'Complain to the airline', 'Claim compensation',
                                            'Rebook or cancel the trip', 'Avoid this airline next time'], 1.1)
df['q32_ontime_importance'] = likert(1.3 + 3.6 * trait, sd=0.85)
inc_shift = (inc_idx - 2) * 0.2 + 0.35 * (df['q10_who_paid'] == 'My employer').values
df['q33_extra_pay'] = ordinal_from_trait(['Nothing', 'Up to $10', '$10-25', '$25-50', 'More than $50'], 0.85, inc_shift)

df['q4_income'] = inc_true
df['q11_booking_lead'] = lead
df['q1_age_band'] = age

# ---------------------------------------------------------------- response noise
noise_log = {}
# 1. straight-liners: same answer across the Q30 grid and the 1-5 scales
sl = rng.random(N) < 0.04
v7 = rng.integers(3, 7, N)
for c in grid_cols:
    df.loc[sl, c] = v7[sl]
v5 = np.clip(v7 - 1, 1, 5)
for c in ['q25_plan_flexibility', 'q26_wait_stress', 'q27_updates_help', 'q28_fare_vs_ontime', 'q32_ontime_importance']:
    df.loc[sl, c] = v5[sl]
noise_log['straight_liners'] = int(sl.sum())

# 2. speeders: random answers to every question (but still realistic options)
sp = (rng.random(N) < 0.01) & ~sl
opts = {c: df[c].unique() for c in df.columns if c != 'respondent_id'}
for c, o in opts.items():
    df.loc[sp, c] = rng.choice(o, sp.sum())
noise_log['speeders'] = int(sp.sum())

# 3. inconsistent answers
inc1 = (df['q14_connection'] == 'No') & (rng.random(N) < 0.015)
df.loc[inc1, 'q23_miss_connection'] = 1
df.loc[inc1, 'q23_nothing_important'] = 0
inc2 = (df['q20_delays_12m'] != '0') & (rng.random(N) < 0.02)
df.loc[inc2, 'q22_past_complaint'] = 'I had no delay'
inc3 = (df['q16_party_size'] == '0') & (df['q5_children'] == 'No') & (rng.random(N) < 0.01)
df.loc[inc3, 'q5_children'] = 'Yes'
inc4 = (df['q23_nothing_important'] == 1) & (rng.random(N) < 0.02)
df.loc[inc4, 'q23_extra_costs'] = 1
noise_log['inconsistent'] = {'no connection but would miss connection': int(inc1.sum()),
                             'delays reported but "I had no delay"': int(inc2.sum()),
                             'travelling alone but with children': int(inc3.sum()),
                             '"nothing important" plus another cost': int(inc4.sum())}

# 4. missing not at random
def blank(col, p):
    m = rng.random(N) < p
    df[col] = df[col].astype(object)
    df.loc[m, col] = np.nan
    return int(m.sum())

p_inc_skip = np.select([inc_idx == 4, inc_idx == 0, age_idx == 5], [0.20, 0.14, 0.12], 0.06)
skip = rng.random(N) < p_inc_skip
df['q4_income'] = df['q4_income'].astype(object)
df.loc[skip, 'q4_income'] = 'Prefer not to say'
miss = {}
miss['q4_income (Prefer not to say)'] = int(skip.sum())
miss['q11_booking_lead'] = blank('q11_booking_lead', np.where(df['q10_who_paid'] == 'My employer', 0.08, 0.02))
miss['q17_departure_time'] = blank('q17_departure_time', 0.02)
miss['q19_loyalty'] = blank('q19_loyalty', np.where(df['q19_loyalty'] == 'No', 0.04, 0.005))
miss['q21_longest_delay'] = blank('q21_longest_delay', np.where(df['q20_delays_12m'].isin(['2-3', '4 or more']), 0.06, 0.01))
miss['q25_plan_flexibility'] = blank('q25_plan_flexibility', np.where(age_idx == 5, 0.06, 0.015))
miss['q27_updates_help'] = blank('q27_updates_help', 0.015)
noise_log['missing'] = miss

cols = ['respondent_id', 'q1_age_band', 'q2_gender', 'q3_work_type', 'q4_income', 'q5_children', 'q6_assistance',
        'q7_trip_purpose', 'q8_cabin_class', 'q9_free_change', 'q10_who_paid', 'q11_booking_lead', 'q12_flight_length',
        'q13_domestic_intl', 'q14_connection', 'q15_fixed_commitment', 'q16_party_size', 'q17_departure_time',
        'q18_flights_12m', 'q19_loyalty', 'q20_delays_12m', 'q21_longest_delay', 'q22_past_complaint',
        'q23_nothing_important', 'q23_miss_connection', 'q23_miss_event', 'q23_extra_costs', 'q23_lost_pay',
        'q24_someone_waiting', 'q25_plan_flexibility', 'q26_wait_stress', 'q27_updates_help', 'q28_fare_vs_ontime',
        'q29_accepted_delay'] + grid_cols + ['q31_reaction_2h', 'q32_ontime_importance', 'q33_extra_pay']
df = df[cols]
for c in ['q25_plan_flexibility', 'q27_updates_help']:
    df[c] = pd.to_numeric(df[c]).astype('Int64')
for c in ['q23_nothing_important', 'q23_miss_connection', 'q23_miss_event', 'q23_extra_costs', 'q23_lost_pay',
          'q26_wait_stress', 'q28_fare_vs_ontime', 'q32_ontime_importance'] + grid_cols:
    df[c] = pd.to_numeric(df[c]).astype(int)
df.to_csv(OUT, index=False)
print('saved', OUT, df.shape)
print(noise_log)
