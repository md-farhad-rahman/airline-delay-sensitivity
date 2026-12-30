# Airline passenger delay sensitivity

Predict at check-in whether an airline passenger is **Low, Medium or High** in sensitivity to flight delays, so recovery effort (rebooking priority, connection protection, proactive updates) goes to the passengers a delay hurts most.

**Highlights**
- Designed a 34-question passenger survey and built the target from scratch: five delay questions become a 0-100 Delay Sensitivity Index (Cronbach's alpha 0.90), split into three groups with k-means.
- Kept the test honest: the data is split before anything is learned, and the groups are fitted on the training set only.
- Compared a simple rule, logistic regression and a random forest; logistic regression reaches 57.4% accuracy and macro F1 0.572 on unseen passengers, against 0.528 for the rule.
- A small Streamlit app scores a passenger from their check-in details and explains the result.

> **Data.** All 100,000 respondents are synthetic. Shares of trip purpose, age and flight delays follow published US figures (Airlines for America, 2026; U.S. DOT Air Travel Consumer Report), and the links between answers and sensitivity were set by the generator. A small real survey sample is the planned next step.

## How it works

![Project framework in 12 steps](docs/visual_framework.png)

1. **Survey.** 34 questions about the passenger, the trip, travel history and what a delay would cost them.
2. **Score.** Five questions (Q29 to Q33) become 0-100 sub-scores and a weighted Delay Sensitivity Index.
3. **Groups.** k-means (k = 3) on the training set splits passengers into Low, Medium and High; the same centroids label the validation and test sets.
4. **Model.** Logistic regression predicts the group from 61 inputs known at check-in. Gender and income are never used.

### Watch it work

A 97-second animation of the whole pipeline, from the survey to the demo app scoring two passengers at check-in. Click the picture to open the video.

[![Animation of the pipeline, step by step](docs/demo_animation_preview.png)](docs/demo_animation.mp4)

## Results (test set, 19,138 passengers)

| Approach | Accuracy | Macro F1 | Train macro F1 |
| --- | --- | --- | --- |
| Trip purpose rule | 53.1% | 0.528 | |
| **Logistic regression** | **57.4%** | **0.572** | 0.579 |
| Random forest | 56.8% | 0.570 | 0.589 |

The random forest is no better and fits the training data more closely, so the simpler logistic regression is used. Accuracy is 57.2% for women and 57.7% for men, and first-time passengers with no travel history can still be scored (macro F1 0.541). The strongest drivers of High sensitivity are a business trip (odds 3.5 times those of a leisure trip), a fixed commitment after landing (2.0) and a connection under one hour (1.7). Details are in [`reports/REPORT.md`](reports/REPORT.md) and the [walkthrough notebook](notebooks/delay_sensitivity_walkthrough.ipynb).

## How to run

New to Python or GitHub? Follow the [step-by-step PDF guide](docs/How-to-run-airline-delay-sensitivity.pdf), with pictures.

```bash
pip install -r requirements.txt

python scripts/generate_data.py    # 100,000 synthetic respondents -> data/raw/ (a few seconds)
python scripts/train.py            # clean, score, compare three approaches, test once, save the model (under a minute)
streamlit run app.py               # demo: enter check-in details, see the group and reasons
pytest -q                          # quick checks on the 1,000-row sample
```

Run the commands from the repository root. In the app, a business traveller with a connection under one hour, a fixed meeting and inflexible plans comes out High; a first-time holiday passenger with flexible plans comes out Low.

## Repository layout

```
├── app.py                              # Streamlit demo
├── data/raw/delay_survey_sample_1000.csv   # 1,000-row sample; the full file is generated
├── data/data_dictionary.csv            # every survey question and answer
├── docs/                               # project diagram, pipeline animation and the plan for a full system
├── examples/                           # two passengers as JSON
├── notebooks/delay_sensitivity_walkthrough.ipynb
├── reports/                            # short report, results.json and figures
├── scripts/generate_data.py, train.py
├── src/delay_sensitivity/              # cleaning, score and groups, inputs, models, prediction and reasons
└── tests/test_pipeline.py
```

## Next steps

1. **Real data.** Send the survey to 50 to 100 real travellers and compare their answers with the synthetic data, then retrain on real answers.
2. **Check the groups** against real behaviour after delays, such as complaints, compensation claims and rebooking.
3. **A full system.** The plan below shows how the model would run live: booking, profile, airline records and check-in answers joined on the booking reference, a staff screen, and updates when a delay is announced or new outcomes arrive.

![Plan: how the system joins the information at check-in](docs/plan_1_data_join.png)

![Plan: what the system shows staff](docs/plan_2_staff_screen.png)

![Plan: how the system updates](docs/plan_3_updates.png)

## Tech stack

Python, pandas, NumPy, scikit-learn, Streamlit, matplotlib, pytest.

## Author

Md Farhad Rahman
