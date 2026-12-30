# Predicting airline passenger delay sensitivity at check-in

Md Farhad Rahman · personal data science project · December 2026

All results come from 100,000 synthetic survey respondents whose shares follow published US travel figures. They show the method working end to end, not how real passengers behave.

## 1. Problem

Flight delays do not hurt every passenger equally. Business travellers value delay time at about $286 an hour, against $123 for leisure travellers (Landau et al., 2015), yet most airlines treat every delayed passenger the same way. Knowing at check-in who is most sensitive would let an airline protect tight connections, rebook those passengers first and keep them updated.

**Goal:** place each passenger in a Low, Medium or High delay sensitivity group, using only information available at check-in.

## 2. Data

No public dataset labels delay sensitivity, so I designed a 34-question passenger survey. Its 100,000 synthetic respondents follow published figures where they exist: 26% business trips (Airlines for America, 2026) and 76.8% of US flights on time (U.S. Department of Transportation, 2026). The data contains realistic problems on purpose: cleaning removed 4,310 careless responses and corrected contradictory answers, leaving 95,690. Blanks stay as their own category because they are not random.

![Satisfaction by delay](figures/satisfaction_by_delay.png)

## 3. Building the target

| Question | Sub-score (0-100) | Weight |
| --- | --- | --- |
| Q29 Delay accepted before dissatisfied | Tolerance | 0.25 |
| Q30 Satisfaction at 15, 30, 60, 120, 240 minutes (reversed) | Scenario | 0.30 |
| Q31 Reaction to a 2-hour delay | Reaction | 0.20 |
| Q32 Importance of arriving on time | Importance | 0.10 |
| Q33 Extra willing to pay for punctuality | Pay | 0.15 |

The weighted sum is the Delay Sensitivity Index. The five parts agree strongly (Cronbach's alpha 0.90). The data is split 60/20/20 first, and k-means with three clusters is fitted **on the training set only**: Low 34.6%, Medium 30.7%, High 34.6%. A split of the index into thirds agrees closely (Cohen's kappa 0.93).

## 4. Models

Three approaches predict the group from 61 inputs known at check-in (the survey's delay questions, attitude questions, gender and income are never inputs). Settings and decision weights were chosen on the validation set, and each approach was tested once.

| Test set (19,138 passengers) | Accuracy | Macro F1 | F1 Low / Medium / High | Train macro F1 |
| --- | --- | --- | --- | --- |
| Trip purpose rule | 53.1% | 0.528 | 0.58 / 0.38 / 0.63 | |
| **Logistic regression** | **57.4%** | **0.572** | 0.64 / 0.41 / 0.67 | 0.579 |
| Random forest (depth 12) | 56.8% | 0.570 | 0.61 / 0.43 / 0.67 | 0.589 |

![Model comparison](figures/model_comparison.png)

Both models beat the rule by about 4 points of macro F1. The random forest was no better and fitted the training data more closely, so logistic regression is used: it is as accurate and easy to explain. Low and High passengers are mixed up only 6.9% of the time; most errors are between neighbouring groups, and Medium is the hardest group.

**Fairness.** Accuracy is 57.2% for women and 57.7% for men, and 3 to 5 points lower for ages 18-24 and 65+. First-time passengers with no travel history can still be scored (macro F1 0.541).

## 5. What drives sensitivity

![Drivers](figures/drivers.png)

A business trip multiplies the odds of High rather than Low by 3.5; a fixed commitment after landing by 2.0 and a connection under one hour by 1.7. Flexible plans and a free ticket change lower them.

## 6. Demo

`streamlit run app.py` opens a form for a passenger's check-in details and shows the group, confidence, top reasons and a suggested action. A business traveller with a connection under one hour, a fixed meeting and gold loyalty status comes out **High (0.99)**; a first-time holiday passenger with flexible plans comes out **Low (0.75)**.

## 7. Limits and next steps

- The data is synthetic, and stated answers about hypothetical delays can overstate sensitivity.
- Next: collect 50 to 100 real survey answers and compare them with the synthetic data, then retrain on real answers and check the groups against real behaviour after delays.

## References

- Airlines for America. (2026). *Air travelers in America: Key findings of a survey conducted by Ipsos.*
- Landau, S., Gosling, G., Small, K. A., & Adler, T. (2015). *Measuring air carrier passengers' values of time by trip component.* Transportation Research Board, Paper 16-4101.
- U.S. Department of Transportation. (2026). *Air travel consumer report* (December 2025 issue).
