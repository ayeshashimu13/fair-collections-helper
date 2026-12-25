# Fair collections helper (demo)

A small working demo that joins two ideas into one decision for a debt collection team:

1. **Payment model:** how likely is this customer to pay next month?
2. **Vulnerability check:** does their message show a sign they need extra care?

Then it suggests a contact plan, and **a person approves or rejects it**. The tool never contacts anyone.

> A demo on public and synthetic data. Not affiliated with any company. No real customer data.

## The problem

A collections team has many customers and limited time. Treating everyone the same wastes effort.
Worse, missing a customer who is ill, grieving, or struggling can cause harm. The FCA expects firms to
spot these customers (FG21/1, CONC 7, Consumer Duty). These signs often appear only in passing, inside an ordinary message.

## The solution

- A **gradient boosting model** ranks customers by chance of paying, so light-touch contact goes to likely payers and
  affordability conversations go to those who are struggling.
- An **LLM vulnerability check** reads the latest message, using the FCA's four drivers (health, life events,
  resilience, capability). It quotes the words that triggered it and suggests a gentler step.
- **A vulnerability flag always overrides the payment score.** A person approves every suggestion, and decisions go into a log.

## Results (real numbers from this repo)

### Payment model (`train_model.py`)
Data: UCI *Default of Credit Card Clients* (Taiwan, 2005, 30,000 people). Split: 21,000 training, 9,000 test (stratified, seed 42).
22% of test customers missed the next payment.

| Approach | AUC | Misses reached by calling the riskiest 30% |
|---|---|---|
| Simple rule: "late last month" | 0.680 | n/a |
| Logistic regression | 0.754 | 60% |
| **Gradient boosting** | **0.778** | **63%** |

- Sex, marriage and education are **left out** of the model. They are only used afterwards to check fairness.
- AUC by group is similar: age bands from 0.763 (50+) to 0.781 (30-39); female 0.786, male 0.766.
- Calibration chart in the app: predicted risk tracks the real miss rate by decile.

### Vulnerability check (`evaluate_flagger.py`)
All messages are **synthetic and labelled by me**.
- **Seen set (80):** I wrote the keyword list and the LLM prompt after reading these, so the scores here are optimistic.
- **Unseen set (40):** written after both engines were frozen, and never used for tuning.

| Engine | Set | Caught (recall) | Precision | Missed | False alarms |
|---|---|---|---|---|---|
| Keyword list | seen 80 | 100% | 98% | 0 | 1 |
| LLM (Gemini 3.5 Flash-Lite) + guardrails | seen 80 | 100% | 95% | 0 | 2 |
| Keyword list | **unseen 40** | **12%** | 100% | **22 of 25** | 0 |
| LLM + guardrails | **unseen 40** | **100%** | 100% | 0 of 25 | 0 |

What this shows: the keyword list looked perfect on the messages it was built from, then caught only 3 of 25 new ones.
It also flagged "send a **breakdown** of the interest" as a health issue. The LLM understood new wording
("I've been sectioned", "fridge is empty and payday is 11 days away", "fleeing… staying in a refuge").
Its two false alarms were a student and a new retiree who were both simply planning payments. Both engines caught the one crisis-style message.

**Guardrails on the LLM** (`vulnerability.py → apply_guardrails`):
- Driver names must be one of the four FCA drivers.
- Every quoted phrase must really appear in the message, so made-up quotes are dropped.
- Crisis words force the urgent route, whatever the LLM says.
- If the LLM fails (no key, quota, bad JSON), the app falls back to the keyword engine and says so.

## Limits (please read)

- **Not collections data.** "Paid next month" on 2005 credit-card data stands in for "will pay". The model would need retraining on real collections data.
- **No time split.** The dataset has no per-customer dates, so the test customers come from the same period as training.
- **The messages are small and synthetic.** 120 messages written and labelled by one person. 25 out of 25 on 40 messages is encouraging, but it is not real-world accuracy. Real messages are messier, and the labels would need trained staff.
- **The plan thresholds (80% / 50%) are illustrative**, not tuned to any business cost.
- **The fairness check is basic**: only sex and age, and only AUC and mean prediction.
- The LLM sends message text to an external API. With real customers this would need a data protection review, or a model hosted in-house.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train_model.py            # trains the model, writes models/ and results/
python evaluate_flagger.py       # scores the flagger (LLM part needs a key)
streamlit run app.py
```

To use the LLM, put these in `.env` (locally) or in Streamlit secrets (cloud). Any OpenAI-compatible API works:
```
LLM_API_KEY=...
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_MODEL=gemini-3.5-flash-lite
```
Without a key, the app runs on the keyword engine.

## Files

| File | What it does |
|---|---|
| `train_model.py` | Cleans the public credit data, trains and compares 3 approaches, checks fairness, and saves the model and metrics |
| `vulnerability.py` | Keyword engine, LLM engine, guardrails, suggested next steps |
| `evaluate_flagger.py` | Scores both engines on the seen and unseen message sets |
| `app.py` | Streamlit app: one customer → payment chance + message check → suggested plan → approve or reject |
| `data/` | Public UCI data plus the two synthetic message sets |
| `results/` | Metrics JSON, the scored test sample and per-message predictions |

Data credit: Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository, CC BY 4.0. https://doi.org/10.24432/C55S3H

Built by Ayesha Akter Shimo, MSc Data Science, University of Manchester.
