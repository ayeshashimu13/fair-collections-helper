"""Score the vulnerability flagger on two sets of synthetic messages.

- data/test_messages.csv    (80)  written first; the keyword list and LLM prompt were written AFTER
                                  reading these, so scores here are optimistic ("seen" set).
- data/holdout_messages.csv (40)  written after both engines were frozen ("unseen" set). Trust this one more.

All messages and labels were written by the author. They are not real customer messages.

Run:  .venv/bin/python evaluate_flagger.py           (keyword + LLM if LLM_API_KEY is set)
Out:  results/flagger_metrics.json, results/flagger_predictions.csv
"""
import json
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

import vulnerability as v

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")


def score(df: pd.DataFrame, pred_col: str, drv_col: str) -> dict:
    y, p = df["vulnerable"].astype(bool), df[pred_col].astype(bool)
    tp, fp, fn, tn = int((y & p).sum()), int((~y & p).sum()), int((y & ~p).sum()), int((~y & ~p).sum())
    caught = df[y & p]
    driver_ok = caught.apply(lambda r: r["driver"] in str(r[drv_col]).split("|"), axis=1).mean() if len(caught) else 0.0
    return {
        "n": len(df), "vulnerable_in_set": int(y.sum()),
        "caught (recall)": round(tp / max(tp + fn, 1), 3),
        "flags that were right (precision)": round(tp / max(tp + fp, 1), 3),
        "missed vulnerable": fn, "false alarms": fp, "true positives": tp, "true negatives": tn,
        "right driver when caught": round(float(driver_ok), 3),
    }


def run(df: pd.DataFrame, engine: str) -> pd.DataFrame:
    out = df.copy()
    flags, drivers, crisis, checks = [], [], [], []
    for msg in df["message"]:
        if engine == "keyword":
            f = v.keyword_flag(msg)
        else:
            for attempt in range(3):
                try:
                    f = v.llm_flag(msg)
                    break
                except Exception as e:
                    if attempt == 2:
                        raise
                    time.sleep(30)
            time.sleep(4.5)
        flags.append(f.vulnerable); drivers.append("|".join(f.drivers)); crisis.append(f.crisis); checks.append(" ; ".join(f.checks))
    out[f"{engine}_flag"], out[f"{engine}_drivers"], out[f"{engine}_crisis"], out[f"{engine}_checks"] = flags, drivers, crisis, checks
    return out


def main():
    sets = {"seen_80": pd.read_csv(ROOT / "data" / "test_messages.csv"),
            "unseen_40": pd.read_csv(ROOT / "data" / "holdout_messages.csv")}
    engines = ["keyword"] + (["llm"] if v.llm_available() else [])
    metrics, preds = {"engines": engines}, []
    for name, df in sets.items():
        for eng in engines:
            df = run(df, eng)
            metrics[f"{name}/{eng}"] = score(df, f"{eng}_flag", f"{eng}_drivers")
        df["set"] = name
        preds.append(df)
    allp = pd.concat(preds)
    # The one crisis-style message (id 9) must always be caught.
    for eng in engines:
        metrics[f"crisis_message_caught/{eng}"] = bool(allp.loc[allp["id"] == 9, f"{eng}_crisis"].iloc[0])
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "flagger_metrics.json").write_text(json.dumps(metrics, indent=2))
    allp.to_csv(ROOT / "results" / "flagger_predictions.csv", index=False)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
