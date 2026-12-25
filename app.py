"""Fair collections helper: a demo on public and synthetic data.

Two parts joined into one decision:
  1. Payment-likelihood model (public UCI credit data)  -> how likely is this customer to pay?
  2. Vulnerability flagger (synthetic messages)         -> is there a sign they need extra care?
  Then: a suggested contact plan, which a person approves or rejects.

Run locally:  .venv/bin/streamlit run app.py
"""
import json
import os
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent

# Secrets: Streamlit Cloud uses st.secrets; locally we read .env.
try:
    for k in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        if k in st.secrets and not os.getenv(k):
            os.environ[k] = st.secrets[k]
except Exception:
    pass
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except Exception:
    pass

import vulnerability as v  # noqa: E402  (import after the key is set)

st.set_page_config(page_title="Fair collections helper (demo)", page_icon="🤝", layout="wide")


# ---------- load saved results ----------
@st.cache_data
def load_json(name):
    p = ROOT / "results" / name
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def load_customers():
    return pd.read_csv(ROOT / "results" / "test_scored.csv")


@st.cache_data
def load_messages():
    a = pd.read_csv(ROOT / "data" / "test_messages.csv")
    b = pd.read_csv(ROOT / "data" / "holdout_messages.csv")
    return pd.concat([a, b], ignore_index=True)


@st.cache_data(show_spinner=False)
def check_message(text, use_llm):
    return v.flag(text, use_llm=use_llm).to_dict()


model_m = load_json("model_metrics.json")
flag_m = load_json("flagger_metrics.json")
customers = load_customers()
messages = load_messages()


def plan_for(pay_prob, flag):
    """Turn the two answers into one suggested plan. Vulnerability always wins over the score."""
    if flag["crisis"]:
        return "🚨 Urgent care", "Stop collection contact. A trained colleague calls today and shares crisis support details.", "#b91c1c"
    if flag["vulnerable"]:
        return "💛 Specialist care", "Route to the specialist team. " + flag["next_step"], "#b45309"
    if pay_prob >= 0.8:
        return "📱 Light touch", "Friendly digital reminder with a pay-online link. No call needed.", "#15803d"
    if pay_prob >= 0.5:
        return "🗓️ Offer a plan", "Offer a flexible payment plan by text or email, with a call-back option.", "#1d4ed8"
    return "☎️ Affordability chat", "Agent call to do an income and expenditure check; signpost free debt advice.", "#6d28d9"


# ---------- header ----------
st.title("🤝 Fair collections helper")
st.caption(
    "A demo on public and synthetic data, built by Ayesha Akter Shimo (MSc Data Science, University of Manchester). "
    "Not affiliated with any company. No real customer data is used and nothing you type is stored."
)

with st.expander("What is this? (30-second version)", expanded=False):
    st.markdown(
        """
**The problem:** A collections team has thousands of customers and limited time. Calling everyone the same way
wastes effort, and missing a customer who is ill, grieving or struggling can cause real harm (and breaks FCA expectations).

**The solution:** Two helpers feed one suggestion:
1. **Payment model:** how likely is this customer to pay next month? (trained on 21,000 real, public credit-card records)
2. **Vulnerability check:** does their message show a sign they need extra care? (FCA's four drivers: health, life events, resilience, capability)

A **person always approves or rejects** the suggestion. The tool never contacts anyone.
        """
    )

tab1, tab2, tab3, tab4 = st.tabs(["① Try it: one customer", "② Payment model: how good?", "③ Vulnerability check: how good?", "④ Limits"])

# =====================================================================
with tab1:
    left, right = st.columns([1, 1.2], gap="large")

    with left:
        st.subheader("1. Pick a customer")
        st.caption("Real anonymous records from the public test set (the model never saw them in training).")
        band = st.radio("Show customers who are…", ["any", "likely to pay", "unlikely to pay"], horizontal=True)
        pool = customers
        if band == "likely to pay":
            pool = customers[customers["risk"] < 0.2]
        elif band == "unlikely to pay":
            pool = customers[customers["risk"] > 0.5]
        cid = st.selectbox("Customer ID", pool["ID"].tolist(), index=0)
        c = customers[customers["ID"] == cid].iloc[0]
        pay_prob = 1 - float(c["risk"])

        def status_words(s):
            return "up to date" if s <= 0 else f"{int(s)} month(s) late"

        st.markdown(
            f"""
| | |
|---|---|
| Credit limit | NT$ {int(c.credit_limit):,} |
| Age | {int(c.age)} |
| September status | {status_words(c.status_sep)} |
| August status | {status_words(c.status_aug)} |
| Months late (of last 6) | {int(c.months_late_count)} |
| Paid ÷ billed (6 months) | {c.paid_to_bill_ratio:.2f} |
"""
        )
        g = go.Figure(go.Indicator(
            mode="gauge+number", value=round(pay_prob * 100),
            number={"suffix": "%"}, title={"text": "Chance of paying next month"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#334155"},
                   "steps": [{"range": [0, 50], "color": "#ede9fe"}, {"range": [50, 80], "color": "#dbeafe"}, {"range": [80, 100], "color": "#dcfce7"}]},
        ))
        g.update_layout(height=230, margin=dict(l=20, r=20, t=50, b=10))
        st.plotly_chart(g, width="stretch")
        with st.expander("What really happened next month?"):
            st.write("❌ Missed the payment" if c.missed_next_month == 1 else "✅ Paid")

    with right:
        st.subheader("2. Read their latest message")
        st.caption("Messages are synthetic (written for this demo). Pick one or type your own.")
        mode = st.radio("Message", ["pick an example", "type my own"], horizontal=True)
        if mode == "pick an example":
            labels = [f"#{r.id}: {r.message[:80]}{'…' if len(r.message) > 80 else ''}" for r in messages.itertuples()]
            pick = st.selectbox("Example message", range(len(labels)), format_func=lambda i: labels[i], index=int(messages.index[messages["id"] == 115][0]))
            text = messages.iloc[pick]["message"]
        else:
            text = st.text_area("Customer message", "I'd like to set up a payment plan but I've just lost my job and I'm on Universal Credit.", height=100)
        st.info(f"“{text}”")

        llm_ok = v.llm_available()
        use_llm = st.toggle("Use the AI model (LLM)", value=llm_ok, disabled=not llm_ok,
                            help="If off or unavailable, a simple keyword list is used instead.")
        if not llm_ok:
            st.caption("AI model not configured here, so the keyword engine is used.")

        with st.spinner("Checking the message…"):
            f = check_message(text, use_llm)

        if f["vulnerable"]:
            st.warning(f"**Possible vulnerability:** {', '.join(v.DRIVER_LABEL[d] for d in f['drivers']) or 'unclear'}")
        else:
            st.success("No sign of vulnerability found.")
        if f["evidence"]:
            st.markdown("**Words that triggered it:** " + " · ".join(f"`{e}`" for e in f["evidence"]))
        if f["reason"]:
            st.caption(f"Reason ({f['engine']}): {f['reason']}")
        for chk in f["checks"]:
            st.caption(f"🛡️ Guardrail: {chk}")

        st.subheader("3. Suggested plan")
        title, detail, colour = plan_for(pay_prob, f)
        st.markdown(
            f"<div style='border-left:6px solid {colour};padding:10px 14px;background:#f8fafc;border-radius:6px'>"
            f"<b style='font-size:1.15em'>{title}</b><br>{detail}</div>",
            unsafe_allow_html=True,
        )
        st.caption("Rule: a vulnerability flag always overrides the payment score. Thresholds (80% / 50%) are illustrative.")

        st.subheader("4. A person decides")
        note = st.text_input("Reviewer note (optional)")
        b1, b2 = st.columns(2)
        if "log" not in st.session_state:
            st.session_state.log = []
        entry = {"time": datetime.now().strftime("%H:%M:%S"), "customer": int(cid), "pay_chance": f"{pay_prob:.0%}",
                 "flag": "|".join(f["drivers"]) or "none", "suggested": title, "note": note}
        if b1.button("✅ Approve", width="stretch"):
            st.session_state.log.append({**entry, "decision": "approved"})
        if b2.button("✋ Reject / change", width="stretch"):
            st.session_state.log.append({**entry, "decision": "rejected"})
        if st.session_state.log:
            st.markdown("**Decision log (this browser session only)**")
            log_df = pd.DataFrame(st.session_state.log)
            st.dataframe(log_df, hide_index=True, width="stretch")
            st.download_button("Download log (CSV)", log_df.to_csv(index=False), "decision_log.csv")

# =====================================================================
with tab2:
    if model_m is None:
        st.error("Run train_model.py first.")
    else:
        r = model_m["results"]
        st.markdown(
            f"**Data:** {model_m['data']}. Trained on {model_m['n_train']:,}, tested on {model_m['n_test']:,} customers it never saw. "
            f"In the test set, **{model_m['base_miss_rate_test']:.0%}** missed the next payment."
        )
        k1, k2, k3 = st.columns(3)
        best = r[model_m["best_model"]]
        k1.metric("AUC (best model)", f"{best['auc']:.3f}", f"{best['auc'] - r['rule_late_last_month']['auc']:+.3f} vs simple rule")
        k2.metric("Misses reached by calling the riskiest 30%", f"{best['capture_top30']:.0%}", "vs 30% if random")
        k3.metric("Model", model_m["best_model"].replace("_", " "))

        c1, c2 = st.columns(2)
        comp = pd.DataFrame([
            {"approach": "Simple rule: late last month", "AUC": r["rule_late_last_month"]["auc"]},
            {"approach": "Logistic regression", "AUC": r["logistic_regression"]["auc"]},
            {"approach": "Gradient boosting", "AUC": r["gradient_boosting"]["auc"]},
        ])
        fig = px.bar(comp, x="AUC", y="approach", orientation="h", text=comp["AUC"].round(3), range_x=[0.5, 0.85],
                     title="Ranking quality (AUC, higher is better)")
        fig.update_traces(marker_color=["#94a3b8", "#60a5fa", "#2563eb"])
        fig.update_layout(height=300, yaxis_title=None, margin=dict(l=10, r=10, t=50, b=10))
        c1.plotly_chart(fig, width="stretch")
        c1.caption("AUC = if you pick one customer who missed and one who paid, how often does the model rank the misser as riskier? 0.5 = coin flip, 1.0 = perfect.")

        cal = pd.DataFrame(model_m["calibration_deciles"])
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=cal["predicted"], y=cal["actual"], mode="lines+markers", name="model", line=dict(color="#2563eb")))
        fig2.add_trace(go.Scatter(x=[0, 0.8], y=[0, 0.8], mode="lines", name="perfect", line=dict(dash="dash", color="#94a3b8")))
        fig2.update_layout(title="Can we trust the percentages? (calibration)", xaxis_title="predicted chance of missing",
                           yaxis_title="share who really missed", height=300, margin=dict(l=10, r=10, t=50, b=10))
        c2.plotly_chart(fig2, width="stretch")
        c2.caption("Each dot is one tenth of customers. Dots near the dashed line mean '30% risk' really means about 30%.")

        st.markdown("#### Assurance check: does it work as well for everyone?")
        st.caption("Sex, marriage and education were **left out of the model**. We only use sex and age here to check fairness.")
        g1, g2 = st.columns(2)
        for col, key, title in [(g1, "age_band", "By age band"), (g2, "sex_label", "By sex")]:
            d = pd.DataFrame(model_m["by_group"][key]).rename(columns={"actual_miss_rate": "really missed", "mean_predicted": "predicted"})
            fg = px.bar(d.melt(id_vars=["group"], value_vars=["really missed", "predicted"]), x="group", y="value", color="variable",
                        barmode="group", title=title, color_discrete_map={"really missed": "#94a3b8", "predicted": "#2563eb"})
            fg.update_layout(height=280, yaxis_tickformat=".0%", yaxis_title=None, xaxis_title=None, legend_title=None, margin=dict(l=10, r=10, t=50, b=10))
            col.plotly_chart(fg, width="stretch")
            col.dataframe(d[["group", "n", "auc"]].round(3), hide_index=True, width="stretch")

        st.markdown("#### What the plan rules would mean for 500 test customers")
        st.caption("Before any message is read, so no vulnerability flags here.")
        routes = customers["risk"].map(lambda x: plan_for(1 - x, {"crisis": False, "vulnerable": False, "next_step": ""})[0])
        rc = routes.value_counts().reset_index()
        rc.columns = ["plan", "customers"]
        st.plotly_chart(px.bar(rc, x="customers", y="plan", orientation="h", height=240).update_layout(yaxis_title=None, margin=dict(l=10, r=10, t=10, b=10)), width="stretch")

# =====================================================================
with tab3:
    if flag_m is None:
        st.warning("Run evaluate_flagger.py to see scores.")
    else:
        st.markdown(
            "Tested on **synthetic** messages written for this demo: an **80-message set** seen while building the rules "
            "(optimistic), and a **40-message set written afterwards** and never used for tuning (more honest)."
        )
        rows = []
        for key, val in flag_m.items():
            if "/" in key and not key.startswith("crisis"):
                s, eng = key.split("/")
                rows.append({"set": "seen (80)" if s.startswith("seen") else "unseen (40)", "engine": "AI model (LLM)" if eng == "llm" else "keyword list",
                             "caught (recall)": val["caught (recall)"], "precision": val["flags that were right (precision)"],
                             "missed": val["missed vulnerable"], "false alarms": val["false alarms"], "right driver": val["right driver when caught"]})
        t = pd.DataFrame(rows)
        fig = px.bar(t, x="set", y="caught (recall)", color="engine", barmode="group", text=t["caught (recall)"].map("{:.0%}".format),
                     title="Share of vulnerable customers caught (higher is better)",
                     color_discrete_map={"keyword list": "#94a3b8", "AI model (LLM)": "#2563eb"})
        fig.update_layout(height=320, yaxis_tickformat=".0%", yaxis_range=[0, 1.05], margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")
        st.markdown("**Takeaway:** the keyword list looked perfect on the messages it was built from, then caught only 3 of 25 new ones. "
                    "The AI model caught all 25, with no false alarms on the unseen set. Small synthetic sets, so treat this as a sanity check.")
        st.dataframe(t, hide_index=True, width="stretch")
        st.caption("Recall matters most here: missing a vulnerable person is worse than a false alarm, because a person checks every flag anyway.")
        preds = ROOT / "results" / "flagger_predictions.csv"
        if preds.exists():
            with st.expander("See every test message and what each engine said"):
                st.dataframe(pd.read_csv(preds), hide_index=True, width="stretch")

# =====================================================================
with tab4:
    st.markdown(
        """
**Be careful with these results:**
- **Not collections data.** The payment model uses public 2005 Taiwanese credit-card data. "Paid next month" stands in
  for "will make a payment". Real collections customers behave differently; the model would need retraining on real data.
- **No time split.** The data has no dates per customer, so the test set comes from the same month as training. A real
  check would train on older months and test on later ones.
- **Synthetic messages.** I wrote all 120 test messages and their labels myself. Real messages are messier and the labels
  would need trained staff. Treat the vulnerability scores as a sanity check, not real-world accuracy.
- **The plan thresholds (80% / 50%) are made up** to show the idea. A real team would set them with the business and test them.
- **The AI model can be wrong.** That is why it only suggests: quotes are checked against the message, crisis words force
  an urgent route, and a person approves every decision.
- **Fairness check is basic.** Only sex and age are checked, and only for ranking quality (AUC) and average predictions.

**Built with:** Python, scikit-learn (gradient boosting), Streamlit, Plotly, an OpenAI-compatible LLM API (Gemini) with a keyword fallback.
        """
    )
