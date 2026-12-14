import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st

st.set_page_config(page_title="Engagement and Retention Analytics", layout="wide")
NAVY, TEAL, RED, AMB, GREY = "#14213d", "#2a9d8f", "#c0392b", "#e9a23b", "#9aa5b1"
PROFILES = ["Active engaged (2+ products)", "Active but low-product (1 product)", "Inactive disengaged", "Inactive high-balance"]
PCOL = {PROFILES[0]: TEAL, PROFILES[1]: AMB, PROFILES[2]: GREY, PROFILES[3]: RED}


@st.cache_data
def load():
    d = pd.read_csv("bank_data.csv")
    hv = float(d.Balance.quantile(0.75))
    d["HighBal"] = d.Balance >= hv
    d["PBand"] = np.where(d.NumOfProducts == 1, "1", np.where(d.NumOfProducts == 2, "2", "3-4"))
    d["Profile"] = np.select(
        [(d.IsActiveMember == 0) & d.HighBal, d.IsActiveMember == 0, d.NumOfProducts >= 2],
        [PROFILES[3], PROFILES[2], PROFILES[0]], default=PROFILES[1])
    nz = d[d.Balance > 0].Balance
    d["BalBand"] = pd.cut(d.Balance, [-1, 0, nz.quantile(0.33), nz.quantile(0.66), 1e12], labels=["Zero balance", "Low", "Mid", "High"])
    cal = d.groupby(["IsActiveMember", "PBand"]).Exited.mean()
    lo, hi = 1 - cal.max(), 1 - cal.min()
    d["RSI"] = [round((1 - cal[(a, p)] - lo) / (hi - lo) * 100, 1) for a, p in zip(d.IsActiveMember, d.PBand)]
    d["RSI tier"] = pd.cut(d.RSI, [-1, 33, 66, 101], labels=["Weak (0-33)", "Moderate (34-66)", "Strong (67-100)"])
    return d, hv


df, HV = load()
st.title("Customer Engagement and Product Utilisation Analytics")
st.caption("European retail bank file, 10,000 customers. Churn means the customer has left the bank (Exited = 1). "
           "Patterns shown are associations in this one snapshot, not proof of cause.")

# ---------------- sidebar filters
st.sidebar.header("Filters")
eng = st.sidebar.multiselect("Engagement", ["Active", "Inactive"], default=["Active", "Inactive"])
geo = st.sidebar.multiselect("Geography", sorted(df.Geography.unique()), default=sorted(df.Geography.unique()))
pmin, pmax = st.sidebar.slider("Number of products", 1, 4, (1, 4))
bmax = float(np.ceil(df.Balance.max()))
bal = st.sidebar.slider("Balance range", 0.0, bmax, (0.0, bmax), step=1000.0)
smax = float(np.ceil(df.EstimatedSalary.max()))
sal = st.sidebar.slider("Estimated salary range", 0.0, smax, (0.0, smax), step=1000.0)
st.sidebar.caption(f"High-balance means the top 25% of all customers by balance: {HV:,.0f} or more.")

amap = {"Active": 1, "Inactive": 0}
f = df[df.IsActiveMember.isin([amap[e] for e in eng]) & df.Geography.isin(geo) & df.NumOfProducts.between(pmin, pmax)
       & df.Balance.between(*bal) & df.EstimatedSalary.between(*sal)]
if f.empty:
    st.warning("No customers match these filters. Widen a filter to see results.")
    st.stop()
st.sidebar.metric("Customers in view", f"{len(f):,}")


def rate(x):
    return x.Exited.mean() if len(x) else np.nan


def pct(v):
    return "n/a" if pd.isna(v) else f"{v * 100:.1f}%"


# ---------------- KPI row
ch_in, ch_ac = rate(f[f.IsActiveMember == 0]), rate(f[f.IsActiveMember == 1])
err = ch_in / ch_ac if (not pd.isna(ch_in) and not pd.isna(ch_ac) and ch_ac > 0) else np.nan
two = f[f.NumOfProducts == 2]
pdi = (1 - rate(two)) / (1 - rate(f)) if len(two) and rate(f) < 1 else np.nan
hb = f[f.HighBal]
hbdr = (hb.IsActiveMember == 0).mean() if len(hb) else np.nan
c1, c0 = f[f.HasCrCard == 1], f[f.HasCrCard == 0]
cc = (rate(c0) - rate(c1)) * 100 if len(c1) and len(c0) else np.nan
k = st.columns(6)
k[0].metric("Churn rate", pct(rate(f)))
k[1].metric("Engagement Retention Ratio", "n/a" if pd.isna(err) else f"{err:.2f}x", help="Churn of inactive members divided by churn of active members.")
k[2].metric("Product Depth Index (2 products)", "n/a" if pd.isna(pdi) else f"{pdi:.2f}", help="Retention of 2-product customers divided by retention of all customers in view. 1.00 = average.")
k[3].metric("High-Balance Disengagement", pct(hbdr), help="Share of high-balance customers who are inactive.")
k[4].metric("Credit Card Stickiness", "n/a" if pd.isna(cc) else f"{cc:+.1f} pp", help="Retention with a card minus retention without, in percentage points.")
k[5].metric("Avg Relationship Strength", f"{f.RSI.mean():.0f}/100")

tab1, tab2, tab3, tab4 = st.tabs(["Engagement vs churn", "Product utilisation impact", "High-value disengaged detector", "Retention strength scoring"])

# ---------------- module 1
with tab1:
    g = f.groupby("Profile").Exited.agg(["size", "mean"]).reindex(PROFILES).dropna().reset_index()
    a, b = st.columns([3, 2])
    fig = px.bar(g, x="Profile", y=g["mean"] * 100, color="Profile", color_discrete_map=PCOL, text=[f"{m*100:.1f}%<br>n={n:,}" for m, n in zip(g["mean"], g["size"])])
    fig.update_layout(showlegend=False, yaxis_title="Churn rate (%)", xaxis_title=None, height=380, margin=dict(t=30))
    a.plotly_chart(fig, width="stretch")
    g2 = f.groupby("IsActiveMember").Exited.agg(["size", "mean"]).reset_index()
    g2["lab"] = g2.IsActiveMember.map({1: "Active", 0: "Inactive"})
    fig2 = px.bar(g2, x="lab", y=g2["mean"] * 100, color="lab", color_discrete_map={"Active": TEAL, "Inactive": RED}, text=[f"{m*100:.1f}%" for m in g2["mean"]])
    fig2.update_layout(showlegend=False, yaxis_title="Churn rate (%)", xaxis_title=None, height=380, margin=dict(t=30))
    b.plotly_chart(fig2, width="stretch")
    st.caption("Profiles: Active engaged = active with 2+ products. Active but low-product = active with 1 product. Inactive high-balance = inactive with balance in the top 25%. Inactive disengaged = all other inactive customers.")

# ---------------- module 2
with tab2:
    a, b = st.columns(2)
    p = f.groupby("NumOfProducts").Exited.agg(["size", "mean"]).reset_index()
    fig = px.bar(p, x="NumOfProducts", y=p["mean"] * 100, text=[f"{m*100:.1f}%<br>n={n:,}" for m, n in zip(p["mean"], p["size"])], color_discrete_sequence=[NAVY])
    fig.update_layout(yaxis_title="Churn rate (%)", xaxis_title="Number of products", height=380, margin=dict(t=30), xaxis=dict(dtick=1))
    a.plotly_chart(fig, width="stretch")
    h = f.pivot_table(index="IsActiveMember", columns="NumOfProducts", values="Exited", aggfunc="mean") * 100
    h.index = h.index.map({1: "Active", 0: "Inactive"})
    fig = px.imshow(h, text_auto=".1f", color_continuous_scale="RdYlGn_r", zmin=0, zmax=100, aspect="auto", labels=dict(x="Products", y="", color="Churn %"))
    fig.update_layout(height=380, margin=dict(t=30))
    b.plotly_chart(fig, width="stretch")
    s1, s2 = rate(f[f.NumOfProducts == 1]), rate(f[f.NumOfProducts >= 2])
    t34 = f[f.NumOfProducts >= 3]
    st.markdown(f"**Single product:** {pct(s1)} churn. **Two or more:** {pct(s2)}. **Three or four products:** {pct(rate(t34))} (n={len(t34):,}). "
                "More products is not always better: churn falls at two products and then jumps sharply at three or four.")
    cg = f.groupby(["IsActiveMember", "HasCrCard"]).Exited.mean().mul(100).reset_index()
    cg["Active"] = cg.IsActiveMember.map({1: "Active", 0: "Inactive"})
    cg["Card"] = cg.HasCrCard.map({1: "Has credit card", 0: "No credit card"})
    fig = px.bar(cg, x="Card", y="Exited", color="Active", barmode="group", color_discrete_map={"Active": TEAL, "Inactive": RED}, text=cg.Exited.round(1))
    fig.update_layout(yaxis_title="Churn rate (%)", xaxis_title=None, height=340, margin=dict(t=30))
    st.plotly_chart(fig, width="stretch")
    st.caption("Credit card ownership shows almost no difference in churn in this file.")

# ---------------- module 3
with tab3:
    st.markdown("Find high-balance customers who are inactive. These are the customers whose loss would cost the most.")
    thr = st.slider("High-balance threshold", 0.0, bmax, float(HV), step=1.0)
    only_stay = st.checkbox("Only customers still with the bank (not yet churned)", value=True)
    cand = f[(f.Balance >= thr) & (f.IsActiveMember == 0)]
    if only_stay:
        cand = cand[cand.Exited == 0]
    allhb = f[f.Balance >= thr]
    m = st.columns(4)
    m[0].metric("High-balance customers", f"{len(allhb):,}")
    m[1].metric("Of which inactive", pct((allhb.IsActiveMember == 0).mean()) if len(allhb) else "n/a")
    m[2].metric("Churn of inactive high-balance", pct(rate(allhb[allhb.IsActiveMember == 0])))
    m[3].metric("Balance held by flagged customers", f"{cand.Balance.sum() / 1e6:,.1f}M")
    st.write(f"**{len(cand):,} customers flagged.**")
    show = cand.sort_values("Balance", ascending=False)[["CustomerId", "Geography", "Age", "Tenure", "NumOfProducts", "HasCrCard", "Balance", "EstimatedSalary", "RSI"]]
    st.dataframe(show.head(200), width="stretch", hide_index=True)
    st.download_button("Download flagged list (CSV)", show.to_csv(index=False).encode(), "flagged_customers.csv", "text/csv")
    bg = f.groupby(["BalBand", "IsActiveMember"], observed=True).Exited.mean().mul(100).reset_index()
    bg.columns = ["Balance band", "IsActiveMember", "Churn"]
    bg["Active"] = bg.IsActiveMember.map({1: "Active", 0: "Inactive"})
    fig = px.bar(bg, x="Balance band", y="Churn", color="Active", barmode="group", color_discrete_map={"Active": TEAL, "Inactive": RED}, text=bg.Churn.round(0))
    fig.update_layout(yaxis_title="Churn rate (%)", height=340, margin=dict(t=30))
    st.plotly_chart(fig, width="stretch")

# ---------------- module 4
with tab4:
    st.markdown("**Relationship Strength Index (0-100)** scores each customer on activity and product count, using the retention rate seen for that combination in this file. "
                "Higher means a stickier relationship. It was calibrated on this full file; the paper tests it on a hold-out sample.")
    t = f.groupby("RSI tier", observed=True).Exited.agg(["size", "mean"]).reset_index()
    a, b = st.columns(2)
    fig = px.bar(t, x="RSI tier", y=t["mean"] * 100, color="RSI tier", color_discrete_map={"Weak (0-33)": RED, "Moderate (34-66)": AMB, "Strong (67-100)": TEAL},
                 text=[f"{m*100:.1f}%<br>n={n:,}" for m, n in zip(t["mean"], t["size"])])
    fig.update_layout(showlegend=False, yaxis_title="Churn rate (%)", xaxis_title=None, height=360, margin=dict(t=30))
    a.plotly_chart(fig, width="stretch")
    fig = px.histogram(f, x="RSI", nbins=20, color_discrete_sequence=[NAVY])
    fig.update_layout(yaxis_title="Customers", height=360, margin=dict(t=30))
    b.plotly_chart(fig, width="stretch")
    st.subheader("Score one customer")
    c = st.columns(2)
    ia = c[0].selectbox("Activity", ["Active", "Inactive"])
    npd = c[1].selectbox("Number of products", [1, 2, 3, 4], index=1)
    row = df[(df.IsActiveMember == amap[ia]) & (df.NumOfProducts == npd)]
    if row.empty:
        st.info("No customers in the file have this combination.")
    else:
        st.metric("Relationship Strength Index", f"{row.RSI.iloc[0]:.0f}/100", help=f"Observed churn for this combination: {row.Exited.mean()*100:.1f}% (n={len(row):,})")
        st.write(f"Observed churn for {ia.lower()} customers with {npd} product(s): **{row.Exited.mean()*100:.1f}%** (n={len(row):,}).")
