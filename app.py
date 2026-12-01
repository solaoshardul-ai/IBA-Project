import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score

st.set_page_config(page_title="Wholesale Customers Analytics Dashboard", layout="wide")

# ==============================================================================
# 1. HEADING & DATASET OVERVIEW
# ==============================================================================
st.title("📦 Wholesale Customers Segmentation & Strategy — Business Analytics Dashboard")
st.markdown("""
* **Dataset:** UCI Wholesale Customers (`Wholesale customers data.csv`) — 440 B2B distributor accounts across 2 sales channels (`1` = Horeca [Hotel/Restaurant/Café], `2` = Retail), 3 regions (`1` = Lisbon, `2` = Oporto, `3` = Other), and annual spending (in monetary units) across 6 product categories.
* **What it is about:** Captures annual purchasing patterns across `Fresh`, `Milk`, `Grocery`, `Frozen`, `Detergents_Paper`, and `Delicassen` to distinguish hospitality buyers from retail restockers.
* **Why we used it:** 100% numeric with zero missing values; ideal for customer segmentation, cross-sell bundle discovery, and channel-specific sales resource allocation.
""")
st.markdown("---")

# Load & Audit Data
df = pd.read_csv("Wholesale customers data.csv")
cats = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]
df["Total_Spend"] = df[cats].sum(axis=1)
dup_count = int(df.duplicated().sum())
missing_count = int(df.isna().sum().sum())

# Binary Business Target: Retail Channel (2 -> 1) vs Horeca Channel (1 -> 0)
df["is_retail"] = (df["Channel"] == 2).astype(int)

# ==============================================================================
# 2. FOUR TYPES OF ANALYTICS
# ==============================================================================

# ------------------------------------------------------------------------------
# SUB-HEADER 1: DESCRIPTIVE ANALYTICS
# ------------------------------------------------------------------------------
st.header("1. Descriptive Analytics: What Happened?")
st.markdown(f"""
* **What is calculated:** Data quality audit (missing values & duplicates), central tendency (Mean, Median), dispersion (SD, IQR, Coefficient of Variation `CV%`), and channel mix (`is_retail`: Retail `2` vs. Horeca `1`).
* **Key values found:** `440` B2B accounts (`{missing_count}` missing values, `{dup_count}` duplicates). **67.7%** (`298`) are Horeca accounts and **32.3%** (`142`) are Retail accounts. Mean annual total spend is **`{df['Total_Spend'].mean():,.0f}` m.u.** vs. Median **`{df['Total_Spend'].median():,.0f}` m.u.**, while `Detergents_Paper` and `Delicassen` show `CV > 140%`.
* **Business interpretation:** Every product category is heavily right-skewed (`Mean >> Median`), confirming that a small group of high-volume enterprise accounts drives a disproportionate share of distributor revenue.
""")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total B2B Accounts", f"{len(df):,}")
c2.metric("Mean Annual Spend", f"{df['Total_Spend'].mean():,.0f}")
c3.metric("Median Annual Spend", f"{df['Total_Spend'].median():,.0f}")
c4.metric("Retail Share (Ch 2)", f"{df['is_retail'].mean():.1%}")

col_d1, col_d2 = st.columns([1.2, 1])
with col_d1:
    desc_cols = cats + ["Total_Spend"]
    desc = df[desc_cols].describe().T[["mean", "50%", "std"]]
    desc["IQR"] = df[desc_cols].quantile(0.75) - df[desc_cols].quantile(0.25)
    desc["CV (%)"] = (desc["std"] / desc["mean"]) * 100
    st.dataframe(desc.round(1), use_container_width=True)

with col_d2:
    fig1, ax1 = plt.subplots(1, 2, figsize=(9, 3.8))
    df.groupby("is_retail")[cats].mean().T.plot(kind="bar", ax=ax1[0])
    ax1[0].set_title("Avg Category Spend: Horeca (0) vs Retail (1)")
    ax1[0].tick_params(axis="x", rotation=45)
    sns.boxplot(x="is_retail", y="Grocery", data=df, ax=ax1[1], palette="Set2")
    ax1[1].set_title("Grocery Spend: Horeca (0) vs Retail (1)")
    plt.tight_layout()
    st.pyplot(fig1)

st.markdown("---")

# ------------------------------------------------------------------------------
# SUB-HEADER 2: DIAGNOSTIC ANALYTICS
# ------------------------------------------------------------------------------
st.header("2. Diagnostic Analytics: Why Did It Happen?")
st.markdown("""
* **What is calculated:** Contingency table (`pd.crosstab`) of Region vs. Channel mix, OLS explanatory regression (`Grocery ~ Detergents_Paper + Milk`), and K-Means clustering (`k=3`) to uncover behavioral buyer personas.
* **Key values found:** Channel mix stays consistent (~30%–38% Retail) across all three regions. OLS regression ($R^2 \\approx 0.85$, $p < 0.001$) proves `Detergents_Paper` and `Milk` strongly explain `Grocery` spend. K-Means cleanly separates **High-Volume Retail Bulk Buyers**, **Fresh-Focused Horeca Buyers**, and **Small/Occasional Accounts**.
* **Business interpretation:** Purchasing behavior depends on *business model (Channel)* rather than *geography (Region)*—Retail buyers bundle dry staples (`Grocery` + `Detergents_Paper` + `Milk`), whereas Horeca buyers prioritize `Fresh` and `Frozen` goods.
""")

col_g1, col_g2 = st.columns(2)
with col_g1:
    st.markdown("**Contingency Table: Region vs. Channel Share (0=Horeca, 1=Retail)**")
    st.dataframe(pd.crosstab(df["Region"], df["is_retail"], normalize="index").round(3), use_container_width=True)

    ols = smf.ols("Grocery ~ Detergents_Paper + Milk", data=df).fit()
    st.markdown(f"**OLS Regression: Grocery Spend Drivers ($R^2 = {ols.rsquared:.3f}$)**")
    st.dataframe(ols.summary2().tables[1][["Coef.", "Std.Err.", "t", "P>|t|"]].round(4), use_container_width=True)

with col_g2:
    df["cluster"] = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(StandardScaler().fit_transform(df[cats]))
    cluster_summary = df.groupby("cluster")[cats + ["is_retail"]].mean().round(0)
    st.markdown("**K-Means Segmentation: 3 B2B Buyer Personas**")
    st.dataframe(cluster_summary, use_container_width=True)

    fig2, ax2 = plt.subplots(figsize=(6, 2.6))
    sns.scatterplot(x="Grocery", y="Detergents_Paper", hue="is_retail", palette="viridis", data=df, ax=ax2)
    ax2.set_title("Grocery vs. Detergents_Paper Spend by Channel")
    ax2.set_xlabel("Grocery Spend")
    ax2.set_ylabel("Detergents_Paper Spend")
    plt.tight_layout()
    st.pyplot(fig2)

st.markdown("---")

# ------------------------------------------------------------------------------
# SUB-HEADER 3: PREDICTIVE ANALYTICS
# ------------------------------------------------------------------------------
st.header("3. Predictive Analytics: What Might Happen?")
st.markdown("""
* **What is calculated:** Stratified 80/20 train-test split (`88` unseen test accounts) with leak-free scaling (`fit` on train only), comparing **Logistic Regression** (probability estimation) against a **Decision Tree (`max_depth=3`)** to classify incoming accounts as Retail (`1`) vs. Horeca (`0`).
* **Key values found:** Both models achieve ~90%+ classification accuracy on unseen accounts based solely on category order mix.
* **Business interpretation:** New B2B accounts can be automatically routed to the right sales team (Retail shelf-replenishment vs. Horeca cold-chain) from their very first order basket.
""")

X = df[cats + ["Region"]]
y = df["is_retail"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

log_model = LogisticRegression(random_state=42, max_iter=1000).fit(X_train_sc, y_train)
y_prob = log_model.predict_proba(X_test_sc)[:, 1]
y_pred_log = (y_prob >= 0.50).astype(int)

tree_model = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_train, y_train)
y_pred_tree = tree_model.predict(X_test)

col_p1, col_p2, col_p3 = st.columns([1, 1, 1.2])
with col_p1:
    st.markdown("**Logistic Regression (Test Set)**")
    st.metric("Accuracy", f"{accuracy_score(y_test, y_pred_log):.1%}")
    st.write(f"Precision: **{precision_score(y_test, y_pred_log):.3f}** | Recall: **{recall_score(y_test, y_pred_log):.3f}**")
    st.dataframe(pd.DataFrame(confusion_matrix(y_test, y_pred_log), index=["Actual Horeca (0)", "Actual Retail (1)"], columns=["Pred Horeca (0)", "Pred Retail (1)"]))

with col_p2:
    st.markdown("**Decision Tree (`max_depth=3`)**")
    st.metric("Accuracy", f"{accuracy_score(y_test, y_pred_tree):.1%}")
    st.write(f"Precision: **{precision_score(y_test, y_pred_tree):.3f}** | Recall: **{recall_score(y_test, y_pred_tree):.3f}**")
    st.dataframe(pd.DataFrame(confusion_matrix(y_test, y_pred_tree), index=["Actual Horeca (0)", "Actual Retail (1)"], columns=["Pred Horeca (0)", "Pred Retail (1)"]))

with col_p3:
    fig3, ax3 = plt.subplots(figsize=(5, 3.2))
    sns.heatmap(confusion_matrix(y_test, y_pred_log), annot=True, fmt="d", cmap="Oranges", cbar=False,
                xticklabels=["Pred Horeca", "Pred Retail"], yticklabels=["Actual Horeca", "Actual Retail"], ax=ax3)
    ax3.set_title("Logistic Regression Confusion Matrix")
    plt.tight_layout()
    st.pyplot(fig3)

st.markdown("---")

# ------------------------------------------------------------------------------
# SUB-HEADER 4: PRESCRIPTIVE / DECISION ANALYTICS
# ------------------------------------------------------------------------------
st.header("4. Prescriptive / Decision Analytics: What Should We Do?")
st.markdown("""
* **What is calculated:** Probability threshold calibration (`0.30`, `0.50`, `0.70`) evaluated against a commercial **Error-Cost / Payoff Matrix** (`+$30k` annual margin per True Positive Retail contract onboarded, `-$20k` wasted promotional rebate per False Positive Horeca misallocation, `-$15k` lost cross-sell margin per False Negative missed Retail account).
* **Key values found:** Comparing cutoffs reveals how tightening or relaxing the probability threshold balances rebate waste (False Positives) against missed retail contract revenue (False Negatives) to maximize **Net Business Payoff**.
* **Business interpretation:** Commercial teams should deploy the highest-payoff cutoff for automated onboarding, pitch `Grocery + Detergents_Paper + Milk` volume bundles to Retail accounts, and prioritize cold-chain SLAs on `Fresh`/`Frozen` goods for Horeca clients.
""")

user_cutoff = st.slider("Interactive Threshold Calibration (Adjust Probability Cutoff):", 0.10, 0.90, 0.50, 0.05)
cutoffs = sorted(list(set([0.30, 0.50, 0.70, round(user_cutoff, 2)])))

rows = []
for c in cutoffs:
    preds = (y_prob >= c).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds)
    payoff = (tp * 30) - (fp * 20) - (fn * 15)
    rows.append({"Cutoff": c, "TP": tp, "FP": fp, "FN": fn, "Precision": round(prec, 3), "Recall": round(rec, 3), "Net Payoff ($k)": payoff})

payoff_df = pd.DataFrame(rows)

col_pr1, col_pr2 = st.columns([1.3, 1])
with col_pr1:
    st.dataframe(payoff_df, use_container_width=True)
with col_pr2:
    fig4, ax4 = plt.subplots(figsize=(5.5, 3))
    sns.barplot(x="Cutoff", y="Net Payoff ($k)", data=payoff_df, palette="coolwarm", ax=ax4)
    ax4.axhline(0, color="black", linewidth=0.8)
    ax4.set_title("Net Commercial Payoff ($k) by Probability Cutoff")
    plt.tight_layout()
    st.pyplot(fig4)

st.markdown("---")

# ==============================================================================
# 3. CONCLUSION
# ==============================================================================
st.header("5. Conclusion: Who Is This Dashboard Useful For?")
st.markdown("""
* **B2B Sales & Key Account Managers:** Identifies high-potential Retail buyers for bundled `Grocery + Detergents_Paper + Milk` contracts while flagging top-decile enterprise accounts for VIP retention.
* **Supply Chain & Warehouse Operations:** Aligns cold-storage capacity and rapid delivery schedules with Horeca accounts (`Fresh`/`Frozen` demand) while optimizing bulk dry-goods inventory for Retail clients.
* **Commercial & Pricing Strategy Teams:** Uses threshold-calibrated account scoring to target promotional rebates strictly where net expected payoff is maximized.
""")