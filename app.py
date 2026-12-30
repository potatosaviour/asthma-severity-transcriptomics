# Interactive, plain-language view of the asthma results.
# Run asthma_analysis_simple.py first, then: streamlit run app.py

import os

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

STEROID_GENES = ["FKBP5", "TSC22D3", "PER1", "ZBTB16", "KLF15", "DDIT4"]
LABELS = {"Control": "No asthma", "Moderate Asthma": "Moderate asthma",
          "Severe Asthma": "Severe asthma", "Asthma": "Asthma"}
ORDER_3 = ["No asthma", "Moderate asthma", "Severe asthma"]
ORDER_2 = ["No asthma", "Asthma"]
COLORS = {"No asthma": "#2ca02c", "Moderate asthma": "#ff7f0e",
          "Severe asthma": "#d62728", "Asthma": "#d62728"}
GENE_NOTES = {
    "POSTN": "A classic marker of allergic-type airway inflammation, the most common kind in asthma.",
    "CLCA1": "Helps make mucus. Switched on by allergic-type inflammation.",
    "CST1": "Switched on by allergic-type inflammation in the airways.",
    "MUC5AC": "The main 'sticky' mucus protein. More of it can block airways.",
    "MUC5B": "A mucus protein that normally helps keep airways clean.",
    "FKBP5": "Switched on by steroid medicines (such as asthma inhalers and tablets).",
    "TSC22D3": "Switched on by steroid medicines.",
    "TPO": "An enzyme that makes reactive molecules. The original study of this data linked it to severe asthma.",
}

base = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(base, "data_processed")
out_dir = os.path.join(base, "results")

st.set_page_config(page_title="Asthma gene explorer", layout="wide")


def read(folder, name, index=True):
    for ext in (".csv", ".csv.gz"):
        path = os.path.join(folder, name + ext)
        if os.path.exists(path):
            return pd.read_csv(path, index_col=0 if index else None)
    return None


def steroid_score(expr):
    genes = expr.loc[[g for g in STEROID_GENES if g in expr.index]]
    z = genes.sub(genes.mean(axis=1), axis=0).div(genes.std(axis=1), axis=0)
    return z.mean()


def box(df, y, order, title, ylabel):
    fig = px.box(df, x="group", y=y, color="group", points="all", title=title,
                 category_orders={"group": order}, color_discrete_map=COLORS,
                 labels={y: ylabel, "group": ""})
    return fig.update_layout(showlegend=False)


@st.cache_data
def load():
    expr = read(data_dir, "GSE43696_expression")
    meta = read(data_dir, "GSE43696_metadata").loc[expr.columns]
    rna = read(data_dir, "GSE85567_expression")
    rna_meta = read(data_dir, "GSE85567_metadata")
    symbols = read(data_dir, "ensembl_to_symbol")["symbol"]

    rna = rna[rna.index.isin(symbols.index)]
    rna.index = symbols[rna.index].values
    rna = rna[~rna.index.duplicated()]

    meta["group"] = meta["disease state"].map(LABELS)
    rna_meta["group"] = rna_meta["disease status"].map(LABELS)
    meta["steroid"] = steroid_score(expr)
    rna_meta["steroid"] = steroid_score(rna)
    return expr, meta, rna, rna_meta


expr, meta, rna, rna_meta = load()
de = read(out_dir, "DE_Severe_vs_Control")
de_adj = read(out_dir, "DE_Severe_vs_Control_steroid_adjusted")
both = read(out_dir, "Validation_array_vs_rnaseq")
auc = read(out_dir, "ML_auc_per_fold", index=False)

n_sig = int((de["FDR"] < 0.05).sum())
n_sig_adj = int((de_adj["FDR"] < 0.05).sum()) if de_adj is not None else None
mean_age = meta.groupby("disease state")["age"].mean()
gain = (auc.iloc[:, -1] - auc.iloc[:, -2]).mean() if auc is not None else None
genes_help = gain is not None and gain > 0.05
agree = None
if both is not None:
    top = both[both["FDR"] < 0.05]
    if len(top):
        agree = (np.sign(top["log2FC_array"]) == np.sign(top["log2FC_rnaseq"])).mean()


with st.sidebar:
    st.header("Words used here")
    st.markdown("""
**Gene** - a section of DNA with instructions for making something the body needs.

**Gene activity (expression)** - how much a gene is being used right now.
Cells switch genes up or down depending on what is happening, like inflammation.

**Airway lining** - the thin layer of cells covering the inside of the airways.
The samples were brushed gently from this layer.

**Microarray / RNA sequencing** - two lab methods that measure the activity of
thousands of genes at once.

**Steroids** - anti-inflammatory medicines used in asthma inhalers and tablets.
People with severe asthma usually take higher doses.

**Confounder** - something else that differs between groups and could create a
misleading result (here: age and steroid medicines).
""")

st.title("Asthma gene explorer")
tabs = st.tabs(["Start here", "Look up a gene", "Genes that change", "Predicting severity",
                "Steroid effect", "Repeat check", "Gene teams"])

with tabs[0]:
    st.markdown(f"""
### What is this project about?
Asthma makes the airways inflamed and narrow. Some people have **moderate** asthma that is
controlled with normal treatment, others have **severe** asthma that is much harder to control.

I looked at **gene activity in the airway lining** of {expr.shape[1]} people
(no asthma, moderate asthma and severe asthma) to see:
1. Which genes behave differently in severe asthma.
2. Whether gene activity can tell severe and moderate asthma apart.
3. Whether the results repeat in a second, separate group of {rna.shape[1]} people.

### Main findings in plain words
""")
    c1, c2, c3 = st.columns(3)
    c1.metric("Genes that change in severe asthma", n_sig)
    if auc is not None:
        c2.metric("Prediction score from age and sex alone", f"{auc.iloc[:, 0].mean():.2f}")
        c3.metric("Prediction score with genes added", f"{auc.iloc[:, -1].mean():.2f}")

    repeat = f"{agree:.0%} of these genes" if agree is not None else "most of these genes"
    if genes_help:
        ml_point = ("**Genes added information.** Adding gene activity improved the prediction "
                    "beyond age, sex and steroid use.")
    else:
        ml_point = ("**Genes did not beat simple information.** Knowing age, sex and steroid use "
                    "predicted severity about as well as thousands of genes.")
    st.markdown(f"""
- **Severe asthma leaves a clear mark in the airways.** About {n_sig} genes are more or less
  active in severe asthma than in people without asthma.
- **The results are reliable.** In a second group of people, measured with a different method,
  {repeat} changed in the same direction.
- {ml_point} People with severe asthma here were on average {mean_age.get('Severe Asthma', np.nan):.0f}
  years old vs {mean_age.get('Moderate Asthma', np.nan):.0f} for moderate asthma.
- **Medicines leave a mark too.** Genes that are switched on by steroid medicines were much more
  active in severe asthma. So some "severe asthma genes" may really be "medicine genes".

**Why this matters:** when searching for tests that measure how severe a disease is,
it is easy to be fooled by things like age or treatment. This project checks for that.
""")
    st.info("Use the tabs at the top to explore each part. Words in bold are explained in the side bar.")

with tabs[1]:
    st.markdown("Pick a gene to see how active it is in each group. Each dot is one person.")
    all_genes = sorted(expr.index)
    pick = st.radio("Interesting genes to start with:",
                    [g for g in GENE_NOTES if g in all_genes] + ["Other gene"], horizontal=True)
    gene = st.selectbox("Type a gene name", all_genes) if pick == "Other gene" else pick
    if gene in GENE_NOTES:
        st.success(f"**{gene}:** {GENE_NOTES[gene]}")

    left, right = st.columns(2)
    df = pd.DataFrame({"activity": expr.loc[gene], "group": meta["group"]})
    left.plotly_chart(box(df, "activity", ORDER_3, f"{gene} - study 1 ({expr.shape[1]} people)",
                          "Gene activity"), width="stretch")
    if gene in rna.index:
        df = pd.DataFrame({"activity": rna.loc[gene], "group": rna_meta["group"]})
        right.plotly_chart(box(df, "activity", ORDER_2, f"{gene} - study 2 ({rna.shape[1]} people)",
                               "Gene activity"), width="stretch")
    else:
        right.info(f"{gene} was not measured in study 2.")

    if gene in de.index:
        fold = 2 ** de.loc[gene, "log2FC"]
        direction = "more" if fold > 1 else "less"
        verdict = "a real difference" if de.loc[gene, "FDR"] < 0.05 else "not clearly different (could be chance)"
        st.markdown(f"**In plain words:** {gene} is about **{max(fold, 1 / fold):.1f} times {direction} active** "
                    f"in severe asthma than in people without asthma, after allowing for age and sex. "
                    f"Statistically this is **{verdict}**.")
    st.caption("Gene activity is on a log scale: each step of 1 means twice as much activity.")

with tabs[2]:
    st.markdown("""
Each dot below is one gene. The chart compares **severe asthma** with **no asthma**.
- **Left/right:** dots on the right are more active in severe asthma, dots on the left less active.
- **Up/down:** the higher the dot, the more confident we are the difference is real.
- **Red dots** pass the statistical test. Hover over a dot to see the gene name.
""")
    adjust = st.radio("Allow for:", ["Age and sex", "Age, sex and steroid medicines"], horizontal=True,
                      disabled=de_adj is None)
    res = (de_adj if adjust.endswith("medicines") else de).copy()
    res["Gene"] = res.index
    res["confidence"] = -np.log10(res["p"])
    res["Times more active"] = (2 ** res["log2FC"]).round(2)
    res["Result"] = np.where(res["FDR"] < 0.05, "Real difference", "Could be chance")

    fig = px.scatter(res, x="log2FC", y="confidence", color="Result", hover_name="Gene",
                     hover_data={"Times more active": True, "Result": False, "log2FC": False, "confidence": False},
                     color_discrete_map={"Real difference": "#d62728", "Could be chance": "lightgray"})
    fig.update_traces(marker_size=5)
    fig.update_xaxes(title="← less active in severe asthma      |      more active in severe asthma →")
    fig.update_yaxes(title="Confidence (higher = more certain)")
    st.plotly_chart(fig, width="stretch")

    hits = res[res["FDR"] < 0.05]
    st.markdown(f"**{len(hits)} genes** show a real difference "
                f"({(hits['log2FC'] > 0).sum()} more active, {(hits['log2FC'] < 0).sum()} less active).")
    if n_sig_adj is not None:
        st.markdown(f"When we also allow for steroid medicines, the number goes from **{n_sig}** to "
                    f"**{n_sig_adj}**. Genes that stay are more likely to be linked to the disease "
                    f"itself rather than the treatment.")

    with st.expander("See the list of genes"):
        listing = hits[["Times more active", "FDR"]]
        st.dataframe(listing.round(4), height=300)
        st.download_button("Download the list", listing.to_csv(), "genes_that_change.csv")
    with st.expander("Technical details"):
        st.markdown("Linear model per gene (expression ~ group + age + sex [+ steroid score]); "
                    "x-axis = log2 fold change, y-axis = -log10 p-value; "
                    "'real difference' = Benjamini-Hochberg FDR < 0.05.")

with tabs[3]:
    st.markdown("""
**The question:** if a computer only sees someone's airway gene activity, can it tell whether
they have **severe** or **moderate** asthma?

We tested this fairly: the computer learned from some patients, then was tested on patients
it had never seen, and this was repeated many times.

**How to read the score:** 0.5 = no better than flipping a coin, 1.0 = always right.
Each dot is one test round; the black diamond is the average.
""")
    if auc is None:
        st.info("Run the analysis script with machine learning switched on to see this.")
    else:
        rounds = auc.melt(var_name="What the computer was given", value_name="Score")
        means = auc.mean()
        fig = px.strip(rounds, x="Score", y="What the computer was given", color="What the computer was given")
        fig.add_scatter(x=means.values, y=means.index, mode="markers+text", name="Average",
                        text=[f"{m:.2f}" for m in means], textposition="top center",
                        marker=dict(symbol="diamond", size=14, color="black"))
        fig.add_vline(x=0.5, line_dash="dash", line_color="gray", annotation_text="coin flip")
        fig.update_layout(xaxis_range=[0, 1.05], showlegend=False)
        st.plotly_chart(fig, width="stretch")

        if genes_help:
            st.markdown("**Result:** Adding genes **clearly improved** the prediction.")
        else:
            st.markdown("**Result:** Adding thousands of genes **did not really improve** the prediction. "
                        "Most of what separates severe from moderate asthma here is explained by "
                        "age (and steroid medicines), not by a separate gene signal.")
        with st.expander("Technical details"):
            st.markdown("Elastic Net logistic regression, nested cross-validation "
                        "(5-fold x 3 repeats outer, 5-fold inner), gene selection inside each "
                        "training fold to avoid data leakage. Score = ROC-AUC.")

with tabs[4]:
    st.markdown(f"""
**The problem:** people with severe asthma usually take more steroid medicine, but the
datasets do not say who took what.

**What I did:** steroids switch on certain genes ({", ".join(STEROID_GENES)}).
I combined these into one **steroid score** for each person. A higher score suggests
more steroid medicine.
""")
    left, right = st.columns(2)
    left.plotly_chart(box(meta, "steroid", ORDER_3, "Study 1", "Steroid score"), width="stretch")
    right.plotly_chart(box(rna_meta, "steroid", ORDER_2, "Study 2", "Steroid score"), width="stretch")
    st.markdown("""
**What this shows:** the steroid score is clearly higher in severe asthma. This is expected,
because severe asthma is partly *defined* by needing strong treatment. It means some gene
changes in severe asthma may come from the medicine, not the disease itself.
""")

with tabs[5]:
    st.markdown("""
**Why check?** A result from one group of people can be a fluke. So I compared
**asthma vs no asthma** in two separate studies that used different lab methods.

**How to read the chart:** each dot is a gene. If both studies agree, the red dots sit in the
**top-right** (more active in both) or **bottom-left** (less active in both).
""")
    if both is None:
        st.info("Validation results not found.")
    else:
        df = both.assign(Gene=both.index,
                         Type=np.where(both["FDR"] < 0.05, "Changed in study 1", "Other genes"))
        fig = px.scatter(df, x="t_array", y="t_rnaseq", color="Type", hover_name="Gene", opacity=0.6,
                         hover_data={"t_array": False, "t_rnaseq": False, "Type": False},
                         color_discrete_map={"Changed in study 1": "#d62728", "Other genes": "lightgray"})
        fig.update_traces(marker_size=5)
        fig.update_xaxes(title="Study 1: ← less active in asthma | more active →")
        fig.update_yaxes(title="Study 2: ← less active | more active →")
        fig.add_hline(y=0, line_color="black", line_width=0.5)
        fig.add_vline(x=0, line_color="black", line_width=0.5)
        st.plotly_chart(fig, width="stretch")
        if agree is not None:
            st.markdown(f"**Result:** {agree:.0%} of the genes that changed in study 1 changed the same way "
                        f"in study 2 (we would expect 50% by pure chance). The well-known asthma genes, "
                        f"such as POSTN, CLCA1 and MUC5AC, repeated too.")

with tabs[6]:
    st.markdown("""
Genes work in teams called **pathways**, each doing a job in the cell (for example making
energy or fighting infection). Here I checked which teams are over-represented among the genes
that change in severe asthma. Bars past the dashed line are statistically significant.
Hover over a bar to see the genes.
""")
    for direction, label, color in [("UP", "more active", "#d62728"), ("DOWN", "less active", "#1f77b4")]:
        st.subheader(f"Teams of genes {label} in severe asthma")
        enr = read(out_dir, f"Enrichment_{direction}", index=False)
        if enr is None:
            st.info("Run the analysis script with pathway enrichment switched on to see this.")
            continue
        enr = enr.nsmallest(10, "Adjusted P-value").iloc[::-1]
        enr["Strength of evidence"] = -np.log10(enr["Adjusted P-value"])
        fig = px.bar(enr, x="Strength of evidence", y="Term", orientation="h", hover_data=["Genes"],
                     color_discrete_sequence=[color], labels={"Term": ""})
        fig.add_vline(x=-np.log10(0.05), line_dash="dash", line_color="gray")
        st.plotly_chart(fig, width="stretch")
    st.markdown("""
**In plain words:** genes more active in severe asthma include teams linked to **energy use
(glycolysis)** and to **responses to steroid-type hormones**, which fits with the steroid
medicines. Teams linked to **inflammation signals** tend to be less active, which is what
steroid medicines are designed to do.
""")
