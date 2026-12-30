# Airway gene expression in moderate vs severe asthma.
# GSE43696 (microarray, 108 people) is the main dataset; GSE85567 (RNA-seq, 85 people) is for validation.

import os
import warnings

import GEOparse
import gseapy as gp
import matplotlib.pyplot as plt
import mygene
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore", category=ConvergenceWarning)

RUN_ML = True            # ~15 min
RUN_ENRICHMENT = True    # needs internet
STEROID_GENES = ["FKBP5", "TSC22D3", "PER1", "ZBTB16", "KLF15", "DDIT4"]
KNOWN_GENES = ["POSTN", "CLCA1", "SERPINB2", "CST1", "MUC5AC", "MUC5B", "FKBP5"]
RNASEQ_URL = ("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE85nnn/GSE85567/suppl/"
              "GSE85567_RNASeq_normalizedcounts.txt.gz")

base = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(base, "data_processed")
out_dir = os.path.join(base, "results")
cache_dir = os.path.join(base, "geo_cache")
for d in (data_dir, out_dir, cache_dir):
    os.makedirs(d, exist_ok=True)


def read_characteristics(gse, rename=None):
    rows = []
    for gsm, sample in gse.gsms.items():
        row = {"sample": rename(sample) if rename else gsm}
        for item in sample.metadata["characteristics_ch1"]:
            key, value = item.split(":", 1)
            row[key.strip().lower()] = value.strip()
        rows.append(row)
    return pd.DataFrame(rows).set_index("sample")


def steroid_score(expr):
    genes = expr.loc[[g for g in STEROID_GENES if g in expr.index]]
    z = genes.sub(genes.mean(axis=1), axis=0).div(genes.std(axis=1), axis=0)
    return z.mean()


def fit_per_gene(expr, meta, covariates, term):
    X = sm.add_constant(meta[covariates])
    rows = []
    for gene in expr.index:
        fit = sm.OLS(expr.loc[gene].values, X).fit()
        rows.append([gene, fit.params[term], fit.tvalues[term], fit.pvalues[term]])
    res = pd.DataFrame(rows, columns=["gene", "log2FC", "t", "p"]).set_index("gene")
    res["FDR"] = multipletests(res["p"], method="fdr_bh")[1]
    return res.sort_values("p")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, name), dpi=150)
    plt.show()


# --- GSE43696 (microarray) ---
array_file = os.path.join(data_dir, "GSE43696_expression.csv")
array_meta_file = os.path.join(data_dir, "GSE43696_metadata.csv")

if not os.path.exists(array_file):
    gse = GEOparse.get_GEO("GSE43696", destdir=cache_dir, silent=True)
    expr = gse.pivot_samples("VALUE")
    meta = read_characteristics(gse)

    probe_gene = list(gse.gpls.values())[0].table.set_index("ID")["GENE_SYMBOL"].dropna()
    expr = expr[expr.index.isin(probe_gene.index)].copy()

    # quantile normalisation
    ref = np.sort(expr.values, axis=0).mean(axis=1)
    ranks = expr.rank(method="first").astype(int) - 1
    for col in expr.columns:
        expr[col] = ref[ranks[col].values]

    # several probes per gene: keep the most highly expressed one
    expr["gene"] = probe_gene[expr.index]
    expr["mean"] = expr.drop(columns="gene").mean(axis=1)
    expr = (expr.sort_values("mean", ascending=False)
                .drop_duplicates("gene")
                .set_index("gene")
                .drop(columns="mean"))

    expr.to_csv(array_file)
    meta.loc[expr.columns].to_csv(array_meta_file)

expr = pd.read_csv(array_file, index_col=0)
meta = pd.read_csv(array_meta_file, index_col=0).loc[expr.columns]
print(f"Microarray: {expr.shape[0]} genes, {expr.shape[1]} samples")
print(meta["disease state"].value_counts())


# --- GSE85567 (RNA-seq) ---
rna_file = os.path.join(data_dir, "GSE85567_expression.csv")
rna_meta_file = os.path.join(data_dir, "GSE85567_metadata.csv")

if not os.path.exists(rna_file):
    counts = pd.read_csv(RNASEQ_URL, sep=r"\s+", index_col=0)
    rna = np.log2(counts + 1)
    gse = GEOparse.get_GEO("GSE85567", destdir=cache_dir, silent=True)
    # titles look like "AEC RNAseq_502d_4e7d"; the count file uses "502d_4e7d"
    rna_meta = read_characteristics(
        gse, rename=lambda s: s.metadata["title"][0].replace("AEC RNAseq_", "").strip())
    rna.to_csv(rna_file)
    rna_meta.loc[rna.columns].to_csv(rna_meta_file)

rna = pd.read_csv(rna_file, index_col=0)
rna_meta = pd.read_csv(rna_meta_file, index_col=0)
print(f"\nRNA-seq: {rna.shape[0]} genes, {rna.shape[1]} samples")
print(rna_meta["disease status"].value_counts())

symbol_file = os.path.join(data_dir, "ensembl_to_symbol.csv")
if not os.path.exists(symbol_file):
    hits = mygene.MyGeneInfo().querymany(list(rna.index), scopes="ensembl.gene", fields="symbol",
                                         species="human", as_dataframe=True, verbose=False)
    hits[~hits.index.duplicated()]["symbol"].dropna().to_csv(symbol_file)
symbols = pd.read_csv(symbol_file, index_col=0)["symbol"]

rna = rna[rna.index.isin(symbols.index)]
rna.index = symbols[rna.index].values
rna = rna[~rna.index.duplicated()]


# --- confounders ---
print("\nMean age by group:")
print(meta.groupby("disease state")["age"].mean().round(1))
print("\nSex by group:")
print(pd.crosstab(meta["disease state"], meta["gender"]))

# medication isn't recorded, so estimate steroid exposure from steroid-response genes
meta["steroid"] = steroid_score(expr)
rna_meta["steroid"] = steroid_score(rna)

groups = ["Control", "Moderate Asthma", "Severe Asthma"]
steroid_by_group = [meta.loc[meta["disease state"] == g, "steroid"] for g in groups]
print("\nMean steroid score by group:")
print(meta.groupby("disease state")["steroid"].mean().round(2))
print(f"Kruskal-Wallis p = {stats.kruskal(*steroid_by_group).pvalue:.2g}")


# --- differential expression: severe asthma vs control ---
meta["moderate"] = (meta["disease state"] == "Moderate Asthma").astype(int)
meta["severe"] = (meta["disease state"] == "Severe Asthma").astype(int)
meta["male"] = (meta["gender"] == "male").astype(int)

print("\nFitting a model per gene (about a minute)...")
de = fit_per_gene(expr, meta, ["moderate", "severe", "age", "male"], "severe")
de.to_csv(os.path.join(out_dir, "DE_Severe_vs_Control.csv"))
print(f"FDR < 0.05: {(de['FDR'] < 0.05).sum()} genes")

# the score is built from the steroid genes, so leave them out of the adjusted results
de_adj = fit_per_gene(expr, meta, ["moderate", "severe", "age", "male", "steroid"], "severe")
de_adj = de_adj.drop(STEROID_GENES, errors="ignore")
de_adj.to_csv(os.path.join(out_dir, "DE_Severe_vs_Control_steroid_adjusted.csv"))

sig = set(de.index[de["FDR"] < 0.05]) - set(STEROID_GENES)
sig_adj = set(de_adj.index[de_adj["FDR"] < 0.05])
print(f"Steroid-adjusted: {len(sig_adj)} genes "
      f"(kept {len(sig & sig_adj)}, lost {len(sig - sig_adj)}, new {len(sig_adj - sig)})")
print(de_adj.head(10).round(4))

fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(de["log2FC"], -np.log10(de["p"]), s=6,
           c=np.where(de["FDR"] < 0.05, "red", "lightgray"))
for gene in de.index[:10]:
    ax.text(de.loc[gene, "log2FC"], -np.log10(de.loc[gene, "p"]), gene, fontsize=8)
ax.set(xlabel="log2 fold change", ylabel="-log10 p",
       title="Severe asthma vs control (adjusted for age and sex)")
save(fig, "1_volcano.png")


# --- prediction: severe vs moderate asthma ---
# Nested CV: the outer folds score the model, GridSearchCV tunes it on the training part only.
# Gene selection sits inside the pipeline so it never sees the test patients.
if RUN_ML:
    asthma = meta[meta["disease state"] != "Control"]
    y = asthma["severe"].values
    X_clin = asthma[["age", "male", "steroid"]]
    X_genes = expr[asthma.index].T.drop(columns=STEROID_GENES, errors="ignore")
    X_all = pd.concat([X_clin, X_genes], axis=1)

    logreg = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression())])
    logreg_grid = {"clf__C": [0.1, 1]}

    enet = Pipeline([
        ("prep", ColumnTransformer([
            ("clin", StandardScaler(), list(X_clin.columns)),
            ("genes", Pipeline([("select", SelectKBest(f_classif)), ("scale", StandardScaler())]),
             list(X_genes.columns)),
        ])),
        ("clf", LogisticRegression(solver="saga", l1_ratio=0.5, max_iter=5000, class_weight="balanced")),
    ])
    enet_grid = {"prep__genes__select__k": [200, 1000],
                 "clf__C": [0.1, 1],
                 "clf__l1_ratio": [0.2, 0.5, 1.0]}

    models = {
        "Age+sex": (logreg, logreg_grid, X_clin[["age", "male"]]),
        "Age+sex+steroid": (logreg, logreg_grid, X_clin),
        "Age+sex+steroid+genes": (enet, enet_grid, X_all),
    }
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=1)
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

    auc = {}
    print("\nSevere vs moderate asthma, ROC-AUC:")
    for name, (model, grid, X) in models.items():
        auc[name] = []
        for train, test in outer.split(X, y):
            search = GridSearchCV(model, grid, cv=inner, scoring="roc_auc", n_jobs=-1)
            search.fit(X.iloc[train], y[train])
            auc[name].append(roc_auc_score(y[test], search.predict_proba(X.iloc[test])[:, 1]))
        print(f"  {name}: {np.mean(auc[name]):.3f} +/- {np.std(auc[name]):.3f}")

    auc = pd.DataFrame(auc)
    auc.to_csv(os.path.join(out_dir, "ML_auc_per_fold.csv"), index=False)
    gain = auc["Age+sex+steroid+genes"] - auc["Age+sex+steroid"]
    print(f"  Genes added: {gain.mean():+.3f} AUC, better in {(gain > 0).mean():.0%} of folds")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    bars = ax.barh(auc.columns, auc.mean(), xerr=auc.std(ddof=0))
    ax.bar_label(bars, fmt="%.2f", label_type="center", color="white")
    ax.axvline(0.5, linestyle="--", color="gray")
    ax.set(xlim=(0, 1), xlabel="ROC-AUC (0.5 = chance)", title="Severe vs moderate asthma")
    save(fig, "2_ml_comparison.png")

    # refit on everyone to see which features the model uses (the AUCs above are the honest scores)
    final = GridSearchCV(enet, enet_grid, cv=inner, scoring="roc_auc").fit(X_all, y)
    best = final.best_estimator_
    kept = best.named_steps["prep"].named_transformers_["genes"].named_steps["select"].get_support()
    coef = pd.Series(best.named_steps["clf"].coef_[0],
                     index=list(X_clin.columns) + list(X_genes.columns[kept]))
    coef = coef[coef != 0].sort_values(key=abs, ascending=False)
    coef.to_csv(os.path.join(out_dir, "ElasticNet_features.csv"))
    print(f"\nBest settings: {final.best_params_}")
    print(f"{len(coef)} features kept (positive = higher in severe):")
    print(coef.head(10).round(3))


# --- pathway enrichment ---
if RUN_ENRICHMENT:
    libraries = ["GO_Biological_Process_2023", "KEGG_2021_Human", "MSigDB_Hallmark_2020"]
    hits = de[de["FDR"] < 0.05]
    for direction, genes in [("UP", hits.index[hits["log2FC"] > 0]),
                             ("DOWN", hits.index[hits["log2FC"] < 0])]:
        # background = every gene on the array, since only those could be found
        enr = gp.enrichr(gene_list=list(genes), gene_sets=libraries,
                         background=list(expr.index), outdir=None).results
        enr = enr.sort_values("Adjusted P-value")
        enr.to_csv(os.path.join(out_dir, f"Enrichment_{direction}.csv"), index=False)
        print(f"\nTop pathways, {direction} in severe asthma:")
        print(enr[["Term", "Adjusted P-value", "Genes"]].head(5).to_string(index=False))


# --- validation in RNA-seq (asthma vs control, since it has no severity groups) ---
meta["asthma"] = (meta["disease state"] != "Control").astype(int)
de_array = fit_per_gene(expr, meta, ["asthma", "age", "male"], "asthma")

# no age or sex for the RNA-seq samples, so a plain Welch t-test
is_asthma = (rna_meta["disease status"] == "Asthma").values
t, p = stats.ttest_ind(rna.loc[:, is_asthma], rna.loc[:, ~is_asthma], axis=1, equal_var=False)
de_rna = pd.DataFrame({"log2FC": rna.loc[:, is_asthma].mean(axis=1) - rna.loc[:, ~is_asthma].mean(axis=1),
                       "t": t, "p": p}, index=rna.index)

both = de_array.join(de_rna, how="inner", lsuffix="_array", rsuffix="_rnaseq")
both.to_csv(os.path.join(out_dir, "Validation_array_vs_rnaseq.csv"))
rho = stats.spearmanr(both["t_array"], both["t_rnaseq"])[0]

top = both[both["FDR"] < 0.05]
same = np.sign(top["log2FC_array"]) == np.sign(top["log2FC_rnaseq"])
binom_p = stats.binomtest(int(same.sum()), len(top), 0.5, alternative="greater").pvalue
print(f"\n{len(both)} shared genes, rho = {rho:.2f}")
print(f"{len(top)} microarray hits: {same.mean():.0%} same direction in RNA-seq (p = {binom_p:.2g}), "
      f"{(same & (top['p_rnaseq'] < 0.05)).sum()} also p < 0.05")
print("\nKnown genes, asthma vs control:")
print(both.reindex(KNOWN_GENES)[["log2FC_array", "p_array", "log2FC_rnaseq", "p_rnaseq"]].round(4))

rna_steroid = [rna_meta.loc[~is_asthma, "steroid"], rna_meta.loc[is_asthma, "steroid"]]
print(f"\nRNA-seq steroid score: control {rna_steroid[0].mean():.2f}, asthma {rna_steroid[1].mean():.2f}, "
      f"Mann-Whitney p = {stats.mannwhitneyu(*rna_steroid).pvalue:.2g}")

fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.scatter(both["t_array"], both["t_rnaseq"], s=3, alpha=0.3, color="gray")
ax.scatter(top["t_array"], top["t_rnaseq"], s=10, color="red", label="FDR < 0.05 in microarray")
ax.axhline(0, color="black", linewidth=0.5)
ax.axvline(0, color="black", linewidth=0.5)
ax.set(xlabel="t, microarray (GSE43696)", ylabel="t, RNA-seq (GSE85567)",
       title=f"Asthma vs control in both datasets (rho = {rho:.2f})")
ax.legend()
save(fig, "3_validation.png")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
ax1.boxplot(steroid_by_group)
ax1.set_xticklabels(["Control", "Moderate", "Severe"])
ax1.set(title="GSE43696 (microarray)", ylabel="Steroid score")
ax2.boxplot(rna_steroid)
ax2.set_xticklabels(["Control", "Asthma"])
ax2.set_title("GSE85567 (RNA-seq)")
save(fig, "4_steroid_score.png")

print(f"\nResults saved in {out_dir}")
