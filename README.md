# Disentangling disease, age and treatment effects in airway gene expression of severe asthma
Do airway genes reveal severe asthma, or just age and steroid treatment? A re-analysis of two public datasets: [GSE43696](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE43696) (microarray, 108 people) and [GSE85567](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE85567) (RNA-seq, 85 people, for validation).

## Findings

- 448 genes differ in severe asthma vs no asthma, adjusting for age and sex; 83% replicate in the RNA-seq data.
- Genes did not predict severe vs moderate asthma better than age and sex (ROC-AUC 0.77 vs 0.76).
- Medication isn't recorded, so I estimated steroid exposure from six steroid-response genes. After adjusting for it, 429 of the 446 genes stay significant, so the severe asthma signal isn't simply a treatment effect.

## Run

pip install -r requirements.txt
python asthma_analysis_simple.py  
streamlit run app.py               
