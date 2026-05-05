# Instacart Market Basket Analysis

End-to-end behavioral analysis of 3.4 million Instacart grocery orders. Builds association rules, segments 206,209 customers into five personas, and turns the results into a prioritized cross-sell strategy.

**Full writeup:** [REPORT.md](REPORT.md)

![Executive dashboard](output/dashboard.png)

## Goals

- Identify product associations via market basket analysis (Apriori).
- Cluster customers into behavioral personas using a 30-dimensional feature vector.
- Characterize time-of-day and reorder patterns at the segment level.
- Translate findings into prioritized commercial recommendations.

## Notebooks

| Notebook | Purpose |
|---|---|
| `01_eda.ipynb` | Schema, missingness, distributions, temporal patterns |
| `02_market_basket.ipynb` | Apriori on top-150 products, association rules at lift ≥ 1.5 |
| `03_customer_clusters.ipynb` | KMeans (k = 5) on 30-dim per-user features, persona profiling |
| `04_recommendations.ipynb` | Rule-to-segment mapping, executive dashboard, recommendations |

## Tech stack

Python, pandas, NumPy, mlxtend, scikit-learn, matplotlib, seaborn.

## Reproducing

```bash
python3 -m venv venv && source venv/bin/activate
pip install pandas numpy matplotlib seaborn jupyter mlxtend scikit-learn
# Drop the Kaggle CSVs into data/, then:
jupyter nbconvert --to notebook --execute notebooks/*.ipynb --inplace
```

All deliverables (CSVs and figures) are checked into `output/`. Notebooks include executed outputs so they render on GitHub without re-running.
