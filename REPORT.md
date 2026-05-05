# Instacart Market Basket Analysis
## Customer Segmentation, Association Rules, and a Cross-Sell Strategy from 3.4 Million Grocery Orders

**Author:** Fadi Batshon
**Status:** Portfolio research project
**Repository:** https://github.com/fadibatshon01/instacart-analysis

![Executive dashboard](output/dashboard.png)

---

## Abstract

Online grocery platforms compete on assortment, delivery speed, and personalization. Personalization in particular depends on three operational primitives: knowing which products are co-purchased, knowing who is buying them, and knowing when. This study uses the public Instacart Online Grocery Shopping Dataset (3.4 million orders, 206,209 anonymized customers, 49,688 products, 32.4 million line-items) to build all three layers end-to-end. I apply the Apriori algorithm to a stratified sample of orders restricted to the top-150 most-purchased products, recovering 36 association rules at lift ≥ 1.5 — the strongest centered on organic produce (Organic Yellow Onion ↔ Organic Garlic, lift 3.50). I then engineer a 30-dimensional per-user feature vector (cadence, basket size, reorder rate, time-of-day mix, 21-department mix), standardize, and fit KMeans (k = 5 selected by elbow plus silhouette). Five behaviorally distinct personas emerge, the most valuable of which — *Loyal Weekly Fresh Shoppers* — comprises 24.0% of users but generates 57.9% of all line-items (item-share-to-user-share ratio of 2.41×) and reorders 69.9% of items they buy. Mapping each association rule to the cluster whose department mix most over-indexes on its antecedent reveals that **all 36 rules target the same segment**, unifying the cross-sell strategy. From these results I derive five prioritized commercial recommendations and discuss their expected impact, the dataset's limitations, and directions for further work.

**Keywords:** market basket analysis, association rules, customer segmentation, KMeans clustering, retail analytics, e-commerce personalization

---

## 1. Introduction

### 1.1 Motivation

Online grocery delivery has grown from a niche convenience offering into a multi-tens-of-billions retail vertical, with Instacart, Amazon Fresh, Walmart, and DoorDash competing for share. Among the levers that scale a grocery delivery business — assortment breadth, delivery latency, fulfillment economics, and personalization — personalization is uniquely sensitive to the depth and quality of behavioral analysis. A retailer that can answer *which products customers tend to buy together*, *which customers behave alike*, and *when those customers are most receptive* can compound incremental basket size, repeat purchase rate, and conversion on every transaction.

This project performs that three-layer analysis end-to-end on a real dataset of comparable scale to a quarterly snapshot of a regional grocery delivery business.

### 1.2 Research questions

The analysis is organized around four questions:

1. **Co-purchase structure.** Which products are bought together at rates substantially above what independence would predict, and how strong are those associations?
2. **Customer segmentation.** Can users be grouped into a small number of behaviorally distinct personas using only their purchase history, and how interpretable are the resulting segments?
3. **Temporal behavior.** When does each segment shop, and how regularly do they reorder the same items?
4. **Commercial action.** How do the answers to (1)–(3) translate into prioritized commercial recommendations — what to push, to whom, and when?

### 1.3 Contribution and approach

The project is delivered as four executable Jupyter notebooks (`01_eda`, `02_market_basket`, `03_customer_clusters`, `04_recommendations`) plus this consolidated brief. Each notebook produces a CSV deliverable and a set of figures, all of which are checked into the repository for review without re-execution. Methodology choices, parameter settings, and trade-offs are documented in the relevant sections below.

---

## 2. Data

### 2.1 Source and scope

The dataset is the *Instacart Online Grocery Shopping Dataset 2017*, released by Instacart for a Kaggle competition. It contains anonymized order histories for 206,209 customers across a 4-week per-customer shopping window. No price, margin, or customer-demographic information is included; every recommendation in this brief is therefore *volume-based*, and ranking changes if margin data were available is flagged in §7.

### 2.2 Schema

Six tables, all keyed on integer IDs:

| Table | Rows | Description |
|---|---:|---|
| `orders` | 3,421,083 | One row per order. Fields: `order_id`, `user_id`, `eval_set` ∈ {prior, train, test}, `order_number`, `order_dow` (0–6, Sun–Sat), `order_hour_of_day` (0–23), `days_since_prior_order` (NaN for the user's first order). |
| `order_products__prior` | 32,434,489 | Line-items for each user's *historical* orders. Fields: `order_id`, `product_id`, `add_to_cart_order`, `reordered` (1 if the product appeared in any earlier order by the same user). |
| `order_products__train` | 1,384,617 | Line-items for each user's most recent order — held out as the original Kaggle target. Not used in this study; behavioral analysis is restricted to the prior set. |
| `products` | 49,688 | `product_id` → `product_name`, `aisle_id`, `department_id`. |
| `aisles` | 134 | `aisle_id` → aisle name. |
| `departments` | 21 | `department_id` → department name. |

### 2.3 Coverage and known limitations

- Each user has between 4 and 100 prior orders, and the per-user shopping window spans roughly four weeks. The dataset is therefore a snapshot rather than a longitudinal panel.
- `days_since_prior_order` is null on each user's first observed order by construction. This is the only systematic missingness; no imputation is required.
- No SKU price, margin, geography, demographic, or device information is available.
- The 4-week window precludes seasonality analysis. All time-of-day / day-of-week patterns are within-week; weekly or yearly cycles cannot be characterized.

### 2.4 Preprocessing

All tables were loaded with explicit compact dtypes (`int8` / `int16` / `int32`, `float32` for `days_since_prior_order`) to keep the 32-million-row line-item table under one gigabyte of memory on commodity hardware. The behavioral analysis joins `order_products__prior` with `orders` (filtered to `eval_set == 'prior'`), `products`, and `departments` on integer keys, producing a fact table of 32,434,489 enriched line-items used uniformly across notebooks 02–04.

---

## 3. Methodology

### 3.1 Exploratory analysis (Notebook 01)

I profile the schema, missingness, and core distributions: orders per user, basket size, days between orders, hour-of-day × day-of-week order volume, top products, and department-level reorder rates. These distributions inform the parameter choices in subsequent notebooks (e.g. the long right tail of basket size motivates clipping for visualization, and the bimodal `days_since_prior_order` distribution motivates including cadence in the clustering feature set).

### 3.2 Association rule mining (Notebook 02)

#### 3.2.1 Formalism

For an itemset *X* in a transaction database of *N* baskets:

$$\text{support}(X) = \frac{|\{T : X \subseteq T\}|}{N}$$

For a candidate rule *X* ⇒ *Y* with disjoint *X* and *Y*:

$$\text{confidence}(X \Rightarrow Y) = \frac{\text{support}(X \cup Y)}{\text{support}(X)}$$

$$\text{lift}(X \Rightarrow Y) = \frac{\text{confidence}(X \Rightarrow Y)}{\text{support}(Y)}$$

Confidence answers *given X, what fraction of baskets also contain Y*; lift normalizes by Y's marginal frequency, so lift > 1 indicates positive association above chance.

#### 3.2.2 Computational scaling

The full transaction matrix is 3.2 million baskets × 49,688 products. Apriori's candidate generation step has worst-case complexity exponential in vocabulary size, and the dense one-hot representation alone would require ~160 GB at 32-bit floats — infeasible on commodity hardware. Two reductions make the problem tractable while preserving the strongest signals:

1. **Vocabulary reduction.** Restrict to the 150 most frequent products. These products account for 32.5% of all line-items and capture the staples on which actionable cross-sell rules depend; rules involving long-tail SKUs are almost always low-support and commercially marginal.
2. **Transaction sampling.** Take a uniform random sample of 500,000 orders (≈16% of the population) using a fixed random seed. This produces a basket matrix of ~485k baskets × 150 products at ~12% density, which fits in memory and gives stable support estimates for any rule with population support ≥ 1%.

#### 3.2.3 Parameter selection

| Parameter | Value | Justification |
|---|---|---|
| `min_support` | 0.01 | A rule with population support below 1% has too small an addressable basket count (~32k orders) to drive a measurable platform-wide KPI. |
| `min_lift` | 1.5 | Lift ≥ 1.5 is the conventional threshold separating "interesting" from "weak" rules in the literature; tightens the survivor set to actionable signals. |
| Itemset size | 1 → 2 | Pair rules dominate in retail because higher-order rules collapse rapidly in support. The mlxtend `apriori` call with `low_memory=True` automatically prunes higher-order itemsets that fail the support threshold. |

### 3.3 Customer segmentation (Notebook 03)

#### 3.3.1 Feature vector

For each user *u* I construct a 30-dimensional feature vector partitioned into three blocks:

- **Behavioral (5 dims):** total prior orders, average basket size, reorder rate (mean of the `reordered` flag), average days between orders, and weekend share (Sat + Sun fraction of orders).
- **Time-of-day mix (4 dims):** the user's share of orders in each of {late-night 0–5, morning 6–11, afternoon 12–17, evening 18–23}. These sum to 1 within a user, but I retain all four for KMeans (the constraint is implicit and not enforced post-scaling).
- **Department mix (21 dims):** for each of the 21 Instacart departments, the share of the user's items that came from that department. These also sum to 1 within a user.

Users with fewer than two prior orders are excluded so the cadence feature is well-defined; the surviving cohort is 206,209 users.

#### 3.3.2 Standardization

All 30 features are standardized to zero mean and unit variance via scikit-learn's `StandardScaler`. KMeans is sensitive to feature scale, and the unstandardized vector mixes counts (n_orders ∈ [2, 100]) with shares (∈ [0, 1]) — without scaling, the count features would dominate cluster assignment.

#### 3.3.3 Choosing *k*

I evaluate *k* ∈ {2, …, 8}, fitting KMeans with `n_init = 10`, and report:

- **Inertia (within-cluster sum of squared distances):**

$$\text{WCSS}(k) = \sum_{i=1}^{k} \sum_{x \in C_i} \|x - \mu_i\|^2$$

- **Silhouette coefficient (subsampled to 20,000 users for tractability):**

$$s(x_i) = \frac{b(x_i) - a(x_i)}{\max\{a(x_i), b(x_i)\}}$$

where *a*(·) is the mean intra-cluster distance and *b*(·) is the mean distance to the nearest other cluster. Silhouette ranges in [−1, 1]; higher is better.

The inertia curve elbows around *k* = 4–5 and silhouette plateaus from *k* = 5 onward. I select *k* = 5 because (a) it sits in the elbow, (b) it yields five interpretable personas (verified post-hoc), and (c) k = 4 collapses two distinct time-of-day-driven segments that the dataset clearly supports as separate.

#### 3.3.4 Final fit and profiling

The final model is fit with `n_init = 20` and `random_state = 42`. Cluster profiles are computed as the mean of each feature within cluster, and "over-indexing" is reported as the percentage by which a cluster's mean exceeds the unweighted average of the five cluster means for that feature. PCA is fit on the standardized features for visualization only — clusters are defined in the full 30-dim space.

### 3.4 Rule-to-segment mapping (Notebook 04)

For each rule *r* with antecedent department *d(r)*, I assign a target cluster:

$$\text{target}(r) = \arg\max_{c \in C} \frac{\bar{s}_{d(r), c} - \bar{s}_{d(r), \text{pop}}}{\bar{s}_{d(r), \text{pop}}}$$

where $\bar{s}_{d, c}$ is cluster *c*'s average share of items from department *d* and $\bar{s}_{d, \text{pop}}$ is the population (unweighted-cluster-mean) average share. In words: each rule is targeted at the segment that most over-indexes on the rule's antecedent department, on the assumption that the segment most likely to *already* buy the antecedent is the segment most likely to convert on a cross-sell prompt for the consequent.

---

## 4. Findings

### 4.1 Population-level patterns

The median user has 8 prior orders; the distribution is right-skewed with a long tail (4–100 range, hard maximum imposed by the dataset). Median basket size is approximately 8 items, similarly right-skewed. Order volume peaks Sunday and Monday late morning, with clear secondary peaks throughout the week between 14:00–16:00. Days-since-prior-order is bimodal, with clear modes at one week and at one month — consistent with two underlying behaviors (weekly fresh-grocery shoppers and monthly bulk-staples shoppers).

![Day-of-week × hour-of-day order volume](output/dow_hour_heatmap.png)

### 4.2 Department dynamics

Produce and dairy/eggs together account for over 40% of all line-items and have the highest per-item reorder rates (>0.65 within department). Snacks, beverages, and frozen complete the top-five-by-volume departments. The distribution of volume across departments is highly concentrated: the top five departments account for ~70% of all line-items.

![Department share and reorder rate](output/department_share_and_reorder.png)

### 4.3 Association rules

Apriori with the parameters in §3.2.3 yields **36 rules at lift ≥ 1.5**. The complete table is checked into the repository as `output/association_rules.csv`. The five strongest by lift:

| Antecedent | Consequent | Support | Confidence | Lift |
|---|---|---:|---:|---:|
| Organic Yellow Onion | Organic Garlic | 0.012 | 0.204 | **3.50** |
| Limes | Large Lemon | 0.015 | 0.202 | **2.59** |
| Organic Lemon | Organic Hass Avocado | 0.011 | 0.251 | **2.26** |
| Organic Strawberries | Organic Raspberries | 0.018 | 0.133 | **1.89** |
| Organic Strawberries | Organic Blueberries | 0.013 | 0.096 | **1.88** |

Two patterns dominate the rule set:

1. **Organic produce clustering.** Rules within the produce department — particularly among organic SKUs — exhibit the strongest lift. A customer who buys organic strawberries is roughly 1.9× more likely to buy organic raspberries than a random customer.
2. **Banana as a universal consequent.** Banana appears as a high-confidence consequent in many rules but with modest lift, because its marginal support is high (≈15% of all baskets). High confidence with moderate lift means banana is a frequent companion product but not a *distinguishing* one.

![Rules by support and confidence (sized and colored by lift)](output/rules_scatter.png)

The pairwise lift heatmap restricted to the top 25 most-purchased products (figure: `output/pairwise_lift_heatmap.png`) shows that high-lift cells cluster within rather than between aisles — that is, "fruit goes with fruit" and "vegetable goes with vegetable" more than "fruit goes with dairy".

### 4.4 Customer segments

The five-cluster solution is presented below in descending order of strategic value (item-share ÷ user-share, where 1.00× indicates a segment that pulls its weight in volume terms).

| # | Persona | Users (% of total) | Item share / user share | Avg orders | Avg basket | Reorder rate | Cadence (days) | Defining over-indexing |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **1** | Loyal weekly fresh shoppers | 49,491 (24.0%) | **2.41×** | 36.07 | 10.6 | **0.699** | 8.8 | produce +52%, bulk +39%, babies +37% |
| **0** | Afternoon pantry cooks | 65,207 (31.6%) | 0.60× | 8.52 | 11.0 | 0.422 | 17.5 | dry goods +64%, meat/seafood +60%, canned +60% (71% afternoon orders) |
| **3** | Evening pantry cooks | 61,115 (29.6%) | 0.55× | 8.30 | 10.4 | 0.416 | 17.3 | canned +40%, meat/seafood +39%, pasta +37% (30% evening orders) |
| **2** | Beverage / alcohol / snack convenience | 21,285 (10.3%) | 0.49× | 12.93 | 5.6 | 0.586 | 15.7 | alcohol +246%, beverages +130%, snacks +119% |
| **4** | Household & pet supplies | 9,111 (4.4%) | 0.42× | 10.08 | 6.3 | 0.435 | 17.9 | pets +321%, personal care +260%, household +251% |

Several non-obvious findings emerge from this profiling:

- **Cluster 1 dominates the platform.** Although only 24.0% of users by count, cluster 1 generates **57.9% of all line-items** (item-share × total ≈ 18.8M of 32.4M). Their per-user lifetime volume (379 items in the prior set) is roughly 4× the next-closest cluster.
- **Time of day separates clusters 0 and 3.** These two clusters have nearly identical department mixes (both heavy on pantry staples, meat, and canned goods) and similar cadence (~17 days), but split sharply on hour-of-day: cluster 0 places 71% of orders between 12:00 and 17:00 while cluster 3 places 30% of orders between 18:00 and 23:00 (the highest evening share among all clusters). Without including time-of-day in the feature vector, these two segments would collapse to one, hiding a real and operationally relevant distinction.
- **Cluster 2 is small-basket and beverage-skewed.** Average basket size is 5.6 items — roughly half of cluster 1's. The over-indexing on alcohol (+246%) and beverages (+130%) is the most extreme departmental signature in any cluster.
- **Cluster 4 is a niche segment with a distinct purchase mix.** Pets, personal care, and household products dominate. At 4.4% of users this is too small to be a primary strategic target but too distinctive to ignore — it is plausibly a segment using Instacart for non-grocery convenience replenishment rather than for grocery per se.

![Cluster signatures by department (Δ vs population mean)](output/cluster_department_heatmap.png)

![Hour-of-day shopping curves by cluster](output/cluster_hour_curves.png)

### 4.5 Cross-tabulating rules with segments

Applying the target() function from §3.4 to all 36 association rules yields a striking result: **all 36 rules target Cluster 1** (Loyal weekly fresh shoppers). This is a consequence of two facts established above:

1. The strongest rules are all within the produce department (§4.3).
2. Cluster 1 is the only cluster that over-indexes on produce (§4.4); every other cluster is at-or-below population in produce share.

The strategic upshot is that cross-sell prompts are *not* fragmented across segments. The single most receptive segment for the highest-lift rules is also the highest-value segment in volume terms. That alignment — most receptive segment = most valuable segment = most distinct preference set — is the single most actionable finding in the analysis.

---

## 5. Discussion

### 5.1 Why does Cluster 1 dominate?

The dominance of a single segment in volume terms has two plausible explanations: (a) it is a real behavioral type — a tightly coupled mode of using the platform — and (b) it is partly an artifact of the Instacart customer base, which skews toward fresh-grocery use cases (as opposed to, say, alcohol delivery, where DoorDash and Drizly are stronger competitors). Both are likely true, and both have the same operational consequence: the platform's revenue ceiling is a function of the size and retention of cluster 1.

### 5.2 The role of temporal features

The morning/afternoon/evening/late-night decomposition adds genuine separating power, as shown by the cluster 0 / cluster 3 distinction. A common analyst trap with KMeans is to over-rely on departmental features because they are the most interpretable and end up mirroring the analyst's prior intuitions. Including time-of-day as a first-class feature reveals that *the same product mix can correspond to different operational personas*, which has direct implications for notification timing (§6.3).

### 5.3 The cost of the sample-based market basket

Restricting Apriori to the top 150 products and a 500k-order sample is a deliberate trade-off. Stability: by sample size, support estimates for any rule above min_support 0.01 should be accurate to within a few tenths of a percentage point. Coverage: the top-150 products cover 32.5% of all line-items, so rules involving long-tail SKUs (e.g. a bottle of unusual hot sauce co-purchased with a particular cheese) will not surface here. For the commercial recommendations in §6, this trade-off is inert — every recommendation involves staple-category products that are deeply within the top-150 — but a marketing team interested in long-tail "discovery" recommendations would need to either run Apriori at lower support, switch to a more efficient algorithm such as FP-Growth, or use an embedding-based approach.

### 5.4 Volume concentration is real, not Pareto

It is tempting to label the 24% of users / 58% of items finding as a "Pareto distribution" in the headline of a slide. That would be a category error: the 24/58 split is a property of how users naturally cluster in the 30-dim feature space, not a mechanical 80/20 power-law. The strategic implication — that a relatively small cohort of customers drives outsized volume — survives the precise statistical claim, but the framing matters in conversations where strict statistical claims get audited.

---

## 6. Recommendations

Five plays, ranked by leverage (expected impact × ease of implementation).

### 6.1 Treat Cluster 1 retention as the platform's #1 commercial priority

Cluster 1 is 24.0% of users, 57.9% of items, and reorders 70% of products it buys. A 1-percentage-point reduction in Cluster 1 churn is worth approximately 3 percentage points across the rest of the user base in volume terms. Concrete actions: (a) a dedicated retention program with proactive customer service and SLA-backed delivery; (b) free-delivery thresholds tuned to their average basket value rather than the platform-wide average; (c) exclusive produce-bundle pricing on the segment's most-purchased SKUs (Banana, Bag of Organic Bananas, Organic Strawberries, Organic Baby Spinach, Organic Hass Avocado — see `output/cluster_profiles.csv` for the full top-10). KPI to track: 12-week rolling order count per active Cluster 1 user; alarm threshold at any month-over-month decline.

### 6.2 Pantry-staple auto-replenish for Clusters 0 and 3 (61.2% of users)

Both pantry-cook clusters share a 17-day cadence and a high concentration in canned goods, dry pasta, meat/seafood, and household basics — categories where reorder behavior is extremely predictable. A subscription / one-tap auto-cart for a curated set of staples (rice, dry pasta, canned tomato, common cuts of meat, cooking oil) should convert easily because the marginal cognitive cost is essentially zero relative to manually re-adding each item every two-and-a-half weeks. Expected impact: lift order frequency from ~8 to ~12 orders per user per analyzed window — a ~50% increase in transaction count in the largest combined segment. KPI to track: subscription-driven order count and the gross merchandise value attributable to subscription orders.

### 6.3 Persona-aligned push notification scheduling

Each cluster has a distinct daily order curve (figure 4 above). A platform-wide 9:00 AM push notification leaves 30–40% of each cluster's natural shopping window unused.

| Cluster | Recommended primary push window |
|---|---|
| 0 — Afternoon pantry cooks | 12:00 – 16:00 |
| 1 — Loyal weekly fresh | 09:30 – 11:30, weekly cadence aligned to the user's modal day |
| 2 — Beverage / alcohol / snack | 13:00 – 16:00, mid-week |
| 3 — Evening pantry cooks | 17:00 – 19:00 |
| 4 — Household & pet supplies | 13:00 – 17:00 |

Implementation requires a per-user timezone-aware scheduler keyed to the user's cluster ID, which is now available in `output/user_clusters.csv` for all 206,209 users. KPI to track: notification CTR by cluster pre/post launch.

### 6.4 Frequently-bought-together upsells for Cluster 2

Cluster 2 has the smallest baskets on the platform (5.6 items) but the highest concentration in alcohol, beverages, and snacks — categories with strong association rules in the rule set. Surface 1- or 2-item add-on prompts at checkout, seeded by association rules with antecedent in cluster 2's preferred departments. The mechanism here is different from §6.1 / 6.2: the goal is incremental basket size on small orders, not retention. Expected impact: +0.5 to +1.0 items per checkout, directly attributable to the prompt. KPI to track: average basket size for Cluster 2 pre/post launch and the take-rate on the recommended add-on.

### 6.5 Cluster 1 cart-completion prompts using produce association rules

The strongest rules in §4.3 (Organic Yellow Onion ↔ Organic Garlic, lift 3.50; Limes ↔ Large Lemon, lift 2.59; Organic Lemon ↔ Organic Hass Avocado, lift 2.26; and the broader organic-berry cluster) all sit inside Cluster 1's preferred department mix. These rules are pre-computed and ranked in `output/rules_with_target_persona.csv`. A cart-completion prompt at checkout — "customers who bought X also bought Y, want to add it?" — implemented for Cluster 1 against the lift-ranked rule set will hit the segment that already has the highest add-rate behavior on the platform. This is the single highest expected-yield recommendation per unit of engineering cost. KPI to track: prompt take-rate and incremental items per Cluster 1 cart pre/post launch.

---

## 7. Limitations and Further Work

- **No price or margin data.** All prioritization in §6 is volume-based. If margin data were available, Cluster 4 (household & pet) might rise in priority because pet food and personal care typically carry higher per-unit margins than fresh produce. Cluster 2's prioritization could similarly shift if alcohol carries above-average margin in the merchant's contract.
- **Snapshot rather than panel.** The dataset is a single 4-week window per user. Real deployment of any of these recommendations needs ongoing model refresh; personas drift, popular SKUs churn, and the rule set will change as Instacart's assortment evolves.
- **Top-150 product restriction in Apriori.** Long-tail co-purchase patterns are out of scope. An interesting follow-up is FP-Growth on the full catalog, or graph-based approaches (e.g. product-product co-occurrence graphs with community detection) to surface niche "discovery" recommendations.
- **KMeans assumes spherical, equal-variance clusters.** Cluster 4 (household & pet) is small and unusually concentrated, which could plausibly fit a Gaussian Mixture Model better than KMeans. A robustness check using GMM or hierarchical clustering would strengthen the segmentation.
- **No geographic, demographic, or device features.** Many real personalization systems benefit substantially from these signals; their absence here is a property of the public dataset, not a methodological choice.
- **The held-out `train` orders are not used.** A natural extension is to evaluate the predictive utility of the persona labels by asking: given a user's persona, can we predict the contents of their next basket? Doing so would also validate the rule-to-segment mapping function in §3.4.

---

## 8. Conclusion

Returning to the four research questions of §1.2:

1. **Co-purchase structure.** 36 association rules surface at lift ≥ 1.5 from the Apriori run on the top-150 products. The strongest rules are concentrated in the organic produce category, with Organic Yellow Onion ↔ Organic Garlic (lift 3.50) leading the table.
2. **Customer segmentation.** Five behaviorally distinct personas emerge from a 30-dim feature space and KMeans (*k* = 5 selected by elbow plus silhouette). The personas are interpretable, distinct, and have clear differential implications for marketing strategy.
3. **Temporal behavior.** Each persona has a distinct hour-of-day curve, and time-of-day is doing real separating work in the segmentation — without it, the two pantry-cook personas (clusters 0 and 3) would collapse into a single segment.
4. **Commercial action.** Five prioritized plays are derived in §6, ranging from segment-aligned retention investment to checkout-time cross-sell prompts. The single most actionable finding is that all 36 rules target the same most-valuable segment, which means cross-sell strategy is unified rather than fragmented across personas.

The data quality is high, the methods are standard, and the personas are interpretable enough to put on a slide. The biggest remaining unknown — and the most valuable extension of this work — is the introduction of price and margin data, which would let the volume-based rankings in §6 be re-cast in dollar terms.

---

## Appendix A — Reproducibility

```bash
git clone https://github.com/fadibatshon01/instacart-analysis.git
cd instacart-analysis
python3 -m venv venv && source venv/bin/activate
pip install pandas numpy matplotlib seaborn jupyter mlxtend scikit-learn

# Place the six Kaggle CSVs (aisles, departments, products, orders,
# order_products__prior, order_products__train) in data/, then:
jupyter nbconvert --to notebook --execute notebooks/*.ipynb --inplace
```

All deliverables — four CSVs and fifteen figures — are checked into `output/`. Notebooks are committed with executed outputs so they render on GitHub without re-running.

## Appendix B — Hyperparameters and seeds

| Component | Parameter | Value | Rationale (see §3) |
|---|---|---|---|
| Apriori | `min_support` | 0.01 | Smallest support that still corresponds to a commercially meaningful basket count |
| Apriori | `min_lift` (rule filter) | 1.5 | Conventional threshold for "interesting" association |
| Apriori | top-N products | 150 | Covers ~33% of line-items; trade-off between memory and tail coverage |
| Apriori | order sample size | 500,000 | Balances memory and support-estimate stability |
| KMeans | feature dimension | 30 | 5 behavioral + 4 time-of-day + 21 department |
| KMeans | scaler | StandardScaler (zero mean, unit variance) | KMeans is scale-sensitive |
| KMeans | k search range | 2–8 | Standard practical range for behavioral segmentation |
| KMeans | k chosen | 5 | Elbow + silhouette plateau, post-hoc interpretability |
| KMeans | `n_init` | 20 (final), 10 (search) | Reduce sensitivity to initialization |
| KMeans | `random_state` | 42 | Reproducibility |
| Silhouette | subsample | 20,000 users | Computational tractability on 200k+ users |
| Random sampling | `np.random.default_rng(seed)` | seed = 42 | Reproducibility |

## Appendix C — Output deliverables

| File | Description |
|---|---|
| `output/association_rules.csv` | 36 rules with support, confidence, lift, and several auxiliary metrics |
| `output/rules_with_target_persona.csv` | Same rules, augmented with the target cluster from the §3.4 mapping |
| `output/cluster_profiles.csv` | 5-row × 30-column table of per-cluster feature means |
| `output/user_clusters.csv` | 206,209-row mapping of `user_id` to `cluster` |
| `output/dashboard.png` | Single-image executive view (figure 1 above) |
| `output/cluster_department_heatmap.png` | Per-cluster departmental over-indexing |
| `output/cluster_hour_curves.png` | Hour-of-day order shares by cluster |
| `output/cluster_pca_scatter.png` | 2D PCA projection colored by cluster (visualization only) |
| `output/cluster_elbow.png` | Elbow + silhouette diagnostic over k = 2…8 |
| `output/cluster_behavioral_bars.png` | Behavioral-feature signatures per cluster |
| `output/dow_hour_heatmap.png` | Population-level day × hour order volume |
| `output/orders_per_user.png` | Distribution of orders per user |
| `output/basket_size.png` | Distribution of basket size (clipped at 60) |
| `output/reorder_cadence.png` | Distribution of days since prior order |
| `output/top_products.png` | Top-20 products by total purchases |
| `output/department_share_and_reorder.png` | Department volume share and reorder rate |
| `output/rules_scatter.png` | Rules in support × confidence space, sized/colored by lift |
| `output/top_rules_lift.png` | Top-20 rules ranked by lift |
| `output/pairwise_lift_heatmap.png` | Pairwise lift matrix for the top 25 products |
