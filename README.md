# Titanic Disaster Survival Classification

A supervised machine learning project comparing four classification models on the Titanic passenger dataset using Scikit-Learn preprocessing pipelines and confusion matrix diagnostics.

## Pipeline & Preprocessing

To prevent data leakage and preserve class balance, the dataset is split using stratified sampling (`80%` train / `20%` test, `random_state=42`), and all imputation, encoding, and scaling transformers are fit exclusively on the training set before transforming the 179-sample test set (`110` Died, `69` Survived).

* **Dropped Features:** `PassengerId`, `Name`, `Ticket`, `Fare`, and `Cabin` (high cardinality or high missingness—687 missing values in `Cabin`).
* **Numerical Pipeline (`Age`, `SibSp`, `Parch`):** Median imputation (`SimpleImputer`) followed by `StandardScaler`.
* **Categorical Pipeline (`Embarked`, `Sex`):** Most-frequent imputation followed by `OneHotEncoder`.
* **Passthrough Feature:** `Pclass` is retained directly via `ColumnTransformer(remainder="passthrough")`.

## Model Comparison (Stratified Test Set — 179 Samples)

| Model | Accuracy | Survived (1) Precision | Survived (1) Recall | Survived (1) F1 | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Standard Logistic Regression** | **0.81** | 0.80 | **0.68** | **0.73** | **0.81** |
| **Logistic Regression CV (`cv=5`)** | 0.79 | 0.79 | 0.64 | 0.70 | 0.79 |
| **Decision Tree (`max_depth=5`)** | 0.79 | **0.83** | 0.58 | 0.68 | 0.78 |
| **Bernoulli Naive Bayes** | 0.78 | 0.74 | 0.65 | 0.69 | 0.77 |

### Key Takeaways
* **Best Overall Performer:** Standard Logistic Regression led across accuracy (**81%**), survivor recall (`0.68`), survivor F1 (`0.73`), and weighted F1 (`0.81`), reinforcing how well a linear boundary generalizes on small, additive tabular datasets.
* **Standard vs. Cross-Validated Logistic Regression:** Standard Logistic Regression slightly outperformed `LogisticRegressionCV` on this held-out split (`0.81` vs. `0.79`), a normal variance effect on a 179-row test set where a 2% swing reflects only 3–4 passengers.
* **Decision Tree Trade-off:** The pruned Decision Tree (`max_depth=5`) achieved the highest precision for survivors (`0.83`) and strongest recall for non-survivors (`0.93`), but was conservative on predicting survival (`0.58` recall), lowering its overall F1-score.
* **Bernoulli Naive Bayes:** Provided a fast baseline at **78% accuracy** and surprisingly edged out both `LogisticRegressionCV` and the Decision Tree on survivor recall (`0.65`), though lower precision (`0.74`) kept it fourth overall.
```[cite: 5]
