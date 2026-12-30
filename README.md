# Titanic Disaster Survival Classification

A supervised machine learning project comparing four classification models on the Titanic passenger dataset using Scikit-Learn preprocessing pipelines and confusion matrix diagnostics.

## Pipeline & Preprocessing

To prevent data leakage, all imputation, encoding, and scaling transformers are fit exclusively on the training split (`80%`) and applied to the unseen test split (`20%`, 179 passengers).

* **Dropped Features:** `PassengerId`, `Name`, `Ticket`, `Fare`, and `Cabin` (high cardinality or high missingness—687 missing values in `Cabin`).
* **Numerical Pipeline (`Age`, `SibSp`, `Parch`):** Median imputation (`SimpleImputer`) followed by `StandardScaler`.
* **Categorical Pipeline (`Embarked`, `Sex`):** Most-frequent imputation followed by `OneHotEncoder`.
* **Passthrough Feature:** `Pclass` is retained directly via `ColumnTransformer(remainder="passthrough")`.

## Model Comparison (Test Set — 179 Samples)

| Model | Accuracy | Survived (1) Precision | Survived (1) Recall | Survived (1) F1 | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Standard Logistic Regression** | **0.80** | 0.75 | 0.66 | **0.70** | **0.80** |
| **Decision Tree (`max_depth=5`)** | **0.80** | **0.82** | 0.56 | 0.67 | 0.79 |
| **Logistic Regression CV (`cv=5`)** | 0.79 | 0.72 | **0.67** | 0.69 | 0.79 |
| **Bernoulli Naive Bayes** | 0.78 | 0.71 | 0.62 | 0.67 | 0.77 |

### Key Takeaways
* **Standard Logistic Regression vs. Decision Tree:** Both tied at **80% accuracy**, but Logistic Regression achieved a more balanced recall on survivors (`0.66` vs. `0.56`), giving it the highest overall F1-score (`0.70` for Survived, `0.80` weighted). The Decision Tree favored predicting `Died (0)` (`0.93` recall) at the expense of missing more survivors.
* **Standard Logistic Regression vs. `LogisticRegressionCV`:** On a small test split (179 rows), a 1% accuracy difference represents just ~2 passengers. While standard Logistic Regression edged out `LogisticRegressionCV` on this specific split (`0.80` vs. `0.79`), `LogisticRegressionCV` achieved slightly higher survivor recall (`0.67`).

## Setup & Usage

1. Clone the repository and install dependencies:
   ```bash
   pip install -r requirements.txt
