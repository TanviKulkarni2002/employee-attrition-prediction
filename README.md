# Employee Attrition Prediction

Predicting whether an employee will leave the company, built for the Kaggle [Playground Series S6E12](https://www.kaggle.com/competitions/playground-series-s6e12/overview) competition.

**Public leaderboard score: 0.83596 (ROC-AUC)**

## Data

- `train.csv`: 699,689 rows, 29 columns (including `id` and the `attrition` target)
- `test.csv`: 299,867 rows, 28 columns
- No missing values in either set
- About 17.8% of employees in the training data have `attrition = Yes`, so the classes are imbalanced

Features cover pay and career history (income, job level, years at company, promotions), workload (overtime, commute, travel), survey scores (burnout, engagement, manager support, work-life balance), AI-related fields (`uses_ai_tools_at_work`, `perceived_ai_job_risk`) and demographics.

## Approach

1. **EDA**: count plots for the categorical columns and a correlation heatmap.
2. **Encoding**: categorical columns are label-encoded with fixed mappings. The `job_role` mapping is built on the training set and reused on the test set so both use the same codes.
3. **Feature selection**: `id`, `gender` and `marital_status` are dropped.
4. **Validation**: 80/20 train/validation split, stratified on `attrition` to keep the 17.8% ratio.
5. **Models**: XGBoost and LightGBM, 200 estimators each, with class imbalance handled through `scale_pos_weight` (XGBoost) and `class_weight='balanced'` (LightGBM). Random Forest was also tried but performed worse.
6. **Ensemble**: weighted average of predicted probabilities, 0.4 XGBoost + 0.6 LightGBM.

## Results

| Model | Validation ROC-AUC |
|---|---|
| XGBoost | 0.8351 |
| LightGBM | 0.8352 |
| Ensemble (0.4 / 0.6) | 0.8355 |
| **Kaggle public leaderboard** | **0.83596** |

## How to run

Install the dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm
```

Download the competition data and place it in a `Dataset/` folder next to the notebook:

```
Dataset/
├── train.csv
└── test.csv
```

Then run `employee-attrition-prediction.ipynb` from top to bottom. It writes `submission.csv` with `id` and the predicted probability of attrition for each test row.

## Author

Tanvi Kulkarni