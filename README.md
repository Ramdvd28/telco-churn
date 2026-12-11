# Telco Customer Churn Prediction

Predict which telecom customers will churn (leave the company) using classical ML in Python.

## Data
- 7,043 customers, 21 columns (Telco Customer Churn dataset, Kaggle)
- Churn rate: about 27%

## Cleaning and preparation
- `TotalCharges` was stored as text and had 11 blank values. Converted it to numbers and dropped those 11 rows (about 0.16% of the data).
- Dropped `customerID` (unique per row, no predictive value).
- Merged "No internet service" / "No phone service" into "No".
- Encoding: Yes/No columns and `gender` to 0/1, `Contract` to 0/1/2 (ordered), `InternetService` and `PaymentMethod` one-hot encoded.
- Stratified 80/20 train/test split so both sets keep the same churn ratio.
- Scaled features with `StandardScaler` (fit on train only) for Logistic Regression.

## Baseline
Always predicting "stayed" gives **73.4%** accuracy, so any model has to beat this to be useful.

## Results
| Model | Test accuracy | Recall (churners) | Precision (churners) |
|---|---|---|---|
| Logistic Regression | 80.4% | 57% | about 65% |
| Logistic Regression (balanced) | 72.6% | 80% | 49% |
| Decision Tree (max_depth=5) | 78.7% | not measured | not measured |
| Random Forest (default) | 78.4% | not measured | not measured |
| Decision Tree (no depth limit) | 72.3% | not measured | not measured |

## Key takeaways
1. **Accuracy alone was misleading.** The Logistic model scored 80% accuracy but caught only 57% of customers who actually churned.
2. **Deeper trees overfit.** An unlimited Decision Tree reached 99.9% train accuracy but only 72.3% on test, below the baseline. Limiting depth to 5 raised test accuracy to 78.7% and shrank the train/test gap from about 28 points to about 1.
3. **Balancing classes trades precision for recall.** `class_weight="balanced"` raised recall from 57% to 80% but dropped precision from about 65% to 49%. Whether that is worth it depends on how much a lost customer costs compared with an unneeded discount offer.
4. **Scaling fixed the convergence warning** in Logistic Regression but barely changed accuracy.

## Limitations
- `max_depth=5` was chosen by looking at test scores, so 78.7% is slightly optimistic. Cross-validation would be the proper way to tune it.
- Recall and precision were not measured for every model.

## Tech
Python, pandas, scikit-learn, matplotlib, Jupyter Notebook.
