# Water Potability Predictor

Predicts whether a water sample is safe to drink (potable) from nine water-quality measurements, using a scikit-learn Random Forest pipeline deployed as a Gradio app.

**Live demo:** https://huggingface.co/spaces/ratul-nahid-eee/Final_Exam_ML

![The Gradio app on Hugging Face Spaces](images/app_screenshot.png)

## Dataset

[Water Potability (Kaggle)](https://www.kaggle.com/datasets/adityakadiwal/water-potability): 3,276 samples, 9 features and a binary target (`Potability`: 1 = potable, 0 = not potable; 1,998 vs 1,278 samples).

Features: pH, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic carbon, Trihalomethanes, Turbidity.

Missing values: Sulfate 781, pH 491, Trihalomethanes 162.

## Approach

All preprocessing lives inside one scikit-learn `Pipeline`, so the same steps run in training, cross-validation and the app.

- **pH** converted to a category: acidic (< 6.5), neutral (6.5–8.5), alkaline (> 8.5); most-frequent imputation, one-hot encoding
- **Other features:** median imputation, IQR outlier capping, standard scaling
- **Split:** 75 / 25 stratified train/test split (`random_state=42`)
- **Model selection:** Logistic Regression, Random Forest, XGBoost, a soft-voting ensemble and a stacking ensemble, compared on the test split and with 5-fold stratified cross-validation (ROC-AUC)
- **Tuning:** Random Forest tuned with `GridSearchCV` (54 combinations × 5 folds = 270 fits)

## Results

Model comparison (before tuning):

| Model | Test accuracy | Test ROC-AUC | 5-fold CV ROC-AUC |
|---|---|---|---|
| Random Forest | 0.654 | 0.637 | 0.660 ± 0.025 |
| Stacking ensemble | 0.646 | 0.635 | 0.659 ± 0.025 |
| Voting ensemble | 0.637 | 0.630 | 0.649 ± 0.025 |
| XGBoost | 0.629 | 0.611 | 0.633 ± 0.031 |
| Logistic Regression | 0.509 | 0.549 | 0.504 ± 0.002 |

Final model: Random Forest (`n_estimators=200`, `max_depth=20`, `min_samples_split=5`, `min_samples_leaf=2`, `class_weight="balanced"`), best CV ROC-AUC 0.664.

Performance on the 819 held-out test samples:

| Accuracy | Precision (potable) | Recall (potable) | F1 (potable) | ROC-AUC |
|---|---|---|---|---|
| 0.664 | 0.626 | 0.350 | 0.449 | 0.654 |

The model leans cautious: it correctly flags 87% of non-potable samples (432 of 499) but labels about two thirds of potable samples as not potable.

### Follow-up experiment: can it be beaten?

I tried keeping pH numeric and compared Extra Trees, gradient boosting, XGBoost and an RBF SVM, choosing the best (SVM, `C=8`, `gamma=0.1`) by cross-validation on the training set only. Cross-validation ROC-AUC rose from 0.664 to 0.706, but on the held-out test set the SVM scored 0.663 accuracy and 0.642 ROC-AUC, no better than the original. The original Random Forest is kept.

![Cross-validation vs held-out test ROC-AUC](experiments/linkedin_results.png)

To reproduce: `python experiments/linkedin_results_experiment.py`

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

## Files

| File | What it is |
|---|---|
| `Final_Exam_ML.ipynb` | Full training notebook: preprocessing, model comparison, cross-validation, tuning, evaluation |
| `app.py` | Gradio app that loads the saved model |
| `final_random_forest_model.pkl` | Trained pipeline (preprocessing + Random Forest) |
| `water_potability.csv` | Dataset |
| `experiments/` | Follow-up experiment script and its results chart |

## Limitations

This is a learning project, not a substitute for laboratory water testing. When the model predicts "potable" it is right about 63% of the time on the test set.
