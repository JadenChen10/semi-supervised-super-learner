import pandas as pd
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import make_scorer, accuracy_score
import numpy as np

org_df = pd.read_csv("weather.csv")

label_df = org_df.loc[:, org_df.columns == 'RainTomorrow']
feat_df  = org_df.loc[:, org_df.columns != 'RainTomorrow']

feat_df = (feat_df - feat_df.mean()) / feat_df.std()

X = feat_df.values
y = label_df.values.ravel()

kf = KFold(n_splits=5, shuffle=True, random_state=42)
scorer = make_scorer(accuracy_score)

models = {
    "RF (3 estimators)": RandomForestClassifier(n_estimators=3, random_state=42),
    "RF (50 estimators)": RandomForestClassifier(n_estimators=50, random_state=42),
    "AdaBoost (3 estimators)": AdaBoostClassifier(n_estimators=3, random_state=42),
    "AdaBoost (50 estimators)": AdaBoostClassifier(n_estimators=50, random_state=42),
}

scores_dict = {}

for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=kf, scoring=scorer)
    scores_dict[name] = scores
    print(f"{name}: {list(np.round(scores, 4))}  mean={scores.mean():.4f}")

mean_rf_3  = scores_dict["RF (3 estimators)"].mean()
mean_ada_3 = scores_dict["AdaBoost (3 estimators)"].mean()
mean_rf_50  = scores_dict["RF (50 estimators)"].mean()
mean_ada_50 = scores_dict["AdaBoost (50 estimators)"].mean()

print("\n=== Comparison of Means ===")
print(f"RF (3) mean={mean_rf_3:.4f}  vs  AdaBoost (3) mean={mean_ada_3:.4f}")
print("Winner (3 estimators):", "RF" if mean_rf_3 > mean_ada_3 else ("AdaBoost" if mean_ada_3 > mean_rf_3 else "Tie"))

print(f"RF (50) mean={mean_rf_50:.4f}  vs  AdaBoost (50) mean={mean_ada_50:.4f}")
print("Winner (50 estimators):", "RF" if mean_rf_50 > mean_ada_50 else ("AdaBoost" if mean_ada_50 > mean_rf_50 else "Tie"))
