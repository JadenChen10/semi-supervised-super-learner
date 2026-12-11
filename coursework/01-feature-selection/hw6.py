from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.feature_selection import VarianceThreshold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score, StratifiedKFold
import numpy as np
import pandas as pd

org_df = pd.read_csv("world_ds.csv")

label_df = org_df.loc[:, org_df.columns == "development_status"].astype(int).values.ravel()

feat_df = org_df.drop(columns=["Country", "development_status"])

selector = VarianceThreshold()
feat_df = pd.DataFrame(
    selector.fit_transform(feat_df),
    columns=feat_df.columns[selector.get_support(indices=True)]
)

scaler = StandardScaler()
norm_feat = scaler.fit_transform(feat_df)
norm_feat_df = pd.DataFrame(norm_feat, columns=feat_df.columns)

def forward_select(X_df, y, k=3, cv_splits=5, random_state=0):
    remaining = list(X_df.columns)
    chosen = []
    clf = KNeighborsClassifier(n_neighbors=9)
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    while len(chosen) < k and remaining:
        best_feat, best_score = None, -np.inf
        for feat in remaining:
            cols = chosen + [feat]
            scores = cross_val_score(clf, X_df[cols].values, y, cv=cv, scoring="accuracy")
            score = scores.mean()
            if score > best_score:
                best_score = score
                best_feat = feat
        chosen.append(best_feat)
        remaining.remove(best_feat)
    return chosen

selected_cols = forward_select(norm_feat_df, label_df, k=3, cv_splits=5, random_state=0)
forward_feat = norm_feat_df.loc[:, selected_cols].values

pca = PCA(n_components=3, random_state=0)
pca_feats = pca.fit_transform(norm_feat_df.values)

pc_df = pd.DataFrame(pca_feats, columns=[f"PC{i+1}" for i in range(3)])
corr_matrix = pd.DataFrame(
    np.corrcoef(norm_feat_df.values.T, pc_df.values.T)[:norm_feat_df.shape[1], norm_feat_df.shape[1]:],
    index=norm_feat_df.columns,
    columns=pc_df.columns
)

lda = LDA(n_components=2)
lda_feats = lda.fit_transform(norm_feat_df.values, label_df)

def knn_resub_acc(X, y):
    model = KNeighborsClassifier(n_neighbors=9)
    model.fit(X, y)
    y_pred = model.predict(X)
    return accuracy_score(y, y_pred)

acc_forward = knn_resub_acc(forward_feat, label_df)
acc_pca = knn_resub_acc(pca_feats, label_df)
acc_lda = knn_resub_acc(lda_feats, label_df)

print("Selected features by forward wrapper (3):", list(selected_cols))
print("Accuracy by Forward Wrapper:", acc_forward)
print("Accuracy by PCA:", acc_pca)
print("Accuracy by LDA:", acc_lda)

pd.DataFrame({"method":["forward","pca","lda"],
              "accuracy":[acc_forward, acc_pca, acc_lda]}).to_csv("accuracy_summary.csv", index=False)
corr_matrix.to_csv("pca_feature_correlations.csv", index=False)
