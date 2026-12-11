import pandas as pd
from sklearn.model_selection import train_test_split, KFold, cross_val_score
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.tree import export_graphviz

org_df = pd.read_csv("non_linear.csv")

label_df =  org_df.loc[:,org_df.columns == 'label']
feat_df =  org_df.loc[:,org_df.columns != 'label']

train_x,test_x,train_y,test_y = train_test_split(feat_df,label_df,test_size=0.25,random_state=42,stratify=label_df)

from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

svm_linear = Pipeline([
    ("scaler", StandardScaler()),
    ("svc", SVC(kernel="linear", random_state=42))
])

svm_rbf = Pipeline([
    ("scaler", StandardScaler()),
    ("svc", SVC(kernel="rbf", gamma="scale", random_state=42))
])

svm_linear.fit(train_x, train_y.values.ravel())
svm_rbf.fit(train_x, train_y.values.ravel())

pred_linear = svm_linear.predict(test_x)
pred_rbf = svm_rbf.predict(test_x)

acc_linear = accuracy_score(test_y, pred_linear)
acc_rbf = accuracy_score(test_y, pred_rbf)

print("Linear SVM accuracy:", f"{acc_linear:.4f}")
print("RBF    SVM accuracy:", f"{acc_rbf:.4f}")

best_model = "linear" if acc_linear >= acc_rbf else "rbf"
best_acc = max(acc_linear, acc_rbf)
print(f"Best model: {best_model} (accuracy={best_acc:.4f})")
