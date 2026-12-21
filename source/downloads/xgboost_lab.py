import numpy as np
import xgboost as xgb
from sklearn.datasets import make_classification
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

# 实验一：复现手算的第一棵树
X = np.arange(1, 5, dtype=float).reshape(-1, 1)
y = np.array([1., 2., 6., 7.])
tree = xgb.XGBRegressor(
    objective="reg:squarederror", base_score=4.0, n_estimators=1,
    max_depth=1, reg_lambda=1, reg_alpha=0, gamma=0,
    learning_rate=0.3, tree_method="exact", n_jobs=1
)
tree.fit(X, y)
print(tree.get_booster().get_dump(with_stats=True)[0])
print(tree.predict(X))
np.testing.assert_allclose(tree.predict(X), [3.5, 3.5, 4.5, 4.5])

# 实验二：二分类，60% 训练、20% 验证、20% 测试
X, y = make_classification(n_samples=5000, n_features=20,
                           n_informative=8, weights=[0.8, 0.2],
                           random_state=42)
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
X_tr, X_val, y_tr, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=42)

model = xgb.XGBClassifier(
    objective="binary:logistic", eval_metric="logloss",
    tree_method="hist", n_estimators=1500, learning_rate=0.05,
    max_depth=4, min_child_weight=3, reg_lambda=2,
    subsample=0.8, colsample_bytree=0.8,
    early_stopping_rounds=50, random_state=42, n_jobs=2
)
model.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_val, y_val)],
          verbose=False)
curves = model.evals_result()
k = model.best_iteration
print("best rounds", k + 1)
for name in ("validation_0", "validation_1"):
    print(name, round(curves[name]["logloss"][k], 5))
p = model.predict_proba(X_test)[:, 1]
print("test logloss", round(log_loss(y_test, p), 5))
print("test AUC", round(roc_auc_score(y_test, p), 5))
