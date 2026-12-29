import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble._forest import _generate_unsampled_indices
from sklearn.metrics import confusion_matrix

# =====================================================================
# 1. Load and Reformat the Data
# =====================================================================
url = "http://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

colnames = [
    "age",
    "sex",       # 0 = female, 1 = male
    "cp",        # chest pain (1 = typical, 2 = atypical, 3 = non-anginal, 4 = asymptomatic)
    "trestbps",  # resting blood pressure (in mm Hg)
    "chol",      # serum cholesterol in mg/dl
    "fbs",       # fasting blood sugar < 120 mg/dl (1 = TRUE, 0 = FALSE)
    "restecg",   # resting electrocardiographic results (0, 1, 2)
    "thalach",   # maximum heart rate achieved
    "exang",     # exercise induced angina (1 = yes, 0 = no)
    "oldpeak",   # ST depression induced by exercise relative to rest
    "slope",     # slope of peak exercise ST segment (1 = upsloping, 2 = flat, 3 = downsloping)
    "ca",        # number of major vessels (0-3) colored by fluoroscopy
    "thal",      # thallium heart scan (3 = normal, 6 = fixed defect, 7 = reversible defect)
    "hd"         # diagnosis of heart disease (0 = Healthy, 1-4 = Unhealthy)
]

# Read CSV and automatically convert "?" to NaN
data = pd.read_csv(url, header=None, names=colnames, na_values="?")

# Replace 0 with "Healthy" and 1-4 with "Unhealthy"
data["hd"] = np.where(data["hd"] == 0, "Healthy", "Unhealthy")

# Define categorical vs continuous columns (matching R's factor conversions)
categorical_cols = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
continuous_cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]

print(data.head())
print(data.info())


# =====================================================================
# 2. Helper Functions to Replicate R's randomForest Features
# =====================================================================
def compute_proximity_matrix(rf_model, X):
    """
    Computes the N x N Random Forest proximity matrix.
    Entry (i, j) is the fraction of trees in which sample i and sample j
    land in the exact same terminal leaf node.
    """
    leaf_ids = rf_model.apply(X)  # shape: (n_samples, n_trees)
    # Compare leaf IDs across all pairs of samples
    proximity = (leaf_ids[:, None, :] == leaf_ids[None, :, :]).mean(axis=2)
    return proximity


def rf_impute(df, target_col, cat_cols, cont_cols, n_iter=6, n_estimators=300, random_state=42):
    """
    Python equivalent of R's rfImpute(hd ~ ., data = data, iter = 6).
    1. Initializes missing values with median (continuous) or mode (categorical).
    2. Iteratively fits a Random Forest, computes the proximity matrix, and updates
       missing values using proximity-weighted averages/votes.
    """
    df_imp = df.copy()
    X = df_imp.drop(columns=[target_col]).copy()
    y = df_imp[target_col].copy()

    # Record where missing values originally were
    missing_mask = X.isna()

    # Initial rough imputation: mode for categorical, median for continuous
    for col in cat_cols:
        X[col] = X[col].fillna(X[col].mode()[0])
    for col in cont_cols:
        X[col] = X[col].fillna(X[col].median())

    # Iterative proximity-based refinement
    for _ in range(n_iter):
        rf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_features="sqrt",
            random_state=random_state,
            n_jobs=-1
        )
        rf.fit(X, y)
        prox = compute_proximity_matrix(rf, X)
        np.fill_diagonal(prox, 0)  # Exclude self-proximity when imputing

        for col in X.columns:
            missing_idx = np.where(missing_mask[col])[0]
            if len(missing_idx) == 0:
                continue

            observed_idx = np.where(~missing_mask[col])[0]

            for i in missing_idx:
                weights = prox[i, observed_idx]
                if weights.sum() == 0:
                    continue

                if col in cont_cols:
                    # Proximity-weighted average for continuous feature  s
                    X.loc[X.index[i], col] = np.average(X.iloc[observed_idx][col], weights=weights)
                else:
                    # Category with highest sum of proximities for categorical features
                    obs_vals = X.iloc[observed_idx][col]
                    best_cat = pd.Series(weights, index=obs_vals).groupby(level=0).sum().idxmax()
                    X.loc[X.index[i], col] = best_cat

    for col in cat_cols:
        X[col] = X[col].astype(int)

    df_imp[X.columns] = X
    return df_imp


def get_oob_error_rates(rf_model, X, y):
    """
    Replicates R's model$err.rate matrix: calculates cumulative OOB error
    (Overall OOB, Healthy, and Unhealthy) from 1 to n_estimators trees.
    """
    X_arr = X.to_numpy()
    classes = list(rf_model.classes_)  # ['Healthy', 'Unhealthy']
    y_idx = np.array([classes.index(val) for val in y])

    n_samples = len(y)
    n_trees = len(rf_model.estimators_)
    n_classes = len(classes)

    # Accumulate OOB vote counts across trees
    oob_votes = np.zeros((n_samples, n_classes), dtype=float)
    records = []

    for t, tree in enumerate(rf_model.estimators_):
        unsampled_idx = _generate_unsampled_indices(tree.random_state, n_samples, n_samples)
        # In R, each tree casts a hard class vote for OOB samples
        tree_preds = np.argmax(tree.predict_proba(X_arr[unsampled_idx]), axis=1)
        oob_votes[unsampled_idx, tree_preds] += 1

        # Evaluate samples that have been OOB at least once up to tree t+1
        valid = oob_votes.sum(axis=1) > 0
        y_pred = np.argmax(oob_votes[valid], axis=1)
        y_true = y_idx[valid]

        oob_err = np.mean(y_pred != y_true)
        healthy_mask = (y_true == classes.index("Healthy"))
        unhealthy_mask = (y_true == classes.index("Unhealthy"))

        healthy_err = np.mean(y_pred[healthy_mask] != y_true[healthy_mask])
        unhealthy_err = np.mean(y_pred[unhealthy_mask] != y_true[unhealthy_mask])

        records.append({
            "Trees": t + 1,
            "OOB": oob_err,
            "Healthy": healthy_err,
            "Unhealthy": unhealthy_err
        })

    df_err = pd.DataFrame(records)
    return df_err.melt(id_vars="Trees", var_name="Type", value_name="Error")


def cmdscale(distance_matrix):
    """
    Exact Python equivalent of R's cmdscale(distance.matrix, eig=TRUE).
    Performs Classical Multidimensional Scaling (Principal Coordinate Analysis).
    """
    D = np.asarray(distance_matrix, dtype=float)
    n = D.shape[0]
    # Centering matrix H
    H = np.eye(n) - np.ones((n, n)) / n
    # Double-centered inner product matrix B
    B = -0.5 * H @ (D ** 2) @ H

    # Eigendecomposition
    eigvals, eigvecs = np.linalg.eigh(B)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]

    # Compute 2D coordinates using top 2 positive eigenvalues
    coords_2d = eigvecs[:, :2] * np.sqrt(np.maximum(eigvals[:2], 0))
    return coords_2d, eigvals


# =====================================================================
# 3. Impute Missing Values and Build Initial Random Forest (500 Trees)
# =====================================================================
data_imputed = rf_impute(
    data,
    target_col="hd",
    cat_cols=categorical_cols,
    cont_cols=continuous_cols,
    n_iter=6,
    random_state=42
)

X_imputed = data_imputed.drop(columns=["hd"])
y_imputed = data_imputed["hd"]

# In R, mtry defaults to floor(sqrt(13)) = 3, and ntree defaults to 500
model_500 = RandomForestClassifier(
    n_estimators=500,
    max_features="sqrt",
    oob_score=True,
    random_state=42,
    n_jobs=-1
)
model_500.fit(X_imputed, y_imputed)

# Print OOB Error Rate and OOB Confusion Matrix (equivalent to printing `model` in R)
oob_error_500 = 1 - model_500.oob_score_
oob_preds_500 = model_500.classes_[np.argmax(model_500.oob_decision_function_, axis=1)]
cm_500 = confusion_matrix(y_imputed, oob_preds_500, labels=["Healthy", "Unhealthy"])
cm_df_500 = pd.DataFrame(
    cm_500,
    index=["Healthy (True)", "Unhealthy (True)"],
    columns=["Healthy (Pred)", "Unhealthy (Pred)"]
)
cm_df_500["class.error"] = [
    cm_500[0, 1] / cm_500[0].sum(),
    cm_500[1, 0] / cm_500[1].sum()
]

print(f"\n--- 500 Trees OOB Error Rate: {oob_error_500 * 100:.2f}% ---")
print(cm_df_500)

# Plot OOB Error Rate for 500 Trees
oob_error_data_500 = get_oob_error_rates(model_500, X_imputed, y_imputed)
plt.figure(figsize=(8, 5))
sns.lineplot(data=oob_error_data_500, x="Trees", y="Error", hue="Type")
plt.title("OOB Error Rate Across 500 Trees")
plt.tight_layout()
# plt.savefig("oob_error_rate_500_trees.pdf")
plt.show()


# =====================================================================
# 4. Build Random Forest with 1,000 Trees
# =====================================================================
model_1000 = RandomForestClassifier(
    n_estimators=1000,
    max_features="sqrt",
    oob_score=True,
    random_state=42,
    n_jobs=-1
)
model_1000.fit(X_imputed, y_imputed)

print(f"\n--- 1000 Trees OOB Error Rate: {(1 - model_1000.oob_score_) * 100:.2f}% ---")

oob_error_data_1000 = get_oob_error_rates(model_1000, X_imputed, y_imputed)
plt.figure(figsize=(8, 5))
sns.lineplot(data=oob_error_data_1000, x="Trees", y="Error", hue="Type")
plt.title("OOB Error Rate Across 1,000 Trees")
plt.tight_layout()
# plt.savefig("oob_error_rate_1000_trees.pdf")
plt.show()


# =====================================================================
# 5. Tune `mtry` (`max_features` from 1 to 10)
# =====================================================================
oob_values = []
for i in range(1, 11):
    temp_model = RandomForestClassifier(
        n_estimators=1000,
        max_features=i,
        oob_score=True,
        random_state=42,
        n_jobs=-1
    )
    temp_model.fit(X_imputed, y_imputed)
    oob_values.append(1 - temp_model.oob_score_)

min_error = min(oob_values)
# Find optimal mtry (1-indexed to match R's `which(oob.values == min(oob.values))`)
best_mtry = oob_values.index(min_error) + 1

print("\nOOB Error Values for mtry 1..10:", [round(v, 4) for v in oob_values])
print(f"Minimum OOB Error: {min_error:.4f} at optimal mtry (max_features) = {best_mtry}")


# =====================================================================
# 6. Final Model & Classical MDS Plot Using (1 - Proximities)
# =====================================================================
final_model = RandomForestClassifier(
    n_estimators=1000,
    max_features=best_mtry,
    oob_score=True,
    random_state=42,
    n_jobs=-1
)
final_model.fit(X_imputed, y_imputed)

# Compute proximity matrix and convert to distance matrix (1 - proximity)
proximity_matrix = compute_proximity_matrix(final_model, X_imputed)
distance_matrix = 1.0 - proximity_matrix

# Run Classical MDS (cmdscale)
mds_values, mds_eig = cmdscale(distance_matrix)

# Calculate percentage of variation explained by each MDS axis
mds_var_per = np.round(mds_eig / np.sum(mds_eig) * 100, 1)

mds_data = pd.DataFrame({
    "Sample": data_imputed.index + 1,  # 1-based sample numbers like R's rownames
    "X": mds_values[:, 0],
    "Y": mds_values[:, 1],
    "Status": y_imputed.values
})

# Plot with sample indices as text labels (matching ggplot2's geom_text)
plt.figure(figsize=(10, 7))
palette = {"Healthy": "#F8766D", "Unhealthy": "#00BFC4"}  # ggplot2 default 2-color palette

for _, row in mds_data.iterrows():
    plt.text(
        row["X"],
        row["Y"],
        str(row["Sample"]),
        color=palette[row["Status"]],
        fontsize=9,
        ha="center",
        va="center"
    )

# Set axis limits and legend
plt.xlim(mds_data["X"].min() - 0.05, mds_data["X"].max() + 0.05)
plt.ylim(mds_data["Y"].min() - 0.05, mds_data["Y"].max() + 0.05)

handles = [
    plt.Line2D([0], [0], marker="o", color="w", label=status, markerfacecolor=color, markersize=8)
    for status, color in palette.items()
]
plt.legend(handles=handles, title="Status")

plt.xlabel(f"MDS1 - {mds_var_per[0]}%")
plt.ylabel(f"MDS2 - {mds_var_per[1]}%")
plt.title("MDS plot using (1 - Random Forest Proximities)")
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
# plt.savefig("random_forest_mds_plot.pdf")
plt.show()