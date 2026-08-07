import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.inspection import (
    permutation_importance
)
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)
from sklearn.model_selection import (
    LeaveOneOut,
    GridSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

# Load data
data = pd.read_csv('Reference_data.csv')

csvdata = data.to_numpy()

material = csvdata[:, 0]
material_type = csvdata[:, 1]
E_g = csvdata[:, -1]
X = csvdata[:, 2:-1]

# Define feature names
feature_names = [
    "# of A", "# of B", "# of X",
    "W_A", "EN_A", "EA_A",
    "1st IE_A", "2nd IE_A", "3rd IE_A",
    "AR_A", "CR_A", "IR_A", "D_A", "S_A", "HV_A",
    "W_B", "EN_B", "EA_B",
    "1st IE_B", "2nd IE_B", "3rd IE_B",
    "AR_B", "CR_B", "IR_B", "D_B", "S_B", "HV_B", "OS_B",
    "W_X", "EN_X", "EA_X",
    "1st IE_X", "2nd IE_X", "3rd IE_X",
    "AR_X", "CR_X", "IR_X", "D_X", "S_X", "HV_X",
    "t(AR)", "t(IR)", "u(AR)", "u(IR)"
]

if X.shape[1] != len(feature_names):
    raise ValueError(
        f"The dataset contains {X.shape[1]} feature columns, "
        f"but {len(feature_names)} feature names were provided."
    )

# Convert data types
X_fl = np.array(X, dtype=float)
E_g_fl = np.array(E_g, dtype=float)

# Parameter grids
# Gamma is tested only for the RBF kernel.
param_grid = [
    {
        'model__kernel': ['linear'],
        'model__C': [0.1, 1, 10, 100],
        'model__epsilon': [
            0.01, 0.1, 0.2
        ]
    },
    {
        'model__kernel': ['rbf'],
        'model__C': [0.1, 1, 10, 100],
        'model__epsilon': [
            0.01, 0.1, 0.2
        ],
        'model__gamma': [
            0.01, 0.1, 1
        ]
    }
]

# LOOCV prediction array
Pred_fl = np.zeros(len(E_g_fl))

# Store best parameters and permutation importance
best_params_list = []
feature_importances_list = []

# LOOCV loop
np.random.seed(42)

for i, (train_idx, test_idx) in enumerate(
    LeaveOneOut().split(X_fl)
):

    print(
        f'LOOCV Iteration {i+1}/{len(E_g_fl)}'
    )

    X_train = X_fl[train_idx]
    X_test = X_fl[test_idx]

    y_train = E_g_fl[train_idx]
    y_test = E_g_fl[test_idx]

    # Scaling occurs inside nested CV
    svr = Pipeline([
        ('scaler', StandardScaler()),
        ('model', SVR())
    ])

    grid_search = GridSearchCV(
        estimator=svr,
        param_grid=param_grid,
        cv=5,
        scoring='neg_mean_squared_error',
        n_jobs=1
    )

    grid_search.fit(
        X_train,
        y_train
    )

    best_svr = (
        grid_search.best_estimator_
    )

    # Predict
    Pred_fl[test_idx] = (
        best_svr.predict(X_test)
    )

    # Remove model__ prefix from parameter names
    clean_best_params = {
        key.replace('model__', ''): value
        for key, value
        in grid_search.best_params_.items()
    }

    best_params_list.append(
        clean_best_params
    )

    # Permutation importance evaluated on
    permutation_result = permutation_importance(
        best_svr,
        X_train,
        y_train,
        scoring='neg_mean_squared_error',
        n_repeats=10,
        random_state=42,
        n_jobs=1
    )

    importances = np.maximum(
        permutation_result.importances_mean,
        0
    )

    importance_sum = importances.sum()

    if importance_sum > 0:
        importances = (
            importances / importance_sum
        )

    feature_importances_list.append(
        importances
    )

    print(
        f'Predicted: {Pred_fl[test_idx][0]:.3f}, '
        f'Actual: {y_test[0]:.3f}'
    )

    print(
        'Best params:',
        clean_best_params
    )

    print('-' * 50)

# Final performance metrics
r2 = r2_score(
    E_g_fl,
    Pred_fl
)

rmse = np.sqrt(
    mean_squared_error(
        E_g_fl,
        Pred_fl
    )
)

mae = mean_absolute_error(
    E_g_fl,
    Pred_fl
)

print('\nFinal Model Metrics:')
print('R² Score:', r2)
print('RMSE:', rmse)
print('MAE:', mae)

# Average permutation importance
mean_feature_importances = np.mean(
    feature_importances_list,
    axis=0
)

feature_importances_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': mean_feature_importances
})

feature_importances_df = (
    feature_importances_df
    .sort_values(
        by='Importance',
        ascending=False
    )
)

# Plot feature importance
fig, ax = plt.subplots(
    figsize=(8, 14)
)

ax.barh(
    feature_importances_df['Feature'],
    feature_importances_df['Importance'],
    color='#371B58'
)

ax.set_xlabel(
    'Relative feature importance',
    fontsize=24
)

ax.set_title(
    'Permutation feature importances',
    fontsize=20,
    pad=10
)

ax.invert_yaxis()
ax.set_xlim([0, 0.6])

ax.set_xticks([
    0, 0.1, 0.2, 0.3,
    0.4, 0.5, 0.6
])

plt.tick_params(
    axis='both',
    width=2,
    length=8
)

plt.tick_params(
    axis='y',
    labelsize=22
)

plt.tick_params(
    axis='x',
    labelsize=22
)

for spine in ax.spines.values():
    spine.set_linewidth(2)

plt.tight_layout()

plt.savefig(
    'SVR_FeatureImportance.png',
    dpi=450
)

plt.show()


# Parity plot
custom_colors = {
    'ABX3': '#563A9C',
    'A2BX6': '#8E7DBE',
    "A2BB'X6": '#8576FF',
    'A3B2X9': '#EFBBCF',
    'A4BX6': '#FFD5CD'
}

fig, ax = plt.subplots(
    figsize=(8, 8)
)

for typ in np.unique(material_type):

    idx = np.where(
        material_type == typ
    )

    ax.scatter(
        E_g_fl[idx],
        Pred_fl[idx],
        color=custom_colors[typ],
        label=typ,
        s=150,
        edgecolor='k',
        marker='o'
    )

ax.plot(
    [-1, 8],
    [-1, 8],
    c='k',
    ls='-'
)

ax.set_xlim([-1, 8])
ax.set_ylim([-1, 8])

ax.set_xticks([
    0, 1, 2, 3, 4,
    5, 6, 7, 8
])

ax.set_xlabel(
    'DFT Calculation',
    fontsize=26
)

ax.set_ylabel(
    'ML Prediction',
    fontsize=26
)

ax.set_title(
    'Band gap energy',
    fontsize=26,
    pad=10
)

plt.tick_params(
    axis='y',
    width=2,
    length=8,
    labelsize=24
)

plt.tick_params(
    axis='x',
    width=2,
    length=8,
    labelsize=24
)

for spine in ax.spines.values():
    spine.set_linewidth(2)

plt.tight_layout()

plt.savefig(
    'SVR_LOOCV.png',
    dpi=450
)

plt.show()