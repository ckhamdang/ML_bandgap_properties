import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from collections import Counter
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)
from sklearn.model_selection import (
    LeaveOneOut,
    GridSearchCV
)

# Load data
# data_file = 'Dataset/Reference_data.csv'
# output_name = 'Reference_KRR'

# data_file = 'Dataset/DFT_cubic_A2BX6.csv'
# output_name = 'Cubic_KRR'

data_file = 'Dataset/DFT_rhombohedral_A2BX6.csv'
output_name = 'Rhombohedral_KRR'

data = pd.read_csv(data_file)
csvdata = data.to_numpy()

material = csvdata[:, 0]
material_type = csvdata[:, 1]
E_g = csvdata[:, -1]
X = csvdata[:, 2:-1]

# Define feature names
feature_names = [
    "# of A",
    "# of B",
    "# of X",
    "W_B",
    "EN_B",
    "EA_B",
    "1IE_B",
    "2IE_B",
    "3IE_B",
    "D_B",
    "S_B",
    "HV_B",
    "W_X",
    "S_X",
    "t(AR)",
    "u(IR)"
]

# Check whether the feature count matches the dataset
if X.shape[1] != len(feature_names):
    raise ValueError(
        f"The dataset contains {X.shape[1]} feature columns, "
        f"but {len(feature_names)} feature names were provided."
    )

# Convert data to floating-point arrays
X_fl = np.asarray(X, dtype=float)
E_g_fl = np.asarray(E_g, dtype=float)

# Define the hyperparameter search space
param_grid = {
    'alpha': [0.01, 0.1, 1, 10],
    'kernel': ['linear', 'rbf'],
    'gamma': [0.01, 0.1, 1]
}

number_of_combinations = int(
    np.prod([
        len(values)
        for values in param_grid.values()
    ])
)

print('Hyperparameter search ranges:')

for parameter, values in param_grid.items():
    print(f'{parameter}: {values}')

print(
    'Total number of parameter combinations:',
    number_of_combinations
)

# Save the hyperparameter search ranges
search_range_rows = []

for parameter, values in param_grid.items():
    search_range_rows.append({
        'Hyperparameter': parameter,
        'Search values': str(values),
        'Number of values': len(values)
    })

search_range_df = pd.DataFrame(search_range_rows)

search_range_df.to_csv(
    f'{output_name}_Hyperparameter_Search_Ranges.csv',
    index=False
)

# Prepare LOOCV storage
Pred_fl = np.zeros(
    len(E_g_fl),
    dtype=float
)

best_params_list = []

# Nested LOOCV
loo = LeaveOneOut()

for fold, (train_idx, test_idx) in enumerate(
    loo.split(X_fl),
    start=1
):

    print(
        f'\nLOOCV iteration {fold}/{len(E_g_fl)}'
    )

    X_train = X_fl[train_idx]
    X_test = X_fl[test_idx]

    y_train = E_g_fl[train_idx]
    y_test = E_g_fl[test_idx]

    # Define the KRR model
    krr = KernelRidge()

    # Inner five-fold cross-validation for grid search
    grid_search = GridSearchCV(
        estimator=krr,
        param_grid=param_grid,
        cv=5,
        scoring='neg_mean_squared_error',
        n_jobs=1,
        refit=True,
        return_train_score=False
    )

    grid_search.fit(
        X_train,
        y_train
    )

    # GridSearchCV automatically refits the best estimator
    best_krr = grid_search.best_estimator_

    # Predict the held-out material
    prediction = best_krr.predict(X_test)[0]
    Pred_fl[test_idx[0]] = prediction

    # Save the optimized parameters
    best_params_list.append(
        grid_search.best_params_
    )

    print(
        f'Held-out material: '
        f'{material[test_idx[0]]}'
    )

    print(
        f'Predicted: {prediction:.3f} eV, '
        f'Actual: {y_test[0]:.3f} eV'
    )

    print(
        'Best parameters:',
        grid_search.best_params_
    )

    print('-' * 50)

# Calculate final LOOCV performance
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

print('\nFinal LOOCV model metrics:')
print(f'R²: {r2:.4f}')
print(f'RMSE: {rmse:.4f} eV')
print(f'MAE: {mae:.4f} eV')

# Save model metrics
metrics_df = pd.DataFrame({
    'Model': ['KRR'],
    'Validation': ['Nested LOOCV'],
    'Inner validation': ['Five-fold cross-validation'],
    'Scoring function': ['Negative mean squared error'],
    'R2': [r2],
    'RMSE (eV)': [rmse],
    'MAE (eV)': [mae],
    'Number of samples': [len(E_g_fl)],
    'Number of parameter combinations': [
        number_of_combinations
    ]
})

metrics_df.to_csv(
    f'{output_name}_LOOCV_Metrics.csv',
    index=False
)

# Save LOOCV predictions
predictions_df = pd.DataFrame({
    'Material': material,
    'Material type': material_type,
    'DFT band gap (eV)': E_g_fl,
    'ML prediction (eV)': Pred_fl,
    'Residual (eV)': E_g_fl - Pred_fl,
    'Absolute error (eV)': np.abs(
        E_g_fl - Pred_fl
    )
})

predictions_df.to_csv(
    f'{output_name}_LOOCV_Predictions.csv',
    index=False
)

# Save the best parameters from every LOOCV fold
best_params_df = pd.DataFrame(
    best_params_list
)

best_params_df.insert(
    0,
    'LOOCV Fold',
    np.arange(
        1,
        len(best_params_df) + 1
    )
)

best_params_df.insert(
    1,
    'Held-out Material',
    material
)

best_params_df.to_csv(
    f'{output_name}_LOOCV_Best_Hyperparameters.csv',
    index=False
)

print('\nBest parameters selected in each fold:')

print(
    best_params_df.to_string(
        index=False
    )
)

# Calculate the frequency of each selected value
frequency_rows = []

for parameter, search_values in param_grid.items():

    selected_values = [
        str(params[parameter])
        for params in best_params_list
    ]

    value_counts = pd.Series(
        selected_values
    ).value_counts()

    for value, count in value_counts.items():

        frequency_rows.append({
            'Hyperparameter': parameter,
            'Search range': str(search_values),
            'Selected value': value,
            'Frequency': int(count),
            'Percentage of folds': round(
                100 * count /
                len(best_params_list),
                2
            )
        })

frequency_df = pd.DataFrame(
    frequency_rows
)

frequency_df.to_csv(
    f'{output_name}_Hyperparameter_Frequency.csv',
    index=False
)

print('\nFrequency of selected hyperparameter values:')

print(
    frequency_df.to_string(
        index=False
    )
)

# Find the most frequently selected individual values
most_frequent_rows = []

for parameter, search_values in param_grid.items():

    selected_values = [
        str(params[parameter])
        for params in best_params_list
    ]

    counts = pd.Series(
        selected_values
    ).value_counts()

    most_common_value = counts.index[0]
    most_common_count = int(counts.iloc[0])

    most_frequent_rows.append({
        'Hyperparameter': parameter,
        'Search range': str(search_values),
        'Most frequently selected value':
            most_common_value,
        'Frequency': most_common_count,
        'Percentage of folds': round(
            100 * most_common_count /
            len(best_params_list),
            2
        )
    })

most_frequent_df = pd.DataFrame(
    most_frequent_rows
)

most_frequent_df.to_csv(
    f'{output_name}_Most_Frequent_Hyperparameters.csv',
    index=False
)

print(
    '\nMost frequently selected value '
    'for each hyperparameter:'
)

print(
    most_frequent_df.to_string(
        index=False
    )
)

# Count complete hyperparameter combinations
parameter_combinations = Counter(
    tuple(
        (key, str(value))
        for key, value in sorted(
            params.items()
        )
    )
    for params in best_params_list
)

combination_rows = []

for combination, count in (
    parameter_combinations.most_common()
):

    row = dict(combination)

    row['Frequency'] = int(count)

    row['Percentage of folds'] = round(
        100 * count /
        len(best_params_list),
        2
    )

    combination_rows.append(row)

combination_df = pd.DataFrame(
    combination_rows
)

combination_df.to_csv(
    f'{output_name}_Hyperparameter_Combinations.csv',
    index=False
)

print(
    '\nMost frequently selected complete '
    'hyperparameter combinations:'
)

print(
    combination_df
    .head(10)
    .to_string(index=False)
)

# Create parity plot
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

    plot_color = custom_colors.get(
        typ,
        '#808080'
    )

    ax.scatter(
        E_g_fl[idx],
        Pred_fl[idx],
        color=plot_color,
        label=typ,
        s=150,
        edgecolor='k',
        marker='o'
    )

# Diagonal parity line
ax.plot(
    [-1, 8],
    [-1, 8],
    color='k',
    linestyle='-'
)

ax.set_xlim([-1, 8])
ax.set_ylim([-1, 8])

ax.set_xticks([
    0, 1, 2, 3, 4,
    5, 6, 7, 8
])

ax.set_yticks([
    0, 1, 2, 3, 4,
    5, 6, 7, 8
])

ax.set_xlabel(
    'DFT calculation (eV)',
    fontsize=26
)

ax.set_ylabel(
    'ML prediction (eV)',
    fontsize=26
)

ax.set_title(
    'Band gap energy',
    fontsize=26,
    pad=10
)

ax.tick_params(
    axis='both',
    width=2,
    length=8,
    labelsize=24
)

for spine in ax.spines.values():
    spine.set_linewidth(2)

# Add performance metrics to the lower right corner
metrics_text = (
    f"$R^2$ = {r2:.2f}\n"
    f"RMSE = {rmse:.2f} eV"
)

ax.text(
    0.97,
    0.03,
    metrics_text,
    transform=ax.transAxes,
    fontsize=20,
    verticalalignment='bottom',
    horizontalalignment='right'
)

ax.legend(
    fontsize=14,
    frameon=False
)

plt.tight_layout()

plt.savefig(
    f'{output_name}_LOOCV_Parity.png',
    dpi=450,
    bbox_inches='tight'
)

plt.show()