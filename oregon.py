"""
prerequisites: download the Oregon Health Insurance Experiment data from
https://www.nber.org/research/data/oregon-health-insurance-experiment-data
"""
import argparse
import dte_adj

from matplotlib import pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression, LogisticRegression
import warnings
import random
import xgboost as xgb
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

def seed(i=123):
  random.seed(i)
  np.random.seed(i)


def convert_categoricals_to_int(df):
    """
    Convert all categorical variables in a DataFrame to integers
    """
    df_converted = df.copy()

    for col in df_converted.columns:
        if df_converted[col].dtype.name == 'category':
            print(df[col].unique())
            df_converted[col] = df_converted[col].cat.codes
            print(f"Converted {col} from category to int")

    return df_converted

def merge_ohie_admin_data(data_dir='OHIE_Data'):
    """
    Merge OHIE datasets following the List et al. strategy from R code

    Join strategy:
    1. descriptives INNER JOIN ed
    2. Result LEFT JOIN inp
    3. Result INNER JOIN state
    """

    # Load descriptives
    descriptives = pd.read_stata(Path(data_dir) / 'oregonhie_descriptive_vars.dta')
    print(f"Descriptives: {descriptives.shape}")

    # Load ED data
    ed = pd.read_stata(Path(data_dir) / 'oregonhie_ed_vars.dta')
    print(f"ED: {ed.shape}")
    print(ed.columns)

    ctrl_cols = [col for col in ed.columns if 'pre' in col and 'num' in col]
    if 'charg_tot_pre_ed' in ed.columns:
        ctrl_cols.append('charg_tot_pre_ed')

    print(f"\nControl columns identified: {len(ctrl_cols)}")
    print(f"Control columns: {ctrl_cols}")

    # Load in-person data with specific transformations
    inp = pd.read_stata(Path(data_dir) / 'oregonhie_inperson_vars.dta', convert_categoricals=False)
    print(f"In-person (original): {inp.shape}")

    # Apply coalesce (fillna) and select specific columns
    inp = inp.assign(
        gender_inp=(inp['gender_inp']),
        age_inp=(inp['age_inp']),
        health_last12_inp=(inp['health_last12_inp']),
        edu_inp=(inp['edu_inp'])
    )[['person_id', 'gender_inp', 'age_inp', 'health_last12_inp', 'edu_inp']]


    state = pd.read_stata(Path(data_dir) / 'oregonhie_stateprograms_vars.dta')


    state = state.assign(D=state['ohp_all_ever_inperson'].apply(lambda p: {"NOT enrolled": 0, "Enrolled": 1}.get(p)).astype(float))[['person_id', 'D']]
    # Step 1: descriptives INNER JOIN ed
    print("\nStep 1: descriptives INNER JOIN ed")
    print(f"  Before: descriptives={descriptives.shape}, ed={ed.shape}")
    dat = descriptives.merge(ed, on='person_id', how='inner')
    print(f"  After: {dat.shape}")

    # Step 2: result LEFT JOIN inp
    print("\nStep 2: result LEFT JOIN inp")
    print(f"  Before: dat={dat.shape}, inp={inp.shape}")
    dat = dat.merge(inp, on='person_id', how='left')
    print(f"  After: {dat.shape}")

    # Step 3: result INNER JOIN state
    print("\nStep 3: result INNER JOIN state")
    print(f"  Before: dat={dat.shape}, state={state.shape}")
    dat = dat.merge(state, on='person_id', how='inner')
    print(f"  After: {dat.shape}")
    print("W", dat['treatment'].unique())

    dat = dat.assign(
        Y=dat['num_hiun_cens_ed'],
        W=dat['treatment'].apply(lambda p: {"Not selected": 0, "Selected": 1}.get(p)),
    )

    dat['numhh_list'] = dat.numhh_list.cat.codes


    final_cols = ['person_id', 'numhh_list', 'Y', 'D', 'W'] + ctrl_cols + \
                 ['charg_tot_ed','num_visit_cens_ed', 'num_loun_cens_ed', 'num_off_cens_ed'] + \
                 ['gender_inp', 'age_inp', 'health_last12_inp', 'edu_inp']

    # Check which columns exist
    available_cols = [col for col in final_cols if col in dat.columns]
    missing_cols = [col for col in final_cols if col not in dat.columns]

    if missing_cols:
        print(f"\nWarning: {len(missing_cols)} columns not found in merged data:")
        print(missing_cols)

    dat = dat[available_cols]

    # Final coalesce for inp variables (replace NaN with -2)
    dat = dat.assign(
        gender_inp=dat['gender_inp'].fillna(-2),
        age_inp=dat['age_inp'].fillna(-2),
        health_last12_inp=dat['health_last12_inp'].fillna(-2),
        edu_inp=dat['edu_inp'].fillna(-2)
    )

    print("\n" + "="*80)
    print("FINAL DATASET SUMMARY")
    print("="*80)
    print(f"Shape: {dat.shape}")
    print("\nColumn names:")
    print(dat.columns.tolist())


    print("\nMissing values per column:")
    missing = dat.isnull().sum()
    if missing.sum() > 0:
        print(missing[missing > 0])
    else:
        print("No missing values!")

    print("\nBasic statistics for key variables:")
    key_vars = ['Y', 'D', 'W']
    print(dat[key_vars].describe())

    # dat = dat.dropna()

    return dat

def generate_data(data_dir='OHIE_Data'):
  merged_df = merge_ohie_admin_data(data_dir)
  _df_oregon = merged_df.dropna()
  _df_oregon = _df_oregon[_df_oregon.numhh_list < 2]
  X = _df_oregon[[
       'num_visit_pre_cens_ed',
       'num_hosp_pre_cens_ed', 'num_out_pre_cens_ed', 'num_on_pre_cens_ed',
       'num_off_pre_cens_ed', 'num_edcnnp_pre_ed', 'num_edcnpa_pre_ed',
       'num_epct_pre_ed', 'num_ne_pre_ed', 'num_unclas_pre_ed',
       'num_acsc_pre_cens_ed', 'num_chron_pre_cens_ed', 'num_inj_pre_cens_ed',
       'num_skin_pre_cens_ed', 'num_abdo_pre_cens_ed', 'num_back_pre_cens_ed',
       'num_heart_pre_cens_ed', 'num_head_pre_cens_ed',
       'num_depres_pre_cens_ed', 'num_depres_cens_ed',
       'num_psysub_pre_cens_ed', 'num_hiun_pre_cens_ed',
       'num_loun_pre_cens_ed', 'charg_tot_pre_ed', 'gender_inp', 'age_inp',
       'health_last12_inp', 'edu_inp'
  ]].values
  Y = _df_oregon.Y.values
  D = _df_oregon.D.values.astype(float)
  W = _df_oregon.W.values.astype(float)
  S = _df_oregon.numhh_list.values
  return X, D, Y, W, S

def calculate_metrics_and_save(empirical_results, linear_results, xgb_results, locations, output_prefix):
    """Calculate CI length reductions and save results to CSV."""
    # Extract estimates and bounds
    emp_est, emp_upper, emp_lower = empirical_results[0]
    lin_est, lin_upper, lin_lower = linear_results[0]
    xgb_est, xgb_upper, xgb_lower = xgb_results[0]

    # Calculate CI lengths
    emp_ci_length = emp_upper - emp_lower
    lin_ci_length = lin_upper - lin_lower
    xgb_ci_length = xgb_upper - xgb_lower

    # Calculate CI length reductions
    lin_ci_reduction = (1 - lin_ci_length / emp_ci_length) * 100
    xgb_ci_reduction = (1 - xgb_ci_length / emp_ci_length) * 100

    # For LPTE, results are for intervals between locations, so use locations[1:]
    # For LDTE, results match locations exactly
    if len(emp_est) == len(locations) - 1:
        # LPTE case: results are for intervals
        result_locations = locations[1:]
    else:
        # LDTE case: results match locations
        result_locations = locations

    # Create results dataframe
    results_df = pd.DataFrame({
        'locations': result_locations,
        'empirical_estimate': emp_est,
        'empirical_lower': emp_lower,
        'empirical_upper': emp_upper,
        'empirical_ci_length': emp_ci_length,
        'linear_estimate': lin_est,
        'linear_lower': lin_lower,
        'linear_upper': lin_upper,
        'linear_ci_length': lin_ci_length,
        'xgb_estimate': xgb_est,
        'xgb_lower': xgb_lower,
        'xgb_upper': xgb_upper,
        'xgb_ci_length': xgb_ci_length,
        'ci_length_reduction_linear_vs_empirical': lin_ci_reduction,
        'ci_length_reduction_xgb_vs_empirical': xgb_ci_reduction
    })

    # Save to CSV
    output_file = f"{output_prefix}_results.csv"
    results_df.to_csv(output_file, index=False)
    print(f"Results saved to {output_file}")

    # Print summary statistics
    print(f"\nAverage CI length reductions for {output_prefix}:")
    print(f"Linear vs Empirical: {lin_ci_reduction.mean():.2f}%")
    print(f"XGBoost vs Empirical: {xgb_ci_reduction.mean():.2f}%")

    return results_df

def create_ci_reduction_plot(results_df, locations, title_prefix):
    """Create CI length reduction plot."""
    plt.figure(figsize=(10, 6))
    plt.plot(
        results_df['locations'], results_df['ci_length_reduction_linear_vs_empirical'],
        color='blue', marker='o', label='Linear adjustment'
    )
    plt.plot(
        results_df['locations'], results_df['ci_length_reduction_xgb_vs_empirical'],
        color='red', marker='o', label='XGBoost adjustment'
    )
    plt.axhline(y=0, color='black', linewidth=1)
    plt.title(f"{title_prefix} CI Length Reduction: Adjusted vs Empirical", fontsize=14)
    plt.xlabel("Number of ED visits", fontsize=12)
    plt.ylabel("CI Length Reduction (%)", fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Analysis script for Oregon Health Insurance Experiment."
    )
    parser.add_argument(
        "--data_dir", type=str, default="OHIE_Data",
        help="Data directory (default: OHIE_Data)"
    )
    return parser.parse_args()

def main():
  args = parse_arguments()
  # LDTE
  empirical_ldtes = []
  linear_ldtes = []
  xgb_ldtes = []
  seed(123)
  treatment_arm = 1
  control_arm = 0
  locations = np.arange(15)
  # locations = np.linspace(0, 50000, 21)

  X, D, Y, Z, S = generate_data(args.data_dir)

  estimator = dte_adj.SimpleLocalDistributionEstimator()
  estimator.fit(X, Z, D, Y, S)
  beta, lower_bound, upper_bound  = estimator.predict_ldte(treatment_arm, control_arm, locations)
  empirical_ldtes.append((beta, upper_bound, lower_bound))

  estimator = dte_adj.AdjustedLocalDistributionEstimator(LogisticRegression(), folds=2)
  estimator.fit(X, Z, D, Y, S)
  beta, lower_bound, upper_bound  = estimator.predict_ldte(treatment_arm, control_arm, locations)
  linear_ldtes.append((beta, upper_bound, lower_bound))

  estimator = dte_adj.AdjustedLocalDistributionEstimator(xgb.XGBClassifier(
                          n_estimators=100,
                          max_depth=3,
                          learning_rate=0.00001,
                          objective='binary:logistic',
                          random_state=42,
                          verbosity=0
                      ), folds=2)
  estimator.fit(X, Z, D, Y, S)
  beta, lower_bound, upper_bound  = estimator.predict_ldte(treatment_arm, control_arm, locations)
  xgb_ldtes.append((beta, upper_bound, lower_bound))

  # Create figure with 3 subplots in a row
  _, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))

  # First subplot - Empirical DTE
  ax1.plot(locations, empirical_ldtes[0][0], label="empirical", color="green")
  ax1.fill_between(locations, empirical_ldtes[0][1], empirical_ldtes[0][2], alpha=0.3, color="green")
  ax1.set_title("Empirical LDTE")
  ax1.set_xlabel("Number of ED visits")
  ax1.set_ylabel("Probability")
  ax1.grid(True, alpha=0.3)

  # Second subplot - Linear Adjusted DTE
  ax2.plot(locations, linear_ldtes[0][0], label="linear", color="blue")
  ax2.fill_between(locations, linear_ldtes[0][1], linear_ldtes[0][2], alpha=0.3, color="blue")
  ax2.set_title("Linear Adjusted LDTE")
  ax2.set_xlabel("Number of ED visits")
  ax2.set_ylabel("Probability")
  ax2.grid(True, alpha=0.3)

  # Third subplot - XGB Adjusted DTE
  ax3.plot(locations, xgb_ldtes[0][0], label="XGB", color="red")
  ax3.fill_between(locations, xgb_ldtes[0][1], xgb_ldtes[0][2], alpha=0.3, color="red")
  ax3.set_title("XGBoost Adjusted LDTE")
  ax3.set_xlabel("Number of ED visits")
  ax3.set_ylabel("Probability")
  ax3.grid(True, alpha=0.3)

  # Adjust layout to prevent overlap
  plt.tight_layout()

  # Show the plot
  plt.show()

  # Calculate metrics and save LDTE results
  ldte_results = calculate_metrics_and_save(
      empirical_ldtes, linear_ldtes, xgb_ldtes, locations, "oregon_ldte"
  )

  # Create CI reduction plot for LDTE
  create_ci_reduction_plot(ldte_results, locations, "LDTE")

  # LPTE
  empirical_lptes = []
  linear_lptes = []
  xgb_lptes = []

  locations = np.array([ -1, 0, 1, 2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15])
  # locations = np.linspace(-2500, 50000, 22)

  estimator = dte_adj.SimpleLocalDistributionEstimator()
  estimator.fit(X, Z, D, Y, S)
  beta, lower_bound, upper_bound  = estimator.predict_lpte(treatment_arm, control_arm, locations)
  empirical_lptes.append((beta, upper_bound, lower_bound))

  estimator = dte_adj.AdjustedLocalDistributionEstimator(LinearRegression(), folds=2)
  estimator.fit(X, Z, D, Y, S)
  beta, lower_bound, upper_bound  = estimator.predict_lpte(treatment_arm, control_arm, locations)
  linear_lptes.append((beta, upper_bound, lower_bound))

  estimator = dte_adj.AdjustedLocalDistributionEstimator(xgb.XGBRegressor(
      n_estimators=100,
      max_depth=3,
      learning_rate=0.00001,
      objective='binary:logistic',
      random_state=42,
      verbosity=0
  ), folds=2)
  estimator.fit(X, Z, D, Y, S)
  beta, lower_bound, upper_bound  = estimator.predict_lpte(treatment_arm, control_arm, locations)
  xgb_lptes.append((beta, upper_bound, lower_bound))

  # Create figure with 3 subplots in a row
  _, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))

  # First subplot - Empirical PTE
  ax1.bar(locations[1:], empirical_lptes[0][0],
          width=locations[1:]-locations[:-1],
          color="green",
          yerr=[
              empirical_lptes[0][1]-empirical_lptes[0][0],
              empirical_lptes[0][0]-empirical_lptes[0][2],
          ],
          capsize=5)
  ax1.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
  ax1.set_title("Empirical LPTE")
  ax1.set_xlabel("Number of ED visits")
  ax1.set_ylabel("Probability")
  ax1.grid(True, alpha=0.3)

  # Second subplot - Linear Adjusted PTE
  ax2.bar(locations[1:], linear_lptes[0][0],
          width=locations[1:]-locations[:-1],
          color="blue",
          yerr=[
              linear_lptes[0][1]-linear_lptes[0][0],
              linear_lptes[0][0]-linear_lptes[0][2],
          ],
          capsize=5)
  ax2.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
  ax2.set_title("Linear Adjusted LPTE")
  ax2.set_xlabel("Number of ED visits")
  ax2.set_ylabel("Probability")
  ax2.grid(True, alpha=0.3)

  # Third subplot - XGB Adjusted PTE
  ax3.bar(locations[1:], xgb_lptes[0][0],
          width=locations[1:]-locations[:-1],
          color="red",
          yerr=[
              xgb_lptes[0][1]-xgb_lptes[0][0],
              xgb_lptes[0][0]-xgb_lptes[0][2],
          ],
          capsize=5)
  ax3.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
  ax3.set_title("XGB Adjusted LPTE")
  ax3.set_xlabel("Number of ED visits")
  ax3.set_ylabel("Probability")
  ax3.grid(True, alpha=0.3)

  # Adjust layout to prevent overlap
  plt.tight_layout()

  # Show the plot
  plt.show()

  # Calculate metrics and save LPTE results
  lpte_results = calculate_metrics_and_save(
      empirical_lptes, linear_lptes, xgb_lptes, locations, "oregon_lpte"
  )

  # Create CI reduction plot for LPTE
  create_ci_reduction_plot(lpte_results, locations, "LPTE")

if __name__ == "__main__":
    main()
