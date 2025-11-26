import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu, kruskal, spearmanr
import statsmodels.api as sm
from statsmodels.formula.api import glm
from statsmodels.miscmodels.ordinal_model import OrderedModel

data = {
    'Author': ['He, Jing', 'Alexander W. Hartland', 'Kirsch, Jacob M. MD', 'Tze Khiang Tan, MBChB',
               'DingYuan Fan, MBBS', 'Jorge Rojas', 'Richard Donovan', 'Chuan-Xiu Sun',
               'Jaroslaw Pecold', 'Jian Zhong', 'Hua-Mei Deng', 'Hayden Box',
               'Liang-Tseng Kuo', 'Yu, Bin-feng MD', 'Alexander N Berk'],
    'Year': [2017, 2021, 2017, 2024, 2021, 2020, 2021, 2017, 2021, 2024, 2023, 2018, 2018, 2017, 2024],
    'Level of Evidence': ['Level 3', 'Level 1', 'Level 3', 'Level 2', 'Level 1', 'Level 3', 'Level 3', 'Level 3',
                         'Level 2', 'Level 1', 'Level 1', 'Level 3', 'Level 3', 'Level 3', 'Level 1'],
    'Spin Present': ['Y', 'Y', 'Y', 'N', 'Y', 'Y', 'Y', 'Y', 'Y', 'N', 'N', 'Y', 'Y', 'Y', 'Y'],
    'Number of Spin Types': [4, 4, 3, 0, 3, 3, 3, 3, 2, 0, 0, 5, 2, 4, 3],
    'Impact Factor': [1.4, 4.2, 5.3, 2.8, 2.8, 1.5, 1.5, 1.8, 5.0, 2.2, 1.0, 0.31, 2.0, 2.028, 1.5],
    'AMSTAR 2 Rating': [6, 13, 7, 16, 16, 16, 14, 13, 10, 12, 11, 8, 11, 10, 9],
    'AMSTAR 2 Confidence': ['Critically Low', 'High', 'Low', 'High', 'High', 'High', 'Low', 'Critically Low',
                           'Critically Low', 'Critically Low', 'Critically Low', 'Critically Low', 'Critically Low',
                           'Critically Low', 'Critically Low']
}
df = pd.DataFrame(data)

df['Spin_Binary'] = df['Spin Present'].apply(lambda x: 1 if x == 'Y' else 0)


confidence_map = {'Critically Low': 0, 'Low': 1, 'High': 2}
df['AMSTAR_ordinal'] = df['AMSTAR 2 Confidence'].map(confidence_map)


results = []
ci_list = []

def bootstrap_correlation_ci(x, y, correlation_type, n_bootstraps=1000, confidence_level=0.95):
    """
    Performs estimation of 95% confidence intervals for correlation coefficients.
    """
    bootstrapped_correlations = []
    n = len(x)

    for _ in range(n_bootstraps):

        indices = np.random.choice(n, n, replace=True)
        x_resample = x.iloc[indices]
        y_resample = y.iloc[indices]

        if correlation_type == 'point_biserial':
            if len(y_resample.unique()) == 2:
                corr, _ = stats.pointbiserialr(x_resample, y_resample)
            else:
                continue
        elif correlation_type == 'spearman':
            corr, _ = stats.spearmanr(x_resample, y_resample)
        else:
            raise ValueError("Invalid Correlation, Must Be 'point_biserial' or 'spearman'.")

        bootstrapped_correlations.append(corr)

    bootstrapped_correlations = np.array(bootstrapped_correlations)

    alpha = 1.0 - confidence_level
    lower_percentile = alpha / 2.0 * 100
    upper_percentile = (1.0 - alpha / 2.0) * 100

    lower_bound, upper_bound = np.percentile(bootstrapped_correlations, [lower_percentile, upper_percentile])

    return lower_bound, upper_bound

# 1. Level of Evidence vs Presence of Spin
contingency_loe_spin = pd.crosstab(df['Level of Evidence'], df['Spin Present'])
_, p_value_loe_spin = fisher_exact(contingency_loe_spin)
results.append(["Level of Evidence vs Presence of Spin", "Fisher's Exact Test", p_value_loe_spin, "Not significant" if p_value_loe_spin >= 0.05 else "Significant"])
ci_list.append("N/A")

# 2. Level of Evidence vs Number of Spin Types
groups_loe = []
for loe in df['Level of Evidence'].unique():
    group = df[df['Level of Evidence'] == loe]['Number of Spin Types']
    if len(group) > 0:
        groups_loe.append(group)

try:
    h_stat, p_value_kw_loe = kruskal(*groups_loe)
    results.append(["Level of Evidence vs Number of Spin Types", "Kruskal-Wallis Test", p_value_kw_loe, "Not significant" if p_value_kw_loe >= 0.05 else "Significant"])
    ci_list.append("N/A")
except Exception as e:
    loe_map = {'Level 1': 1, 'Level 2': 2, 'Level 3': 3}
    df['LOE_numeric'] = df['Level of Evidence'].map(loe_map)
    corr, p_value_loe_spinnum = spearmanr(df['LOE_numeric'], df['Number of Spin Types'])
    results.append(["Level of Evidence vs Number of Spin Types", "Spearman Correlation", p_value_loe_spinnum, "Not significant" if p_value_loe_spinnum >= 0.05 else "Significant"])

    lower_bound, upper_bound = bootstrap_correlation_ci(df['LOE_numeric'], df['Number of Spin Types'], 'spearman')
    ci_list.append(f"({lower_bound:.3f}, {upper_bound:.3f})")

# 3. Year of Publication vs Presence of Spin
corr_year_spin, p_value_year_spin = stats.pointbiserialr(df['Year'], df['Spin_Binary'])
results.append(["Year of Publication vs Presence of Spin", "Point-biserial Correlation", p_value_year_spin, "Not significant" if p_value_year_spin >= 0.05 else "Significant"])

lower_bound, upper_bound = bootstrap_correlation_ci(df['Year'], df['Spin_Binary'], 'point_biserial')
ci_list.append(f"({lower_bound:.3f}, {upper_bound:.3f})")

# 4. Year of Publication vs Number of Spin Types
corr_year_spinnum, p_value_year_spinnum = spearmanr(df['Year'], df['Number of Spin Types'])
results.append(["Year of Publication vs Number of Spin Types", "Spearman Correlation", p_value_year_spinnum, "Not significant" if p_value_year_spinnum >= 0.05 else "Significant"])

lower_bound, upper_bound = bootstrap_correlation_ci(df['Year'], df['Number of Spin Types'], 'spearman')
ci_list.append(f"({lower_bound:.3f}, {upper_bound:.3f})")

# 5. AMSTAR 2 Confidence Rating vs Presence of Spin - Ordinal Logistic Regression
model_amstar = OrderedModel(df['AMSTAR_ordinal'],
                           df[['Spin_Binary']],
                           distr='logit').fit(method='bfgs', disp=False)
p_value_amstar_spin = model_amstar.pvalues['Spin_Binary']
results.append(["AMSTAR 2 Confidence Rating vs Presence of Spin", "Ordinal Logistic Regression", p_value_amstar_spin, "Not significant" if p_value_amstar_spin >= 0.05 else "Significant"])

# Get CI for Odds Ratio
ci_amstar_lower = np.exp(model_amstar.conf_int().loc['Spin_Binary', 0])
ci_amstar_upper = np.exp(model_amstar.conf_int().loc['Spin_Binary', 1])
ci_list.append(f"OR: ({ci_amstar_lower:.3f}, {ci_amstar_upper:.3f})")

# 6. AMSTAR 2 Confidence Rating vs Number of Spin Types
critically_low = df[df['AMSTAR 2 Confidence'] == 'Critically Low']['Number of Spin Types']
low = df[df['AMSTAR 2 Confidence'] == 'Low']['Number of Spin Types']

try:
    u_stat, p_value_critlow_vs_low = mannwhitneyu(critically_low, low, alternative='two-sided')
    results.append(["AMSTAR 2 Confidence Rating vs Number of Spin Types", "Mann-Whitney U Test", p_value_critlow_vs_low, "Not significant" if p_value_critlow_vs_low >= 0.05 else "Significant"])
    ci_list.append("N/A")
except Exception as e:
    groups_amstar = []
    for conf in df['AMSTAR 2 Confidence'].unique():
        group = df[df['AMSTAR 2 Confidence'] == conf]['Number of Spin Types']
        if len(group) > 0:
            groups_amstar.append(group)
    if len(groups_amstar) >= 2:
        try:
            h_stat, p_value_amstar_spinnum = kruskal(*groups_amstar)
            results.append(["AMSTAR 2 Confidence Rating vs Number of Spin Types", "Kruskal-Wallis Test", p_value_amstar_spinnum, "Not significant" if p_value_amstar_spinnum >= 0.05 else "Significant"])
            ci_list.append("N/A")
        except:
            results.append(["AMSTAR 2 Confidence Rating vs Number of Spin Types", "Failed - insufficient data", np.nan, "Not applicable"])
            ci_list.append("N/A")
    else:
        results.append(["AMSTAR 2 Confidence Rating vs Number of Spin Types", "Failed - insufficient groups", np.nan, "Not applicable"])
        ci_list.append("N/A")

# 7. AMSTAR 2 Numerical Rating vs Presence of Spin
spin_yes = df[df['Spin Present'] == 'Y']['AMSTAR 2 Rating']
spin_no = df[df['Spin Present'] == 'N']['AMSTAR 2 Rating']
u_stat, p_value_amstarnum_spin = mannwhitneyu(spin_yes, spin_no, alternative='two-sided')
results.append(["AMSTAR 2 Numerical Rating vs Presence of Spin", "Mann-Whitney U Test", p_value_amstarnum_spin, "Not significant" if p_value_amstarnum_spin >= 0.05 else "Significant"])
ci_list.append("N/A")

# 8. AMSTAR 2 Numerical Rating vs Number of Spin Types
corr_amstarnum_spinnum, p_value_amstarnum_spinnum = spearmanr(df['AMSTAR 2 Rating'], df['Number of Spin Types'])
results.append(["AMSTAR 2 Numerical Rating vs Number of Spin Types", "Spearman Correlation", p_value_amstarnum_spinnum, "Not significant" if p_value_amstarnum_spinnum >= 0.05 else "Significant"])

lower_bound, upper_bound = bootstrap_correlation_ci(df['AMSTAR 2 Rating'], df['Number of Spin Types'], 'spearman')
ci_list.append(f"({lower_bound:.3f}, {upper_bound:.3f})")

# 9. Impact Factor vs Presence of Spin - Logistic Regression
X_impact = sm.add_constant(df['Impact Factor'])
model_impact = sm.GLM(df['Spin_Binary'], X_impact, family=sm.families.Binomial()).fit()
p_value_impact_spin = model_impact.pvalues[1]
results.append(["Impact Factor vs Presence of Spin", "Logistic Regression", p_value_impact_spin, "Not significant" if p_value_impact_spin >= 0.05 else "Significant"])

# Get CI for Odds Ratio
ci_impact_lower = np.exp(model_impact.conf_int()[0][1])
ci_impact_upper = np.exp(model_impact.conf_int()[1][1])
ci_list.append(f"OR: ({ci_impact_lower:.3f}, {ci_impact_upper:.3f})")

# 10. Impact Factor vs Number of Spin Types
corr_impact_spinnum, p_value_impact_spinnum = spearmanr(df['Impact Factor'], df['Number of Spin Types'])
results.append(["Impact Factor vs Number of Spin Types", "Spearman Correlation", p_value_impact_spinnum, "Not significant" if p_value_impact_spinnum >= 0.05 else "Significant"])

lower_bound, upper_bound = bootstrap_correlation_ci(df['Impact Factor'], df['Number of Spin Types'], 'spearman')
ci_list.append(f"({lower_bound:.3f}, {upper_bound:.3f})")

results_df = pd.DataFrame(results, columns=["Analysis", "Statistical Test", "p-value", "Significance"])
results_df["95% CI"] = ci_list


results_df["p-value"] = results_df["p-value"].apply(lambda x: f"{x:.4f}" if not pd.isna(x) else "N/A")

print("Statistical Analysis Results Table with 95% Confidence Intervals:")
print(results_df.to_string(index=False))
