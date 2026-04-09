import pandas as pd
import numpy as np

print("1. Loading and Preparing Data...")

# ==========================================
# 1. DATA PREPARATION
# ==========================================
GDP_FILE = 'API_NY.GDP.MKTP.KD_DS2_en_csv_v2_213435/API_NY.GDP.MKTP.KD_DS2_en_csv_v2_213435.csv'
META_FILE = 'API_NY.GDP.MKTP.KD_DS2_en_csv_v2_213435/Metadata_Country_API_NY.GDP.MKTP.KD_DS2_en_csv_v2_213435.csv'
CONS_FILE = 'API_NE.CON.TOTL.KD_DS2_en_csv_v2_14052/API_NE.CON.TOTL.KD_DS2_en_csv_v2_14052.csv'

df_gdp = pd.read_csv(GDP_FILE, skiprows=4)
df_cons = pd.read_csv(CONS_FILE, skiprows=4)
df_meta = pd.read_csv(META_FILE)

def reshape_to_panel(df, value_name):
    years = [str(y) for y in range(1960, 2025)]
    available_years = [y for y in years if y in df.columns]
    df_long = pd.melt(df, id_vars=['Country Name', 'Country Code'], value_vars=available_years, 
                      var_name='Year', value_name=value_name)
    df_long['Year'] = df_long['Year'].astype(int)
    return df_long

panel_gdp = reshape_to_panel(df_gdp, 'Real_GDP')
panel_cons = reshape_to_panel(df_cons, 'Real_Consumption')

master_panel = pd.merge(panel_gdp, panel_cons, on=['Country Name', 'Country Code', 'Year'], how='outer')

df_meta = df_meta[['Country Code', 'IncomeGroup']].dropna()
df_meta['Economy_Type'] = np.where(df_meta['IncomeGroup'].str.contains('High income'), 'Advanced', 'Developing')
master_panel = pd.merge(master_panel, df_meta[['Country Code', 'Economy_Type']], on='Country Code', how='left')

# ==========================================
# 2. PREPARING VARIABLES FOR REGRESSION
# ==========================================
master_panel.dropna(subset=['Real_GDP', 'Real_Consumption', 'Economy_Type'], how='any', inplace=True)
master_panel = master_panel.sort_values(by=['Country Code', 'Year']).reset_index(drop=True)

# Calculate Delta Log
master_panel['Log_Consumption'] = np.log(master_panel['Real_Consumption'])
master_panel['Log_GDP'] = np.log(master_panel['Real_GDP'])

master_panel['Delta_Log_Cons'] = master_panel.groupby('Country Code')['Log_Consumption'].diff()
master_panel['Delta_Log_GDP'] = master_panel.groupby('Country Code')['Log_GDP'].diff()

reg_df = master_panel.dropna(subset=['Delta_Log_Cons', 'Delta_Log_GDP']).copy()
reg_df = reg_df.set_index(['Country Code', 'Year'])

# ==========================================
# QUESTION 4: Compute Beta^u for World, Advanced, Developing
# ==========================================
print("\n2. Estimating Panel Regressions for Question 4...")

from linearmodels.panel import PanelOLS
import statsmodels.api as sm

def estimate_beta(df_subset, group_name):
    """Function to run Fixed Effects Panel Regression and return Beta^u"""
    Y = df_subset['Delta_Log_Cons']
    X = df_subset[['Delta_Log_GDP']]
    X = sm.add_constant(X)
    
    # Estimate Model with Country Fixed Effects
    model = PanelOLS(Y, X, entity_effects=True)
    results = model.fit(cov_type='robust')
    
    beta = results.params['Delta_Log_GDP']
    p_value = results.pvalues['Delta_Log_GDP']
    
    print(f"-> Beta^u for {group_name:<20}: {beta:.4f} (p-value: {p_value:.4f})")
    return beta

print("\n" + "="*50)
print("   RESULTS FOR QUESTION 4 (Amount of Shock NOT Smoothed)")
print("="*50)

# 1. World as a whole
beta_world = estimate_beta(reg_df, "The World")

# 2. Advanced Economies
reg_adv = reg_df[reg_df['Economy_Type'] == 'Advanced']
beta_adv = estimate_beta(reg_adv, "Advanced Economies")

# 3. Developing Economies
reg_dev = reg_df[reg_df['Economy_Type'] == 'Developing']
beta_dev = estimate_beta(reg_dev, "Developing Economies")

print("="*50)