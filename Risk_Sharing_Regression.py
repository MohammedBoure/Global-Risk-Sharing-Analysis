import pandas as pd
import numpy as np

print("1. Loading and Preparing Data for Regression...")

# ==========================================
# 1. DATA PREPARATION
# ==========================================
# Define file paths
GDP_FILE = 'API_NY.GDP.MKTP.KD_DS2_en_csv_v2_213435/API_NY.GDP.MKTP.KD_DS2_en_csv_v2_213435.csv'
META_FILE = 'API_NY.GDP.MKTP.KD_DS2_en_csv_v2_213435/Metadata_Country_API_NY.GDP.MKTP.KD_DS2_en_csv_v2_213435.csv'
CONS_FILE = 'API_NE.CON.TOTL.KD_DS2_en_csv_v2_14052/API_NE.CON.TOTL.KD_DS2_en_csv_v2_14052.csv'

# Load files
df_gdp = pd.read_csv(GDP_FILE, skiprows=4)
df_cons = pd.read_csv(CONS_FILE, skiprows=4)
df_meta = pd.read_csv(META_FILE)

# Reshape function
def reshape_to_panel(df, value_name):
    years = [str(y) for y in range(1960, 2025)]
    available_years = [y for y in years if y in df.columns]
    df_long = pd.melt(df, id_vars=['Country Name', 'Country Code'], value_vars=available_years, 
                      var_name='Year', value_name=value_name)
    df_long['Year'] = df_long['Year'].astype(int)
    return df_long

# Apply reshaping
panel_gdp = reshape_to_panel(df_gdp, 'Real_GDP')
panel_cons = reshape_to_panel(df_cons, 'Real_Consumption')

# Merge World Bank data
master_panel = pd.merge(panel_gdp, panel_cons, on=['Country Name', 'Country Code', 'Year'], how='outer')

# Classify Economies
df_meta = df_meta[['Country Code', 'IncomeGroup']].dropna()
df_meta['Economy_Type'] = np.where(df_meta['IncomeGroup'].str.contains('High income'), 'Advanced', 'Developing')
master_panel = pd.merge(master_panel, df_meta[['Country Code', 'Economy_Type']], on='Country Code', how='left')

# Drop rows with no GDP or Consumption data
master_panel.dropna(subset=['Real_GDP', 'Real_Consumption'], how='any', inplace=True)
master_panel = master_panel.sort_values(by=['Country Code', 'Year']).reset_index(drop=True)

print("Data Preparation Complete!")


# ==========================================
# QUESTION 3: Risk-Sharing Regression
# ==========================================
print("\n2. Computing Question 3 (Risk-Sharing Panel Regression)...")

try:
    from linearmodels.panel import PanelOLS
    import statsmodels.api as sm
except ImportError:
    print("\nERROR: Missing libraries.")
    print("Please open your terminal and run: pip install linearmodels statsmodels")
    import sys
    sys.exit()

# Step 1: Calculate Delta Log (C+G) and Delta Log GDP
# Log transformation
master_panel['Log_Consumption'] = np.log(master_panel['Real_Consumption'])
master_panel['Log_GDP'] = np.log(master_panel['Real_GDP'])

# Calculate differences (Delta)
master_panel['Delta_Log_Cons'] = master_panel.groupby('Country Code')['Log_Consumption'].diff()
master_panel['Delta_Log_GDP'] = master_panel.groupby('Country Code')['Log_GDP'].diff()

# Step 2: Prepare the Panel Data Structure
reg_df = master_panel.dropna(subset=['Delta_Log_Cons', 'Delta_Log_GDP']).copy()

# Set MultiIndex for Panel Data (Entity=Country, Time=Year)
reg_df = reg_df.set_index(['Country Code', 'Year'])

# Step 3: Estimate the Panel Data Model with Country Fixed Effects
# Dependent variable (Y) = Delta Log Consumption
Y = reg_df['Delta_Log_Cons']
# Independent variable (X) = Delta Log GDP
X = reg_df[['Delta_Log_GDP']]

# Add a constant (intercept)
X = sm.add_constant(X)

# Estimate Model (entity_effects=True means we are using Country Fixed Effects)
model = PanelOLS(Y, X, entity_effects=True)
results = model.fit(cov_type='robust')

print("\n===========================================================")
print("      REGRESSION RESULTS FOR THE WHOLE WORLD (Question 3)  ")
print("===========================================================")
print(results.summary)

# Extract beta_u (The coefficient for Delta_Log_GDP)
beta_u_world = results.params['Delta_Log_GDP']
print(f"\n=> The estimated Beta^u (amount of shock NOT smoothed) for the World is: {beta_u_world:.4f}")