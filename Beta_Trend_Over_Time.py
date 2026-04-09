import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore') # To keep the terminal output clean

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

# Drop NA and sort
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
# QUESTION 5: Rolling Regression for Beta^u
# ==========================================
print("\n2. Computing Rolling Regressions for Question 5 (This might take a few seconds)...")

def get_beta(df_subset):
    if len(df_subset) < 20: # Ensure we have enough data points
        return np.nan
    Y = df_subset['Delta_Log_Cons']
    X = df_subset[['Delta_Log_GDP']]
    X = sm.add_constant(X)
    try:
        mod = sm.OLS(Y, X) # Using standard OLS for the rolling window to avoid missing data crashes
        res = mod.fit()
        return res.params['Delta_Log_GDP']
    except:
        return np.nan

years = sorted(reg_df.index.get_level_values('Year').unique())
window = 7 # 7-year rolling window for smoother trends
results_time = []

for i in range(len(years) - window + 1):
    start_y = years[i]
    end_y = years[i + window - 1]
    
    # Slice the data for the current window
    window_data = reg_df.loc[pd.IndexSlice[:, start_y:end_y], :]
    
    beta_world_t = get_beta(window_data)
    beta_adv_t = get_beta(window_data[window_data['Economy_Type'] == 'Advanced'])
    beta_dev_t = get_beta(window_data[window_data['Economy_Type'] == 'Developing'])
    
    results_time.append({
        'Year': end_y, # Record the end year of the window
        'World': beta_world_t,
        'Advanced': beta_adv_t,
        'Developing': beta_dev_t
    })

df_trend = pd.DataFrame(results_time).set_index('Year')

# ==========================================
# 3. PLOTTING THE RESULTS
# ==========================================
print("\n3. Generating the plot...")

plt.figure(figsize=(12, 6))

plt.plot(df_trend.index, df_trend['Advanced'], label='Advanced Economies', linewidth=2.5, color='blue')
plt.plot(df_trend.index, df_trend['Developing'], label='Developing Economies', linewidth=2.5, color='orange')
plt.plot(df_trend.index, df_trend['World'], label='World Average', linewidth=2, color='black', linestyle=':')

# Highlight COVID-19 Period
plt.axvspan(2020, 2024, color='red', alpha=0.2, label='COVID-19 Period (2020+)')

plt.title('Unsmoothed Shocks (Beta^u) Over Time\n(Higher Beta = Worse Risk-Sharing)', fontsize=14, fontweight='bold')
plt.xlabel('Year', fontsize=12)
plt.ylabel('Beta^u Coefficient', fontsize=12)
plt.legend(loc='upper right')
plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig('Beta_Trend_Over_Time.png')
print("\nFinished! The plot has been saved as 'Beta_Trend_Over_Time.png'.")