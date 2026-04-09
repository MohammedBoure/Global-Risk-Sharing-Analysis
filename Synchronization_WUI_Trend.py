import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

print("1. Loading and Preparing Data...")

# ==========================================
# DATA PREPARATION (Creates master_panel)
# ==========================================
# Define file paths
GDP_FILE = 'API_NY.GDP.MKTP.KD_DS2_en_csv_v2_213435/API_NY.GDP.MKTP.KD_DS2_en_csv_v2_213435.csv'
META_FILE = 'API_NY.GDP.MKTP.KD_DS2_en_csv_v2_213435/Metadata_Country_API_NY.GDP.MKTP.KD_DS2_en_csv_v2_213435.csv'
CONS_FILE = 'API_NE.CON.TOTL.KD_DS2_en_csv_v2_14052/API_NE.CON.TOTL.KD_DS2_en_csv_v2_14052.csv'
WUI_FILE = 'WUI_Data(T3).csv'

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
wb_panel = pd.merge(panel_gdp, panel_cons, on=['Country Name', 'Country Code', 'Year'], how='outer')

# Classify Economies
df_meta = df_meta[['Country Code', 'IncomeGroup']].dropna()
df_meta['Economy_Type'] = np.where(df_meta['IncomeGroup'].str.contains('High income'), 'Advanced', 'Developing')
wb_panel = pd.merge(wb_panel, df_meta[['Country Code', 'Economy_Type']], on='Country Code', how='left')

# Process WUI
df_wui_raw = pd.read_csv(WUI_FILE)
df_wui_raw['Year_Int'] = df_wui_raw['year'].str[:4].astype(int)
wui_long = pd.melt(df_wui_raw, id_vars=['year', 'Year_Int'], var_name='Country Code', value_name='WUI')
wui_annual = wui_long.groupby(['Country Code', 'Year_Int'])['WUI'].mean().reset_index()
wui_annual.rename(columns={'Year_Int': 'Year'}, inplace=True)

# Final Merge into master_panel
master_panel = pd.merge(wb_panel, wui_annual, on=['Country Code', 'Year'], how='inner')
master_panel = master_panel.sort_values(by=['Country Code', 'Year']).reset_index(drop=True)
master_panel.dropna(subset=['Real_GDP', 'Real_Consumption', 'WUI'], how='all', inplace=True)

print("Data Preparation Complete!")


# ==========================================
# QUESTION 1: GDP Synchronization
# ==========================================
print("\n2. Computing Question 1 (GDP Growth)...")

master_panel['Log_GDP'] = np.log(master_panel['Real_GDP'])
master_panel = master_panel.sort_values(['Country Code', 'Year'])
master_panel['GDP_Growth'] = master_panel.groupby('Country Code')['Log_GDP'].diff()

world_growth = master_panel.groupby('Year')['GDP_Growth'].mean().reset_index()
world_growth.rename(columns={'GDP_Growth': 'World_GDP_Growth'}, inplace=True)
master_panel = pd.merge(master_panel, world_growth, on='Year', how='left')

master_panel['Synchronization_GDP'] = -np.abs(master_panel['GDP_Growth'] - master_panel['World_GDP_Growth'])

analysis_gdp = master_panel.dropna(subset=['Synchronization_GDP', 'Economy_Type']).copy()
sync_trend = analysis_gdp.groupby(['Year', 'Economy_Type'])['Synchronization_GDP'].mean().unstack()

plt.figure(figsize=(12, 6))
plt.plot(sync_trend.index, sync_trend['Advanced'], label='Advanced Economies', linewidth=2.5, color='blue')
plt.plot(sync_trend.index, sync_trend['Developing'], label='Developing Economies', linewidth=2.5, color='orange')
plt.axvspan(2020, 2021, color='red', alpha=0.2, label='COVID-19 Shock')
plt.title('Business Cycle Synchronization (Based on GDP Growth)', fontsize=14, fontweight='bold')
plt.xlabel('Year', fontsize=12)
plt.ylabel('Synchronization Measure', fontsize=12)
plt.axhline(0, color='black', linewidth=1, linestyle='--')
plt.legend(loc='lower left')
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('Synchronization_GDP_Trend.png')
print("-> Saved 'Synchronization_GDP_Trend.png'")


# ==========================================
# QUESTION 2: WUI (Uncertainty) Synchronization
# ==========================================
print("\n3. Computing Question 2 (World Uncertainty Index)...")

world_wui = master_panel.groupby('Year')['WUI'].mean().reset_index()
world_wui.rename(columns={'WUI': 'World_WUI'}, inplace=True)
master_panel = pd.merge(master_panel, world_wui, on='Year', how='left')

master_panel['Synchronization_WUI'] = -np.abs(master_panel['WUI'] - master_panel['World_WUI'])

analysis_wui = master_panel.dropna(subset=['Synchronization_WUI', 'Economy_Type']).copy()
wui_sync_trend = analysis_wui.groupby(['Year', 'Economy_Type'])['Synchronization_WUI'].mean().unstack()

plt.figure(figsize=(12, 6))
plt.plot(wui_sync_trend.index, wui_sync_trend['Advanced'], label='Advanced Economies', linewidth=2.5, color='purple')
plt.plot(wui_sync_trend.index, wui_sync_trend['Developing'], label='Developing Economies', linewidth=2.5, color='green')
plt.axvspan(2020, 2021, color='red', alpha=0.2, label='COVID-19 Shock')
plt.title('Business Cycle Synchronization (Based on WUI)', fontsize=14, fontweight='bold')
plt.xlabel('Year', fontsize=12)
plt.ylabel('Synchronization Measure', fontsize=12)
plt.axhline(0, color='black', linewidth=1, linestyle='--')
plt.legend(loc='lower left')
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('Synchronization_WUI_Trend.png')
print("-> Saved 'Synchronization_WUI_Trend.png'")
print("\nAll done! Check your folder for both images.")