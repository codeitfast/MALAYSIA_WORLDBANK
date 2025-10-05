import xml.etree.ElementTree as ET
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple
from scipy import stats
import itertools

def parse_world_bank_xml(file_path: str) -> pd.DataFrame:
    """
    Parses a World Bank XML data file and returns a pandas DataFrame.

    Args:
        file_path: The path to the XML file.

    Returns:
        A pandas DataFrame containing the extracted data.
    """
    try:
        tree = ET.parse(file_path)
        root = tree.getroot()
        data_records = []

        for record in root.findall('.//record'):
            data = {}
            for field in record.findall('field'):
                name = field.attrib.get('name')
                value = field.text
                if name:
                    data[name] = value
            data_records.append(data)

        df = pd.DataFrame(data_records)
        return df
    except (FileNotFoundError, ET.ParseError) as e:
        print(f"Error processing file {file_path}: {e}")
        return pd.DataFrame()

def detect_significant_events(df: pd.DataFrame, threshold: float = 2.0) -> Dict[int, List[str]]:
    """
    Automatically detects significant events based on statistical anomalies in the data.
    
    Args:
        df: DataFrame with economic indicators
        threshold: Number of standard deviations to consider as significant
    
    Returns:
        Dictionary mapping years to lists of affected indicators
    """
    events = {}
    for column in df.columns:
        # Calculate rolling mean and standard deviation
        rolling_mean = df[column].rolling(window=5, center=True).mean()
        rolling_std = df[column].rolling(window=5, center=True).std()
        
        # Detect significant deviations
        z_scores = abs((df[column] - rolling_mean) / rolling_std)
        significant_years = df.index[z_scores > threshold].tolist()
        
        for year in significant_years:
            if year not in events:
                events[year] = []
            events[year].append(f"{column}: {df[column][year]:.2f}")
    
    # Filter out years with isolated events
    return {k: v for k, v in events.items() if len(v) >= 2}

def compare_countries(country_dfs: Dict[str, pd.DataFrame], indicators: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compares economic indicators across multiple countries.
    
    Args:
        country_dfs: Dictionary mapping country names to their DataFrames
        indicators: List of indicators to compare
    
    Returns:
        Tuple of (correlation_df, similarity_df)
    """
    # Create multi-country correlation matrix
    country_correlations = {}
    for c1, c2 in itertools.combinations(country_dfs.keys(), 2):
        df1 = country_dfs[c1]
        df2 = country_dfs[c2]
        
        # Find common years
        common_years = sorted(set(df1.index) & set(df2.index))
        if not common_years:
            continue
            
        correlations = []
        for indicator in indicators:
            if indicator in df1.columns and indicator in df2.columns:
                corr = stats.pearsonr(
                    df1.loc[common_years, indicator],
                    df2.loc[common_years, indicator]
                )[0]
                correlations.append(corr)
        
        if correlations:
            country_correlations[f"{c1} vs {c2}"] = np.mean(correlations)
    
    return pd.DataFrame.from_dict(country_correlations, orient='index', columns=['Average Correlation'])

def find_optimal_indicators(df: pd.DataFrame, min_correlation: float = 0.7) -> List[Tuple[str, str, float]]:
    """
    Finds pairs of indicators with strong correlations.

    Args:
        df: DataFrame with the economic indicators
        min_correlation: Minimum absolute correlation value to consider

    Returns:
        List of tuples containing (indicator1, indicator2, correlation)
    """
    correlations = []
    indicators = df.columns.tolist()
    
    for ind1, ind2 in itertools.combinations(indicators, 2):
        # Remove rows where either indicator has NaN values
        valid_data = df[[ind1, ind2]].dropna()
        if len(valid_data) > 5:  # Require at least 5 data points
            correlation = stats.pearsonr(valid_data[ind1], valid_data[ind2])[0]
            if abs(correlation) >= min_correlation:
                correlations.append((ind1, ind2, correlation))
    
    return sorted(correlations, key=lambda x: abs(x[2]), reverse=True)

def calculate_rolling_correlations(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """
    Calculates rolling correlations between all pairs of indicators.

    Args:
        df: DataFrame with the economic indicators
        window: Size of the rolling window in years

    Returns:
        DataFrame with rolling correlations
    """
    indicators = df.columns.tolist()
    rolling_corrs = {}
    
    for ind1, ind2 in itertools.combinations(indicators, 2):
        # Calculate rolling correlation
        rolling_corr = df[ind1].rolling(window=window).corr(df[ind2])
        rolling_corrs[f'{ind1} vs {ind2}'] = rolling_corr
    
    return pd.DataFrame(rolling_corrs, index=df.index)

def analyze_economy(df: pd.DataFrame, country_name: str, indicators: List[str], save_path: str = None, start_year: int = None, end_year: int = None, comparison_dfs: Dict[str, pd.DataFrame] = None):
    """
    Analyzes and visualizes economic data for a specific country.

    Args:
        df: DataFrame containing the full dataset.
        country_name: The name of the country to analyze.
        indicators: A list of economic indicators to focus on.
        significant_years: A dictionary of years to highlight with event labels.
    """
    if df.empty or 'Country or Area' not in df.columns:
        print("DataFrame is empty or missing required columns.")
        return

    # 1. Filter data for the specified country and clean it
    country_df = df[df['Country or Area'] == country_name].copy()
    country_df['Year'] = pd.to_numeric(country_df['Year'], errors='coerce')
    country_df['Value'] = pd.to_numeric(country_df['Value'], errors='coerce')
    country_df.dropna(subset=['Year', 'Value'], inplace=True)
    country_df['Year'] = country_df['Year'].astype(int)
    
    # Filter by year range if specified
    if start_year and end_year:
        country_df = country_df[(country_df['Year'] >= start_year) & (country_df['Year'] <= end_year)]
    else:
        # Default to last 30 years if no range specified
        latest_year = country_df['Year'].max()
        country_df = country_df[country_df['Year'] >= latest_year - 30]

    # 2. Filter for the selected indicators
    analysis_df = country_df[country_df['Item'].isin(indicators)]
    if analysis_df.empty:
        print(f"No data found for the specified indicators in {country_name}.")
        return

    # 3. Pivot the data for correlation analysis and plotting
    pivot_df = analysis_df.pivot_table(index='Year', columns='Item', values='Value')
    
    # Forward-fill missing values to create continuous lines for plotting
    pivot_df.ffill(inplace=True)
    pivot_df.bfill(inplace=True)


    # 4. Calculate and display correlations
    print(f"--- Correlation Analysis for {country_name}'s Key Economic Indicators ---")
    
    # Calculate standard correlation matrix
    correlation_matrix = pivot_df.corr()
    print("\nStandard Correlation Matrix:")
    print(correlation_matrix)
    
    # Find strongly correlated indicators
    strong_correlations = find_optimal_indicators(pivot_df, min_correlation=0.7)
    if strong_correlations:
        print("\nStrongly Correlated Indicators:")
        for ind1, ind2, corr in strong_correlations:
            print(f"{ind1} vs {ind2}: {corr:.3f}")
    
    # Calculate rolling correlations
    rolling_corrs = calculate_rolling_correlations(pivot_df, window=5)
    
    print("\nSignificance: A value close to 1.0 means a strong positive correlation (both indicators move in the same direction). A value close to -1.0 means a strong negative correlation (they move in opposite directions).\n")

    # 5. Plot the data
    # 5. Create subplots for indicators, correlations, and comparisons
    plt.style.use('seaborn-v0_8-whitegrid')
    num_indicators = len(indicators)
    
    # Adjust figure size based on whether we have comparison data
    additional_plots = 2 if comparison_dfs else 0
    fig = plt.figure(figsize=(20, 4 * (num_indicators + 2 + additional_plots)))
    
    # Create a grid of subplots
    gs = plt.GridSpec(num_indicators + 2, 2, figure=fig)
    
    # Indicator plots on the left
    axes = []
    for i in range(num_indicators):
        ax = fig.add_subplot(gs[i, 0])
        axes.append(ax)
    
    # Correlation heatmap on the right top
    ax_heatmap = fig.add_subplot(gs[0:num_indicators//2, 1])
    
    # Rolling correlations plot on the right bottom
    ax_rolling = fig.add_subplot(gs[num_indicators//2:, 1])
    # Ensure axes is always indexable (handles the single-indicator case)
    axes = np.atleast_1d(axes)
    fig.suptitle(f'Key Economic Indicators for {country_name} (Last 30 Years)', fontsize=20, y=1.02)

    colors = plt.cm.viridis(np.linspace(0, 1, num_indicators))

    for i, indicator in enumerate(indicators):
        if indicator in pivot_df.columns:
            ax = axes[i]
            pivot_df[indicator].plot(ax=ax, color=colors[i], linewidth=2.5)
            ax.set_ylabel(indicator.replace('(', '\n('), fontsize=10)
            ax.set_title(indicator, fontsize=12)
            ax.tick_params(axis='x', rotation=45)

            # Highlight significant events
            for year, event in significant_years.items():
                if pivot_df.index.min() <= year <= pivot_df.index.max():
                    ax.axvline(x=year, color='red', linestyle='--', alpha=0.7)
                    ax.text(year + 0.5, ax.get_ylim()[0], event, rotation=90, verticalalignment='bottom', color='red', alpha=0.8)
    
    # Plot correlation heatmap
    sns.heatmap(correlation_matrix, 
                ax=ax_heatmap,
                cmap='RdYlBu_r',
                center=0,
                annot=True,
                fmt='.2f',
                square=True)
    ax_heatmap.set_title('Correlation Heatmap')
    
    # Plot rolling correlations
    for column in rolling_corrs.columns:
        rolling_corrs[column].plot(ax=ax_rolling, label=column, alpha=0.7)
    ax_rolling.set_title('Rolling Correlations (5-year window)')
    ax_rolling.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax_rolling.set_xlabel('Year')
    ax_rolling.set_ylabel('Correlation Coefficient')
    ax_rolling.grid(True)

    plt.xlabel('Year', fontsize=12)
    plt.tight_layout()

    # Save the figure if a save path was provided
    if save_path:
        try:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved figure to {save_path}")
        except Exception as e:
            print(f"Failed to save figure to {save_path}: {e}")

    plt.show()

if __name__ == '__main__':
    # --- Configuration ---
    # File containing data for Malaysia
    MALAYSIA_XML_FILE = 'API_MYS_DS2_en_xml_v2_1023730.xml'

    # Extended list of indicators to analyze
    INDICATORS_TO_ANALYZE = [
        'GDP growth (annual %)',
        'Foreign direct investment, net inflows (BoP, current US$)',
        'Exports of goods and services (% of GDP)',
        'Manufacturing, value added (% of GDP)',
        'Inflation, consumer prices (annual %)',
        'Trade (% of GDP)',
        'Industry (including construction), value added (% of GDP)',
        'Services, value added (% of GDP)',
        'Gross savings (% of GDP)',
        'Labor force participation rate, total (% of total population ages 15+)'
    ]

    # Years of known major global/regional economic events to highlight on the graphs
    # This helps connect data shifts to real-world events.
    SIGNIFICANT_EVENTS = {
        1997: 'Asian Financial Crisis',
        2008: 'Global Financial Crisis',
        2020: 'COVID-19 Pandemic'
    }

    # --- Execution ---
    print("Starting economic analysis for Malaysia...")
    malaysia_data = parse_world_bank_xml(MALAYSIA_XML_FILE)
    
    if not malaysia_data.empty:
        # Where to write the saved image
        SAVE_IMAGE = 'Malaysia_indicators.png'
        
        # Analyze data from 1990 to 2022 (or the latest available year)
        analyze_economy(
            malaysia_data, 
            'Malaysia', 
            INDICATORS_TO_ANALYZE, 
            SIGNIFICANT_EVENTS, 
            save_path=SAVE_IMAGE,
            start_year=1990,
            end_year=2022
        )
        print("\nAnalysis complete. The enhanced analysis includes:")
        print("1. Standard correlation matrix")
        print("2. Automatically identified strong correlations")
        print("3. Rolling correlations over time")
        print("4. Correlation heatmap visualization")
        print("\nCheck the console for detailed results and the saved image file.")
    else:
        print("Could not perform analysis due to an error reading the data file.")
