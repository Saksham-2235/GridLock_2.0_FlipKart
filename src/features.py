import pandas as pd
import numpy as np
import pygeohash as pgh

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Feature engineering pipeline for traffic and spatial data.
    Transforms raw geohashes, timestamps, and categorical variables 
    into model-ready numerical representations.
    """
    # we here create a deep copy to prevent mutating the original dataframe which passes through the pipeline
    df = df.copy()
    
    # 1. SPATIAL DECODING: Extracting the  Precise Coordinates
    # Geohashes represent the hierarchical spatial regions. To help tree-based models 
    # or neural networks map exact geographic distributions, we here decode the hashes 
    # back into continuous Latitude and Longitude coordinate pairs.
    df['latitude'] = df['geohash'].apply(
        lambda x: pgh.decode(x)[0] if pd.notnull(x) and x != 'Missing' else np.nan
    )
    df['longitude'] = df['geohash'].apply(
        lambda x: pgh.decode(x)[1] if pd.notnull(x) and x != 'Missing' else np.nan
    )
    
    # 2. TEMPORAL ENCODING: Capturing Cyclical Time Patterns
    # Step A is to Parse raw 'HH:MM' string timestamps into standalone integer components.
    # We are defaulting the missing values to 0 which ensures the pipeline does not crash on nulls.
    df['hour'] = df['timestamp'].apply(lambda x: int(str(x).split(':')[0]) if pd.notnull(x) else 0)
    df['minute'] = df['timestamp'].apply(lambda x: int(str(x).split(':')[1]) if pd.notnull(x) else 0)
    
    # Step B is to Apply Sine/Cosine transformations to preserve temporal continuity.
    # The standard integers fail to capture that Hour 23 (11 PM) is adjacent to Hour 0 (12 AM).
    # Projecting time onto a 2D circular space ensures the model recognizes that 
    # late night and early morning are seamlessly connected.
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24.0)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24.0)
    
    df['minute_sin'] = np.sin(2 * np.pi * df['minute'] / 60.0)
    df['minute_cos'] = np.cos(2 * np.pi * df['minute'] / 60.0)
    
    # 3. CATEGORICAL STANDARDIZATION & CLEAN-UP
    # We convert binary business rules into standard ML-friendly Boolean flags (0 and 1)
    df['LargeVehicles'] = df['LargeVehicles'].map({'Not Allowed': 0, 'Allowed': 1})
    df['Landmarks'] = df['Landmarks'].map({'No': 0, 'Yes': 1})
    
    # Standardize textual categorical features by explicitly handling the missing records.
    # Converting to strings and filling NaNs prevents downstream data-type mismatches during 
    # encoding (e.g., Target Encoding or One-Hot Encoding).
    for col in ['RoadType', 'Weather']:
        df[col] = df[col].astype(str).fillna('Missing')
        
    # 4. FINAL CLEANUP
    # Drop the raw timestamp since it has been completely decomposed into 
    # cyclical sin/cos features. This eliminates redundant data columns.
    df = df.drop(columns=['timestamp'])
    
    return df