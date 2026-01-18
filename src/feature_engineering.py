import pandas as pd

def create_features(df):
    df["temp_diff"] = df["engine_temp_k"] - df["ambient_temp_k"]
    df["rpm_load_interaction"] = df["engine_rpm"] * df["engine_load_nm"]
    df["wear_ratio"] = df["wear_index"] / df["wear_index"].max()
    return df
