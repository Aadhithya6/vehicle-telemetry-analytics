import pandas as pd

def preprocess_data(input_path, output_path):
    df = pd.read_csv(input_path)

    # Rename columns to vehicle telemetry format
    df = df.rename(columns={
        "UDI": "record_id",
        "Air temperature [K]": "ambient_temp_k",
        "Process temperature [K]": "engine_temp_k",
        "Rotational speed [rpm]": "engine_rpm",
        "Torque [Nm]": "engine_load_nm",
        "Tool wear [min]": "wear_index",
        "Machine failure": "maintenance_required"
    })

    # Create synthetic vehicle IDs
    df["vehicle_id"] = df["record_id"] % 100

    df.to_csv(output_path, index=False)
    return df
