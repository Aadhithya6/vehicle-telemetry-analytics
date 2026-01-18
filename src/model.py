import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def train_model(df):
    features = [
        "ambient_temp_k",
        "engine_temp_k",
        "engine_rpm",
        "engine_load_nm",
        "wear_index",
        "temp_diff",
        "rpm_load_interaction",
        "wear_ratio"
    ]

    X = df[features]
    y = df["maintenance_required"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42,
    class_weight="balanced"
    )

    model.fit(X_train, y_train)

    joblib.dump(model, "models/random_forest_model.pkl")

    return model, X_test, y_test
