import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import argparse
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway
import os
# os.append("/home/shobhit/Projects/Academic-stress-Levels/src/models")



def main(data_path, model_path="model/models.joblib", pushgateway=None):
    df = pd.read_csv(data_path)
    print("dataset shape: ", df.shape)

    target = "anxiety_level"
    x = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.18, random_state=42)

    model = RandomForestRegressor(n_estimators=100, random_state=23)
    model.fit(X_train,y_train)

    preds = model.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    print(f"mse: {mse:.2f}, r2: {r2:.2f}")

    joblib.dump(model, model_path)
    print(f"model saved to {model_path}")

    if pushgateway:
        registry = CollectorRegistry()
        mse_gauge = Gauge('Training_mse', 'training_mse', registry=registry)
        r2_gauge = Gauge('Training_r2', 'training_r2', registry=registry)
        mse_gauge.set(mse)
        r2_gauge.set(r2)
        push_to_gateway(pushgateway, job="Academic_stress_training", registry=registry)
        print(f"metrics pushed to {pushgateway}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--model", type=str, default="/home/shobhit/Projects/Academic-stress-Levels/src/models/model.joblib")
    parser.add_argument("--pushgateway", type=str, default=None)
    args=parser.parse_args()
    main(args.data, args.model, args.pushgateway)
