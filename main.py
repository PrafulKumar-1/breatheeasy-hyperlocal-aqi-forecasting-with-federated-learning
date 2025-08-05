import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from tensorflow import keras
from tensorflow.keras import layers
import requests
from datetime import datetime, timedelta

# --- Synthetic Data Generation ---
def generate_synthetic_data(num_samples=100):
    np.random.seed(42)
    data = {
        'timestamp': [datetime.now() - timedelta(days=i) for i in range(num_samples)],
        'PM2.5': np.random.uniform(5, 50, num_samples),
        'PM10': np.random.uniform(10, 100, num_samples),
        'O3': np.random.uniform(10, 60, num_samples),
        'NO2': np.random.uniform(5, 40, num_samples),
        'temperature': np.random.uniform(10, 30, num_samples),
        'humidity': np.random.uniform(40, 90, num_samples),
        'wind_speed': np.random.uniform(0, 15, num_samples),
        'AQI': np.random.randint(20, 150, num_samples)  # Synthetic AQI
    }
    return pd.DataFrame(data)

# --- Federated Learning Simulation ---
def create_model(input_shape):
    model = keras.Sequential([
        layers.Dense(64, activation='relu', input_shape=input_shape),
        layers.Dense(32, activation='relu'),
        layers.Dense(1)  # Regression output
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

def federated_learning(dataframes, epochs=5, batch_size=32):
    num_clients = len(dataframes)
    models = [create_model((dataframes[0].shape[1] - 1,)) for _ in range(num_clients)] # -1 to exclude timestamp
    scalers = [MinMaxScaler() for _ in range(num_clients)]

    # Data Preprocessing for each client
    preprocessed_data = []
    for i, df in enumerate(dataframes):
        df = df.set_index('timestamp')
        df = df.dropna()

        X = df.drop('AQI', axis=1)
        y = df['AQI']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        X_train = scalers[i].fit_transform(X_train)
        X_test = scalers[i].transform(X_test)

        preprocessed_data.append(((X_train, y_train), (X_test, y_test)))

    # Federated Training Loop
    for epoch in range(epochs):
        print(f"Epoch {epoch+1}/{epochs}")
        for i in range(num_clients):
            (X_train, y_train), (X_test, y_test) = preprocessed_data[i]
            models[i].fit(X_train, y_train, epochs=1, batch_size=batch_size, verbose=0)

        # Model Averaging (Simple averaging of weights)
        weights = [model.get_weights() for model in models]
        new_weights = list()
        for weights_list_tuple in zip(*weights):
            new_weights.append(
                np.array([np.array(w).mean(axis=0) for w in zip(*weights_list_tuple)])
            )
        for model in models:
            model.set_weights(new_weights)

    # Evaluate the models (optional)
    for i in range(num_clients):
        (X_train, y_train), (X_test, y_test) = preprocessed_data[i]
        _, mae = models[i].evaluate(X_test, y_test, verbose=0)
        print(f"Client {i+1} MAE: {mae}")

    return models

# --- Main Execution ---
if __name__ == "__main__":
    # Simulate multiple clients with slightly different data
    num_clients = 3
    dataframes = [generate_synthetic_data() for _ in range(num_clients)]

    # Simulate some data variation between clients
    for i in range(num_clients):
        dataframes[i]['PM2.5'] = dataframes[i]['PM2.5'] + np.random.normal(0, 2, len(dataframes[i]))
        dataframes[i]['temperature'] = dataframes[i]['temperature'] + np.random.normal(0, 1, len(dataframes[i]))

    # Perform federated learning
    trained_models = federated_learning(dataframes)

    print("Federated learning completed.")