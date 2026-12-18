# preprocessing.py
import pandas as pd
import numpy as np

def crop_data(data, end_time_s, time_col="PC_Elapsed_ms"):
    
    end_time_ms = end_time_s * 1000

    cropped_data = data[
        data[time_col] <= end_time_ms
    ].copy()

    cropped_data = cropped_data.reset_index(drop=True)

    print(f"Original samples: {len(data)}")
    print(f"Cropped samples: {len(cropped_data)}")
    print(f"Removed samples: {len(data) - len(cropped_data)}")

    return cropped_data


def normalize_darkness(data, sensor_cols):

    pt = data[sensor_cols].copy()

    darkness = np.clip(
        (4095 - pt) / 2595,
        0,
        1
    )

    return darkness


def standardize_inputs(X_train, X_test):

    train_mean = X_train.mean(axis=0)

    train_std = X_train.std(axis=0, ddof=0)

    # Prevent very small standard deviations
    train_std = np.maximum(train_std, 0.05)

    # Use training statistics for both datasets
    X_train_std = (X_train - train_mean) / train_std

    X_test_std = (X_test - train_mean) / train_std

    return X_train_std, X_test_std, train_mean, train_std