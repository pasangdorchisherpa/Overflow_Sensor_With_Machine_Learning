## training.py
import numpy as np
import pandas as pd
from preprocessing import crop_data, normalize_darkness
from graphs import graph_weight_time, graph_16PT_time, graph_PT_total_time
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

## Simple dataset manipulation

## -------------------------------------------------------------- ##
'''
## We are putting the data of csv into a dataframe
df = pd.read_csv(r"C:\Games\Project\datalogger\data\cola_pour_02_2026-12-17_14-25-10.csv") 

## Just selecting needed files
sensor_cols = [f"PT{i}" for i in range(1,17)]
selected_cols = ["PC_Elapsed_s", "Weight_g"] + sensor_cols

data = df[selected_cols].copy()
print(data.head())

## Converting Seconds to MilliSeconds
data = data.rename(columns={"PC_Elapsed_s": "PC_Elapsed_ms"})
data["PC_Elapsed_ms"] *= 1000

## Adding PT_Total
data["PT_Total"] = data[sensor_cols].sum(axis=1)
print(data.head())

original_data = data.copy()
data = crop_data(data, end_time_s=16)
'''
## -------------------------------------------------------------- ##

## LinearRegression Model

## -------------------------------------------------------------- ##
sensor_cols = [f"PT{i}" for i in range(1,17)]

pour04 = pd.read_csv(r"C:\Games\Project\datalogger\data\cola_pour_04_2026-12-17_14-33-07.csv")
pour02 = pd.read_csv(r"C:\Games\Project\datalogger\data\cola_pour_02_2026-12-17_14-25-10.csv")

cup_weight = 331

cal_height = np.array([8.5, 10, 12.5, 14, 15.5, 19, 22])
cal_weight = np.array([373, 390, 430, 465, 520, 660, 791]) - cup_weight

coeff = np.polyfit(cal_weight, cal_height, 2)

def prepare_data(data):
    data = data.copy()

    liquid_weight = data["Weight_g"] - cup_weight
    data["Label_Height_cm"] = np.polyval(coeff, liquid_weight)

    data["Dark_Count"] = (data[sensor_cols] < 2048).sum(axis=1)
    data["Baseline_Height_cm"] = 7.5 + data["Dark_Count"]

    return data

pour04 = prepare_data(pour04)
pour02 = prepare_data(pour02)


## Crop test dataset
test = pour02[pour02["PC_Elapsed_s"] <= 11.5].copy()

## Inputs and labels
'''
X_train = pour04[sensor_cols] / 4095
y_train = pour04["Label_Height_cm"]
X_test = test[sensor_cols] / 4095
'''
## Changing how we read data's raw values to now its how dark it is in comparison (so raw value of 600 = dark)
X_train = normalize_darkness(pour04, sensor_cols)
y_train = pour04["Label_Height_cm"]
X_test = normalize_darkness(test, sensor_cols)


## Train
model = LinearRegression()
model.fit(X_train, y_train)

## Predict
test["Prediction"] = model.predict(X_test)

## Compare identitical rows
valid = test["Label_Height_cm"] > 7.5

linear_error = mean_absolute_error(
    test.loc[valid, "Label_Height_cm"],
    test.loc[valid, "Prediction"]
)

baseline_error = mean_absolute_error(
    test.loc[valid, "Label_Height_cm"],
    test.loc[valid, "Baseline_Height_cm"]
)

print("Linear Regression MAE:", linear_error)
print("Baseline MAE:", baseline_error)

## Remove this to see each sensor coefficients for Linear Regression
'''
print("\nSensor coefficients:")
for sensor, weight in zip(sensor_cols, model.coef_):
    print(sensor, round(weight, 4))
'''

## -------------------------------------------------------------- ##

## -------------------------------------------------------------- ##

## Random Forrest

## -------------------------------------------------------------- ##

from sklearn.ensemble import RandomForestRegressor

forest_model = RandomForestRegressor(
    n_estimators= 100, ## How many tree decision's in total to average?
    random_state=0 ## Basically like seeding in minecraft but this keeps it to one seed only
)

## Train on Pour04
forest_model.fit(X_train, y_train)

## Predict on Pour02
test["Forest_Prediction"] = forest_model.predict(X_test)

## Value Comparisons
valid = test["Label_Height_cm"] > 7.5

forest_error = mean_absolute_error(
    test.loc[valid, "Label_Height_cm"],
    test.loc[valid, "Forest_Prediction"]
)

print(f"Baseline MAE: {baseline_error:.3f} cm")
print(f"Linear MAE: {linear_error:.3f} cm")
print(f"Forest MAE: {forest_error:.3f} cm")

importance = pd.Series(
    forest_model.feature_importances_,
    index=sensor_cols
)

importance = importance.sort_values(ascending=False)

print(importance)

## -------------------------------------------------------------- ##

## -------------------------------------------------------------- ##

## MLP NN

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.utils import shuffle
from preprocessing import standardize_inputs
from graphs import graph_training_loss

X_train = normalize_darkness(pour04, sensor_cols)
X_test = normalize_darkness(test, sensor_cols)

## Standardize darkness inputs for MLP
X_train_mlp, X_test_mlp, train_mean, train_std = (standardize_inputs(X_train, X_test))

## Scale height labels
y_train_mlp = y_train / 22.5

## Shuffle inputs and labels together
X_train_mlp, y_train_mlp = shuffle(
    X_train_mlp,
    y_train_mlp,
    random_state=0
)

## Seeding for reproducing this same model
tf.keras.utils.set_random_seed(0)

mlp_model = Sequential([
    Input(shape=(16,)),
    Dense(16, activation="relu"),
    Dense(8, activation="relu"),
    Dense(1)
])

## ADAM updates weights and biases during training
## Learning rate controls the size of optimization updates
mlp_model.compile(optimizer=Adam(learning_rate=0.001), loss="mse") 
mlp_model.summary()

## Training our NN 
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=30,
    restore_best_weights=True
)

history = mlp_model.fit(
    X_train_mlp,
    y_train_mlp,

    epochs=800,
    batch_size=32, 

    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1
)

## Prediction
mlp_prediction = mlp_model.predict(X_test_mlp, verbose=0)

## Convert predictions back to centimetres
test["MLP_Prediction"] = (mlp_prediction.flatten() * 22.5)

## Evaluation 
valid = test["Label_Height_cm"] > 7.5

mlp_error = mean_absolute_error(
    test.loc[valid, "Label_Height_cm"],
    test.loc[valid, "MLP_Prediction"]
)

print("\n--- MODEL COMPARISON ---")

print(f"Baseline MAE: {baseline_error:.3f} cm")
print(f"Linear MAE:   {linear_error:.3f} cm")
print(f"Forest MAE:   {forest_error:.3f} cm")
print(f"MLP MAE:      {mlp_error:.3f} cm")

graph_training_loss(history)
mlp_model.save("liquid_height_model.keras")

from export_model import export_model

mlp_model.save("liquid_height_model.keras")

export_model(
    mlp_model,
    train_mean,
    train_std
)
