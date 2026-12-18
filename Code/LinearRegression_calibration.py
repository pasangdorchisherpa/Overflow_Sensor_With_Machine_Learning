## For LinearRegression

## -------------------------------------------------------------- ##

import numpy as np
import matplotlib.pyplot as plt

height_cm = np.array([8.5, 10.0, 12.5, 14.0, 15.5, 19.0, 22, 22.5])
scale_weight_g = np.array([373, 390, 430, 465, 520, 660, 770, 791])

glass_weight = 331
liquid_weight_g = scale_weight_g - glass_weight

linear_model = np.polyfit(liquid_weight_g, height_cm, 1)
quadratic_model = np.polyfit(liquid_weight_g, height_cm, 2)

x = np.linspace(
    liquid_weight_g.min(),
    liquid_weight_g.max(),
    200
)

linear_curve = np.polyval(linear_model, x)
quadratic_curve = np.polyval(quadratic_model, x)

plt.scatter(
    liquid_weight_g,
    height_cm,
    label = "Actual Measurements",
    s = 60
)

plt.plot(
    x,
    linear_curve,
    label= "Linear Fit (Degree 1)"
)

plt.plot(
    x,
    quadratic_curve,
    label = "Quadratic fit (Degree 2)"
)

plt.xlabel("Liquid Weight (g)")
plt.ylabel("Liquid Heigh (cm)")
plt.title("Liquid Weight vs Height Calibration")

plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# Print model coefficients
print("Linear coefficients:", linear_model)
print("Quadratic coefficients:", quadratic_model)

# Example prediction
test_weight = 500

linear_height = np.polyval(linear_model, test_weight)
quadratic_height = np.polyval(quadratic_model, test_weight)

print(f"At {test_weight}g liquid:")
print(f"Linear height: {linear_height:.2f} cm")
print(f"Quadratic height: {quadratic_height:.2f} cm")

## -------------------------------------------------------------- ##