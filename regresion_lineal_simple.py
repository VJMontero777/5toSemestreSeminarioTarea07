# =========================
# 1) IMPORTS
# =========================
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# =========================
# 2) DATOS FICTICIOS
# =========================
temperatura = np.array([15, 16, 18, 20, 21, 23, 25, 27, 30, 32], dtype=float)
ventas      = np.array([500, 520, 560, 580, 600, 640, 680, 700, 760, 800], dtype=float)

X = temperatura.reshape(-1,1)
y = ventas

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# =========================
# 3) MODELO Y ENTRENAMIENTO
# =========================
lin = LinearRegression()
lin.fit(X_train, y_train)

# =========================
# 4) PREDICCIÓN Y GRÁFICA
# =========================
x_line = np.linspace(temperatura.min(), temperatura.max(), 100).reshape(-1,1)
y_line = lin.predict(x_line)

plt.figure(figsize=(8,5))
plt.scatter(temperatura, ventas, label='Datos reales', s=50)
plt.plot(x_line, y_line, label='Línea de regresión')
plt.xlabel('Temperatura (°C)')
plt.ylabel('Ventas')
plt.legend(); plt.grid(True); plt.title('Regresión Lineal Simple: Temperatura vs Ventas')
plt.show()

# =========================
# 5) EVALUACIÓN + ECUACIÓN (compatibilidad total)
# =========================
y_pred = lin.predict(X_test)

from sklearn.metrics import r2_score, mean_squared_error
import numpy as np

r2  = r2_score(y_test, y_pred)

# Evita el parámetro 'squared' para compatibilidad
mse  = mean_squared_error(y_test, y_pred)   # MSE
rmse = np.sqrt(mse)                         # RMSE = sqrt(MSE)

print(f"Coeficiente de determinación (R^2): {r2:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"Ecuación: Ventas ≈ {lin.coef_[0]:.3f} * Temperatura + {lin.intercept_:.3f}")
