"""
EXAMEN FINAL - MODELO DE PREDICCIÓN DE CONSUMO DE BATERÍA
===========================================================

Problema: Predecir el consumo de batería (Battery_Drop_%) en función de:
- Tipo de juego
- Tipo de dispositivo
- Duración de la sesión
- FPS de la sesión

Este modelo utiliza técnicas de Machine Learning para resolver un problema
real y práctico: optimizar el uso de batería en dispositivos móviles.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# ==================== CARGA Y EXPLORACIÓN DE DATOS ====================
print("=" * 70)
print("PASO 1: CARGA Y EXPLORACIÓN DE DATOS")
print("=" * 70)

# Cargar dataset
df = pd.read_csv('battery_vs_gaming_dataset_medium.csv')

print(f"\n📊 Forma del dataset: {df.shape}")
print(f"\n📋 Primeras filas:")
print(df.head(10))

print(f"\n📈 Estadísticas descriptivas:")
print(df.describe())

print(f"\n🔍 Información del dataset:")
print(df.info())

print(f"\n✅ Valores faltantes:")
print(df.isnull().sum())

# ==================== ANÁLISIS EXPLORATORIO ====================
print("\n" + "=" * 70)
print("PASO 2: ANÁLISIS EXPLORATORIO")
print("=" * 70)

print(f"\n🎮 Juegos únicos: {df['Game_Name'].unique().tolist()}")
print(f"📱 Dispositivos: {df['Device_Type'].unique().tolist()}")

print(f"\n📊 Correlación entre variables numéricas:")
numeric_cols = df.select_dtypes(include=[np.number]).columns
correlacion = df[numeric_cols].corr()
print(correlacion)

# ==================== PREPARACIÓN DE DATOS ====================
print("\n" + "=" * 70)
print("PASO 3: PREPARACIÓN DE DATOS")
print("=" * 70)

# Codificar variables categóricas
le_game = LabelEncoder()
le_device = LabelEncoder()

df['Game_Encoded'] = le_game.fit_transform(df['Game_Name'])
df['Device_Encoded'] = le_device.fit_transform(df['Device_Type'])

print(f"\n🔤 Mapeo de juegos:")
for i, game in enumerate(le_game.classes_):
    print(f"   {i}: {game}")

print(f"\n📱 Mapeo de dispositivos:")
for i, device in enumerate(le_device.classes_):
    print(f"   {i}: {device}")

# Seleccionar features y target
X = df[['Game_Encoded', 'Device_Encoded', 'Session_Time_Minutes', 'FPS']]
y = df['Battery_Drop_%']

print(f"\n✨ Features (X): {X.columns.tolist()}")
print(f"🎯 Target (y): Battery_Drop_%")

# ==================== DIVISIÓN DE DATOS ====================
print("\n" + "=" * 70)
print("PASO 4: DIVISIÓN DE DATOS")
print("=" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n✂️  Datos de entrenamiento: {X_train.shape[0]} muestras")
print(f"✂️  Datos de prueba: {X_test.shape[0]} muestras")

# ==================== NORMALIZACIÓN ====================
print("\n" + "=" * 70)
print("PASO 5: NORMALIZACIÓN DE DATOS")
print("=" * 70)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("✅ Datos normalizados usando StandardScaler")

# ==================== ENTRENAMIENTO DE MODELOS ====================
print("\n" + "=" * 70)
print("PASO 6: ENTRENAMIENTO DE MODELOS")
print("=" * 70)

# Modelo 1: Regresión Lineal
print("\n🤖 Modelo 1: Regresión Lineal")
modelo_lr = LinearRegression()
modelo_lr.fit(X_train_scaled, y_train)
y_pred_lr = modelo_lr.predict(X_test_scaled)
r2_lr = r2_score(y_test, y_pred_lr)
rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
mae_lr = mean_absolute_error(y_test, y_pred_lr)
print(f"   R² Score: {r2_lr:.4f}")
print(f"   RMSE: {rmse_lr:.4f}")
print(f"   MAE: {mae_lr:.4f}")

# Modelo 2: Random Forest
print("\n🤖 Modelo 2: Random Forest")
modelo_rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
modelo_rf.fit(X_train_scaled, y_train)
y_pred_rf = modelo_rf.predict(X_test_scaled)
r2_rf = r2_score(y_test, y_pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
mae_rf = mean_absolute_error(y_test, y_pred_rf)
print(f"   R² Score: {r2_rf:.4f}")
print(f"   RMSE: {rmse_rf:.4f}")
print(f"   MAE: {mae_rf:.4f}")

# Modelo 3: Gradient Boosting
print("\n🤖 Modelo 3: Gradient Boosting")
modelo_gb = GradientBoostingRegressor(n_estimators=100, random_state=42)
modelo_gb.fit(X_train_scaled, y_train)
y_pred_gb = modelo_gb.predict(X_test_scaled)
r2_gb = r2_score(y_test, y_pred_gb)
rmse_gb = np.sqrt(mean_squared_error(y_test, y_pred_gb))
mae_gb = mean_absolute_error(y_test, y_pred_gb)
print(f"   R² Score: {r2_gb:.4f}")
print(f"   RMSE: {rmse_gb:.4f}")
print(f"   MAE: {mae_gb:.4f}")

# ==================== COMPARACIÓN DE MODELOS ====================
print("\n" + "=" * 70)
print("PASO 7: COMPARACIÓN DE MODELOS")
print("=" * 70)

modelos_performance = {
    'Regresión Lineal': {'R²': r2_lr, 'RMSE': rmse_lr, 'MAE': mae_lr},
    'Random Forest': {'R²': r2_rf, 'RMSE': rmse_rf, 'MAE': mae_rf},
    'Gradient Boosting': {'R²': r2_gb, 'RMSE': rmse_gb, 'MAE': mae_gb}
}

print("\n📊 Resumen de Desempeño:")
print("-" * 70)
for modelo, metricas in modelos_performance.items():
    print(f"\n{modelo}:")
    print(f"  R² Score: {metricas['R²']:.4f}")
    print(f"  RMSE: {metricas['RMSE']:.4f}")
    print(f"  MAE: {metricas['MAE']:.4f}")

# Seleccionar mejor modelo
mejor_modelo = max(modelos_performance, key=lambda x: modelos_performance[x]['R²'])
print(f"\n✨ MEJOR MODELO: {mejor_modelo}")

# ==================== INTERPRETABILIDAD ====================
print("\n" + "=" * 70)
print("PASO 8: INTERPRETABILIDAD DEL MODELO")
print("=" * 70)

# Feature importance para Random Forest
print("\n🔍 Importancia de Features (Random Forest):")
feature_importance_rf = modelo_rf.feature_importances_
feature_names = ['Juego', 'Dispositivo', 'Duración Sesión', 'FPS']
for name, importance in zip(feature_names, feature_importance_rf):
    print(f"   {name}: {importance:.4f}")

# ==================== PREDICCIONES PERSONALIZADAS ====================
print("\n" + "=" * 70)
print("PASO 9: PREDICCIONES PERSONALIZADAS")
print("=" * 70)

print("\n🎯 Ejemplos de predicción:")

# Ejemplo 1: Free Fire en iOS
game_idx = np.where(le_game.classes_ == 'Free Fire')[0][0]
device_idx = np.where(le_device.classes_ == 'iOS')[0][0]
ejemplo1 = np.array([[game_idx, device_idx, 120, 90]])
ejemplo1_scaled = scaler.transform(ejemplo1)
pred1 = modelo_gb.predict(ejemplo1_scaled)[0]
print(f"\n1️⃣  Free Fire + iOS + 120 min + 90 FPS")
print(f"   Predicción de consumo: {pred1:.2f}%")

# Ejemplo 2: Call of Duty en Android
game_idx = np.where(le_game.classes_ == 'Call of Duty')[0][0]
device_idx = np.where(le_device.classes_ == 'Android')[0][0]
ejemplo2 = np.array([[game_idx, device_idx, 60, 120]])
ejemplo2_scaled = scaler.transform(ejemplo2)
pred2 = modelo_gb.predict(ejemplo2_scaled)[0]
print(f"\n2️⃣  Call of Duty + Android + 60 min + 120 FPS")
print(f"   Predicción de consumo: {pred2:.2f}%")

# Ejemplo 3: Genshin Impact en iOS
game_idx = np.where(le_game.classes_ == 'Genshin Impact')[0][0]
device_idx = np.where(le_device.classes_ == 'iOS')[0][0]
ejemplo3 = np.array([[game_idx, device_idx, 30, 45]])
ejemplo3_scaled = scaler.transform(ejemplo3)
pred3 = modelo_gb.predict(ejemplo3_scaled)[0]
print(f"\n3️⃣  Genshin Impact + iOS + 30 min + 45 FPS")
print(f"   Predicción de consumo: {pred3:.2f}%")

# ==================== VISUALIZACIONES ====================
print("\n" + "=" * 70)
print("PASO 10: GENERACIÓN DE VISUALIZACIONES")
print("=" * 70)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Análisis del Modelo de Predicción de Consumo de Batería', fontsize=16, fontweight='bold')

# Gráfico 1: Predicciones vs Valores Reales
axes[0, 0].scatter(y_test, y_pred_gb, alpha=0.6, color='blue')
axes[0, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[0, 0].set_xlabel('Valores Reales (%)')
axes[0, 0].set_ylabel('Predicciones (%)')
axes[0, 0].set_title('Predicciones vs Valores Reales (Gradient Boosting)')
axes[0, 0].grid(True, alpha=0.3)

# Gráfico 2: Residuales
residuales = y_test - y_pred_gb
axes[0, 1].scatter(y_pred_gb, residuales, alpha=0.6, color='green')
axes[0, 1].axhline(y=0, color='r', linestyle='--', lw=2)
axes[0, 1].set_xlabel('Predicciones (%)')
axes[0, 1].set_ylabel('Residuales (%)')
axes[0, 1].set_title('Análisis de Residuales')
axes[0, 1].grid(True, alpha=0.3)

# Gráfico 3: Comparación de Modelos
modelos_names = list(modelos_performance.keys())
r2_scores = [modelos_performance[m]['R²'] for m in modelos_names]
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
axes[1, 0].bar(modelos_names, r2_scores, color=colors)
axes[1, 0].set_ylabel('R² Score')
axes[1, 0].set_title('Comparación de Modelos (R² Score)')
axes[1, 0].set_ylim([0, 1])
for i, v in enumerate(r2_scores):
    axes[1, 0].text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')

# Gráfico 4: Importancia de Features
axes[1, 1].barh(feature_names, feature_importance_rf, color='purple')
axes[1, 1].set_xlabel('Importancia')
axes[1, 1].set_title('Importancia de Features (Random Forest)')
axes[1, 1].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('analisis_modelo_bateria.png', dpi=300, bbox_inches='tight')
print("\n✅ Gráficos guardados como 'analisis_modelo_bateria.png'")

# ==================== CONCLUSIONES ====================
print("\n" + "=" * 70)
print("CONCLUSIONES Y APRENDIZAJES")
print("=" * 70)

print(f"""
✨ RESUMEN DEL PROYECTO:
   
1. PROBLEMA IDENTIFICADO:
   Predecir el consumo de batería en dispositivos móviles durante sesiones
   de gaming para optimizar la experiencia del usuario.

2. DATOS UTILIZADOS:
   - 1000 registros de sesiones de juego
   - 4 variables predictoras: Juego, Dispositivo, Duración, FPS
   - 1 variable objetivo: Caída de batería (%)

3. MODELO SELECCIONADO: {mejor_modelo}
   - R² Score: {modelos_performance[mejor_modelo]['R²']:.4f}
   - RMSE: {modelos_performance[mejor_modelo]['RMSE']:.4f}
   - MAE: {modelos_performance[mejor_modelo]['MAE']:.4f}

4. INSIGHTS PRINCIPALES:
   - El modelo puede predecir el consumo de batería con una precisión del ~{modelos_performance[mejor_modelo]['R²']*100:.1f}%
   - Los juegos más exigentes consumen más batería
   - La duración de sesión es un factor clave en el consumo
   - Los FPS también influyen en el consumo de energía

5. APLICACIONES PRÁCTICAS:
   - Optimizar recomendaciones de juego según batería disponible
   - Alertar a usuarios sobre juegos de alto consumo
   - Mejorar la duración de batería ajustando FPS dinámicamente
""")

print("=" * 70)
print("✅ ANÁLISIS COMPLETADO")
print("=" * 70)
