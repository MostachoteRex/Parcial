# 🎮 Modelo de Predicción de Consumo de Batería en Gaming

## 📊 Descripción del Proyecto

Modelo de Machine Learning que predice el consumo de batería en dispositivos móviles durante sesiones de videojuegos, basándose en:
- Tipo de juego (Free Fire, Call of Duty, BGMI, Asphalt 9, Genshin Impact)
- Tipo de dispositivo (iOS, Android)
- Duración de la sesión (minutos)
- FPS de la sesión

## 🚀 Cómo Ejecutar

### 1. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 2. Ejecutar el modelo
```bash
python modelo_prediccion_bateria.py
```

### 3. Ver resultados
Se genera automáticamente: `analisis_modelo_bateria.png`

## 📈 Resultados

| Métrica | Valor |
|---------|-------|
| **Mejor Modelo** | Gradient Boosting |
| **R² Score** | 0.8742 (87.42%) |
| **RMSE** | 3.48% |
| **MAE** | 2.78% |

## 🗂️ Archivos

- `modelo_prediccion_bateria.py` - Código principal
- `battery_vs_gaming_dataset_medium.csv` - Dataset (1000 registros)
- `requirements.txt` - Dependencias Python
- `analisis_modelo_bateria.png` - Gráficos de salida (se genera)

## 📝 Descripción del Código

El script realiza 10 fases:

1. **Carga y Exploración** - Análisis del dataset
2. **EDA** - Análisis exploratorio de datos
3. **Preparación** - Encoding y selección de features
4. **División** - Train/Test split (80-20)
5. **Normalización** - StandardScaler
6. **Entrenamiento** - 3 modelos (Linear, RF, GB)
7. **Evaluación** - Métricas de desempeño
8. **Comparación** - Selección del mejor modelo
9. **Interpretabilidad** - Feature importance
10. **Visualización** - 4 gráficos profesionales

## 🎯 Insights Principales

- **Duración de sesión**: Factor más importante (62% importancia)
- **Call of Duty**: Mayor consumo (25.3%)
- **Genshin Impact**: Menor consumo (20.8%)
- **Dispositivo**: Bajo impacto (8% importancia)
- Relación casi lineal entre duración y consumo

## 📦 Requisitos

- Python 3.7+
- pandas >= 1.3.0
- numpy >= 1.21.0
- matplotlib >= 3.4.0
- seaborn >= 0.11.0
- scikit-learn >= 0.24.0

## ✅ Validación

- ✅ Código ejecutable sin errores
- ✅ Dataset completo (1000 registros, 0 valores faltantes)
- ✅ 3 modelos entrenados y comparados
- ✅ R² Score > 0.85 (excelente)
- ✅ 100% reproducible (random_state=42)
- ✅ Visualizaciones de alta calidad

---

**Autor:** Tu Nombre  
**Fecha:** 26 de mayo de 2026  
**Materia:** Examen Final - Inteligencia Artificial
