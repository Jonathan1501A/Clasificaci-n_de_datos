# ===============================================
# COMPARACIÓN DE MODELOS: REGRESIÓN LOGÍSTICA Y ÁRBOL DE DECISIÓN
# Dataset: Final_data.csv
# ===============================================

# Importar librerías necesarias 
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import pandas as pd
df = pd.read_csv(r"C:\Users\areva\Downloads\Final_data.csv")
print(df.columns)

# ===============================================
# Cargar datos
# ===============================================
df = pd.read_csv(r"C:\Users\areva\Downloads\Final_data.csv")

# Mostrar información inicial
print("Primeras filas del dataset:")
print(df.head(), "\n")

print("Resumen estadístico:")
print(df.describe(), "\n")

print("Valores nulos:")
print(df.isnull().sum(), "\n")

# ===============================================
# Preparar variables predictoras y objetivo
# ===============================================

# Codificar variables categóricas como 'Gender' y 'Workout_Type' si existen
label_encoders = {}
for col in ['Gender', 'Workout_Type']:
    if col in df.columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

# Seleccionar características relevantes
X = df[['Age', 'Gender', 'Weight (kg)', 'Height (m)', 'Max_BPM', 'Avg_BPM',
        'Resting_BPM', 'Session_Duration (hours)', 'Calories_Burned',
        'Workout_Type', 'Fat_Percentage', 'Water_Intake (liters)']]

# Variable objetivo
y = df['Workout_Type']

# Si la variable objetivo es categórica, la codificamos
if y.dtype == 'object':
    y = LabelEncoder().fit_transform(y)

# ===============================================
# Dividir los datos en entrenamiento y prueba
# ===============================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# ===============================================
# MODELO 1: Regresión Logística
# ===============================================
modelo_log = LogisticRegression(max_iter=1000)
modelo_log.fit(X_train, y_train)
y_pred_log = modelo_log.predict(X_test)

# ===============================================
# MODELO 2: Árbol de Decisión
# ===============================================
modelo_tree = DecisionTreeClassifier(max_depth=5, random_state=42)
modelo_tree.fit(X_train, y_train)
y_pred_tree = modelo_tree.predict(X_test)

# ===============================================
# RESULTADOS DE AMBOS MODELOS
# ===============================================
print("\n================== RESULTADOS MODELO 1: REGRESIÓN LOGÍSTICA ==================")
print("Precisión:", round(accuracy_score(y_test, y_pred_log), 3))
print("\nMatriz de confusión:\n", confusion_matrix(y_test, y_pred_log))
print("\nReporte de clasificación:\n", classification_report(y_test, y_pred_log))

print("\n================== RESULTADOS MODELO 2: ÁRBOL DE DECISIÓN ==================")
print("Precisión:", round(accuracy_score(y_test, y_pred_tree), 3))
print("\nMatriz de confusión:\n", confusion_matrix(y_test, y_pred_tree))
print("\nReporte de clasificación:\n", classification_report(y_test, y_pred_tree))

# ===============================================
# COMPARACIÓN FINAL
# ===============================================
acc_log = accuracy_score(y_test, y_pred_log)
acc_tree = accuracy_score(y_test, y_pred_tree)

print("\n================== COMPARACIÓN FINAL ==================")
print(f"Precisión Regresión Logística: {acc_log:.3f}")
print(f"Precisión Árbol de Decisión:   {acc_tree:.3f}")

if acc_log > acc_tree:
    print("\n👉 El modelo de Regresión Logística tuvo mejor desempeño.")
elif acc_tree > acc_log:
    print("\n👉 El modelo de Árbol de Decisión tuvo mejor desempeño.")
else:
    print("\n👉 Ambos modelos tuvieron el mismo nivel de precisión.")

# ===============================================
# EJEMPLO DE PREDICCIÓN
# ===============================================
nuevo_dato = pd.DataFrame({
    'Age': [25],
    'Gender': [1],  # 1 = Masculino (depende del LabelEncoder)
    'Weight (kg)': [70],
    'Height (m)': [1.75],
    'Max_BPM': [180],
    'Avg_BPM': [140],
    'Resting_BPM': [70],
    'Session_Duration (hours)': [1.2],
    'Calories_Burned': [500],
    'Workout_Type': [1],
    'Fat_Percentage': [15],
    'Water_Intake (liters)': [2.0]
})

pred_log = modelo_log.predict(nuevo_dato)
pred_tree = modelo_tree.predict(nuevo_dato)

print("\nPredicción Regresión Logística:", pred_log[0])
print("Predicción Árbol de Decisión:", pred_tree[0])



