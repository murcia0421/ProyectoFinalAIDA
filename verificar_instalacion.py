"""
Script de verificación rápida para la Parte 2
Ejecutar DESPUÉS de procesar el notebook completo
"""

import os
import sys

print("="*80)
print("🔍 VERIFICACIÓN DE ARCHIVOS PARA SIMULACIÓN PYGAME")
print("="*80)

# Lista de archivos necesarios
required_files = {
    'decision_tree_model.pkl': 'Modelo de Árbol de Decisión',
    'apriori_rules.csv': 'Reglas Apriori',
    'feature_names.pkl': 'Nombres de Features',
    'dataset_stats.pkl': 'Estadísticas del Dataset',
    'speed_dating_simulation.py': 'Script de Simulación Pygame'
}

all_ok = True

print("\n📁 Verificando archivos necesarios:\n")

for file, description in required_files.items():
    if os.path.exists(file):
        size = os.path.getsize(file)
        print(f"✅ {file:30s} - {description:40s} ({size:,} bytes)")
    else:
        print(f"❌ {file:30s} - {description:40s} (NO ENCONTRADO)")
        all_ok = False

print("\n" + "="*80)

if all_ok:
    print("✅ TODOS LOS ARCHIVOS ESTÁN LISTOS")
    print("\n🎮 Para ejecutar la simulación:")
    print("   python speed_dating_simulation.py")
    print("\n📋 O desde el notebook:")
    print("   !python speed_dating_simulation.py")
else:
    print("❌ FALTAN ARCHIVOS")
    print("\n⚠️  Debes ejecutar TODAS las celdas del notebook primero:")
    print("   1. Abre ProyectoFinalAIDA.ipynb")
    print("   2. Ejecuta todas las celdas (hasta la Parte 2)")
    print("   3. Esto generará los archivos .pkl y .csv necesarios")
    print("   4. Luego ejecuta: python speed_dating_simulation.py")

print("="*80)

# Verificar dependencias
print("\n📦 Verificando dependencias de Python:\n")

dependencies = [
    ('pygame', 'Simulación gráfica'),
    ('pandas', 'Análisis de datos'),
    ('numpy', 'Computación numérica'),
    ('sklearn', 'Machine Learning'),
    ('pickle', 'Serialización de modelos')
]

for module, desc in dependencies:
    try:
        if module == 'sklearn':
            import sklearn
        else:
            __import__(module)
        print(f"✅ {module:15s} - {desc}")
    except ImportError:
        print(f"❌ {module:15s} - {desc} (NO INSTALADO)")
        all_ok = False

print("\n" + "="*80)

if not all_ok:
    print("\n⚠️  Instala las dependencias faltantes:")
    print("   pip install -r requirements.txt")
    print("\n   O manualmente:")
    print("   pip install pygame pandas numpy scikit-learn mlxtend matplotlib seaborn")

print("="*80)

# Verificar versiones
print("\n🔖 Versiones instaladas:\n")
try:
    import pygame
    print(f"   Pygame: {pygame.__version__}")
except:
    pass

try:
    import pandas as pd
    print(f"   Pandas: {pd.__version__}")
except:
    pass

try:
    import numpy as np
    print(f"   NumPy: {np.__version__}")
except:
    pass

try:
    import sklearn
    print(f"   Scikit-learn: {sklearn.__version__}")
except:
    pass

print("\n" + "="*80)
print("✅ Verificación completada")
print("="*80)
