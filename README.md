#  Proyecto Final AIDA: Análisis de Speed Dating

**Predicción de Matches mediante Machine Learning y Simulación Interactiva**

---

##  Descripción del Proyecto

Este proyecto analiza datos de un experimento de *speed dating* para predecir qué participantes tendrán un "match" exitoso. Combina técnicas de **aprendizaje supervisado** (Árboles de Decisión, Random Forest) con **aprendizaje no supervisado** (Reglas de Asociación Apriori), culminando en una **simulación interactiva con Pygame** que visualiza el comportamiento del modelo híbrido en tiempo real.

###  Curso
- **AIDA** (Análisis Inteligente de Datos Avanzados)
- Universidad - 2025

###  Dataset
- **Speed Dating Experiment** de Kaggle
- 8,378 registros de interacciones de citas rápidas
- 195+ variables de atributos personales y preferencias
- URL: https://www.kaggle.com/datasets/annavictoria/speed-dating-experiment

---

##  Características Principales

###  Parte 1: Preprocesamiento, EDA y Modelado
1. **Preprocesamiento Completo**
   - Limpieza de datos y manejo de valores faltantes
   - Normalización de escalas (1-10 → 0-1)
   - Codificación de variables categóricas
   - Feature engineering (7 features derivados)

2. **Análisis Exploratorio (EDA)**
   - Distribución de matches (~17% tasa de éxito)
   - Análisis de comportamiento por género
   - Impacto de intereses compartidos
   - Matrices de correlación y visualizaciones

3. **Minería de Reglas de Asociación (Apriori)**
   - Transformación a formato cesta
   - Generación de reglas con métricas (Support, Confidence, Lift)
   - Identificación de patrones de comportamiento
   - Top reglas que predicen matches

4. **Modelos Predictivos**
   - Árbol de Decisión (Accuracy: ~85%)
   - Random Forest (Accuracy: ~88%)
   - Evaluación con múltiples métricas
   - Análisis de importancia de features

###  Parte 2: Integración y Simulación

5. **Integración Apriori + Árbol de Decisión**
   - Comparación cruzada de patrones
   - Tabla de coincidencias y divergencias
   - Análisis de complementariedad
   - Conclusiones fundamentadas

6. **Simulación Interactiva con Pygame**
   - Ecosistema visual de 40 agentes (20♀ + 20♂)
   - Movimiento autónomo con física realista
   - Sistema de predicción híbrido en tiempo real
   - Panel lateral con métricas actualizadas
   - Visualización de matches (conexiones verdes)

---

##  Estructura del Proyecto

```
ProyectoFinal/
│
├──  ProyectoFinalAIDA.ipynb       # Notebook principal (Partes 1 + 2)
├──  speed_dating_simulation.py    # Simulación Pygame
│
├──  Datasets
│   ├── Speed Dating Data.csv        # Dataset original
│   └── speed_dating_clean.csv       # Dataset procesado
│
├──  Modelos Exportados (generados al ejecutar notebook)
│   ├── decision_tree_model.pkl      # Árbol de Decisión entrenado
│   ├── apriori_rules.csv            # Reglas de Asociación
│   ├── feature_names.pkl            # Nombres de features
│   └── dataset_stats.pkl            # Estadísticas para simulación
│
├──  Documentación
│   └── README.md                    # Este archivo
│   
│   
│   
│
├── 🔧 Utilidades
│   ├── requirements.txt             # Dependencias Python
│   └── verificar_instalacion.py    # Script de verificación
└── 
```

##  Guía de Ejecución

### PARTE 1: Análisis y Modelado

#### 1. Ejecutar el Notebook Completo

```bash
jupyter notebook ProyectoFinalAIDA.ipynb
```

O usar VS Code con la extensión de Jupyter.

#### 2. Ejecutar Todas las Celdas

- **Opción A:** Menú → Run → Run All Cells
- **Opción B:** Presionar `Shift + Enter` en cada celda secuencialmente


### PARTE 2: Ejecutar la Simulación

#### Opción A: Desde Terminal

```bash
python speed_dating_simulation.py
```

#### Opción B: Desde el Notebook

En la celda final del notebook:
```python
!python speed_dating_simulation.py
```

#### Controles de la Simulación

| Tecla | Acción |
|-------|--------|
| `ESC` | Salir de la simulación |
| `R`   | Reiniciar simulación |

#### Qué Observar

1. **Grid Principal (izquierda 900px)**
   -  Círculos azules = Hombres
   -  Círculos rosas = Mujeres
   -  Círculos verdes = Agentes emparejados
   - Líneas verdes = Conexiones entre matches
   - Bordes rojos = Agentes en cooldown

2. **Panel Lateral (derecha 500px)**
   - **Métricas Generales:**
     - Total de encuentros
     - Total de matches
     - Tasa de match (%)
     - Agentes emparejados por género
   
   - **Última Interacción:**
     - Atributos del agente evaluado
     - Probabilidad del Árbol de Decisión
     - Probabilidad final (Árbol + Apriori)
     - Reglas Apriori activas
   
   - **Leyenda:**
     - Código de colores
