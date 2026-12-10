# Simulación Didáctica Inspirada en FlotGAIL

Proyecto educativo en Python inspirado en el artículo:

> **Wang, X., Zhou, J., Song, T., Liu, D., & Wang, Q. (2022).**
> *FlotGAIL: An operational adjustment framework for flotation circuits using generative adversarial imitation learning.*
> **Minerals Engineering**, Vol. 183, 107598.

> **Nota importante:** Simulación didáctica con datos sintéticos. No reproduce exactamente los datos ni los resultados experimentales de la planta descrita en el artículo.

---

## 1. Propósito y alcance

El objetivo de este proyecto es **demostrar y explicar la lógica conceptual** detrás del ajuste operativo consciente de la incertidumbre en circuitos de flotación:

- Cómo las perturbaciones no observables directamente en el mineral de alimentación desplazan el estado observable del proceso fuera del régimen nominal.
- Cómo un modelo sustituto de transición basado en Procesos Gaussianos (`GaussianProcessRegressor`) puede advertir ese desplazamiento mediante el incremento de su desviación estándar predictiva.
- Cómo moderar la magnitud de los ajustes discretos cuando la incertidumbre supera un umbral reduce las sobrerreacciones operativas.

El artículo original utiliza datos reales de planta industrial que no están incluidos aquí; por ello, todo el entorno es **sintético**, reproducible mediante semilla fija (`seed=42` por defecto) y sus resultados no han sido forzados para coincidir con las cifras publicadas.

---

## 2. Estructura del proyecto

```text
TRABAJO_S/
├── simulador_planta.py     # Generación de datos sintéticos, dinámica simplificada y Ecs. 23–24 validadas
├── modelos_control.py      # Estimador de incertidumbre GP, políticas simplificadas, métricas y tablas del artículo
├── generar_graficos.py     # Genera los 3 gráficos sintéticos (PNG 300 DPI) e imprime tablas en consola
├── app_demo.py             # Aplicación interactiva en Streamlit
├── requirements.txt        # Dependencias de Python
├── README.md               # Documentación, supuestos e instrucciones de uso
└── resultados/             # Carpeta creada automáticamente para las figuras exportadas
    ├── fig7_trayectorias_incertidumbre.png
    ├── fig8_distribucion_ley.png
    └── fig9_distribucion_recuperacion.png
```

---

## 3. Políticas comparadas y estimador de incertidumbre

### Estimador didáctico de incertidumbre (`EstimadorIncertidumbreGP` en `modelos_control.py`)
- Utiliza `sklearn.gaussian_process.GaussianProcessRegressor` con un kernel compuesto **`RBF + WhiteKernel`**.
- Se entrena de forma reproducible (`seed + 101`) con 180 transiciones nominales `(estado_t, accion_t) -> estado_{t+1}` generadas por `PlantaFlotacionSintetica.generar_datos_entrenamiento_gp`, sin perturbaciones ocultas severas.
- Durante las 60 muestras de prueba, predice el siguiente estado `(g_r2, g_s2, indice_espuma)` y devuelve su desviación estándar predictiva (`return_std=True`) como aproximación didáctica de la incertidumbre del modelo.
- Cuando aparecen perturbaciones ocultas en la alimentación (`P1`, `P2`, `P3`), el indicador observable de espuma y las leyes se alejan del soporte nominal de entrenamiento; la covarianza del kernel RBF decae y la desviación estándar posterior del GP crece de forma natural, sin asignar picos arbitrarios a mano.

### Políticas simplificadas comparadas (en `modelos_control.py`)
1. **`PoliticaReferenciaSinIncertidumbre`** *(política simplificada inspirada en una política estándar sin gestión de incertidumbre)*: decide ajustes discretos en `{-40, -30, -20, -10, 0, +10, +20, +30, +40}` mm únicamente a partir del estado observado (nivel, alimentación, ley y espuma), ignorando la incertidumbre estimada.
2. **`PoliticaConIncertidumbre`** *(política simplificada inspirada en FlotGAIL)*: evalúa la incertidumbre predictiva del GP para el estado y la acción propuesta. Cuando `u > umbral_incertidumbre`, reduce la magnitud del ajuste y limita estrictamente la acción a **`{-10, 0, +10}` mm** (o mantiene `0` mm cuando `u` supera el umbral superior y la ley se mantiene sobre 9 %).

---

## 4. Supuestos del entorno sintético y ecuaciones metalúrgicas

- **Horizonte y muestreo:** 60 muestras de prueba con intervalos de 12 minutos (12 horas simuladas).
- **Variable ajustable:** nivel de pulpa en **Roughing II**, estrictamente limitado al rango **`[330, 380]` mm** en cada paso.
- **Variables sintéticas incluidas:** estado del proceso (`nivel_r2`, `flujo_pulpa`, `indice_espuma`), condiciones del mineral (`g_rc`, `flotabilidad_mineral`), leyes de concentrado (`g_r1`, `g_r2`, $\hat{g}$), ley de relaves (`g_s2`) y perturbaciones ocultas no medibles directamente (`perturbacion_oculta`).
- **Ecuación 23 (Ley de concentrado estimada, requisito del artículo $\ge 9\%$):**
  $$\hat{g} = \frac{\hat{g}_{r1} + \hat{g}_{r2}}{2}$$
- **Ecuación 24 (Recuperación teórica, %):**
  $$\hat{r} = \frac{\hat{g}(g_{rc} - \hat{g}_{s2})}{g_{rc}(\hat{g} - \hat{g}_{s2})} \times 100$$
- **Validaciones numéricas implementadas en `simulador_planta.py`:** se comprueba que todas las entradas sean finitas (`np.isfinite`), que la ley de alimentación sea estrictamente positiva (`g_rc > 1e-9`), que el denominador sea válido (`g_hat - g_s2 > 1e-9`) y que el balance sea físicamente coherente (`g_rc >= g_s2 >= 0`). Cualquier caso inválido se marca como `NaN` sin provocar divisiones entre cero ni valores infinitos, y se contabiliza explícitamente en la columna `Inválidos`.

---

## 5. Diferencias respecto al artículo original

| Aspecto | Artículo original (Wang et al., 2022) | Esta simulación didáctica |
| :--- | :--- | :--- |
| **Datos** | Datos históricos de una planta industrial real de flotación. | Datos 100 % sintéticos generados con semilla configurable. |
| **Variables ajustables** | 4 variables operativas en el circuito de flotación. | Simplificado a 1 variable ajustable (nivel de pulpa en Roughing II, 330–380 mm). |
| **Estimación de incertidumbre** | Red neuronal bayesiana (BNN) para incertidumbre epistémica. | `GaussianProcessRegressor` (`RBF + WhiteKernel`) como aproximación didáctica de incertidumbre del modelo sustituto. |
| **Entrenamiento de políticas** | GAIL / FlotGAIL completos (generador, discriminador y recompensa adversarial). | Dos políticas simplificadas (`PoliticaReferenciaSinIncertidumbre` y `PoliticaConIncertidumbre`) que ilustran el efecto del umbral de incertidumbre sin entrenamiento adversarial completo. |

---

## 6. Instalación y ejecución desde un entorno virtual

### Crear y activar el entorno virtual

En **Windows (PowerShell)**:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

En **Linux / macOS**:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Generar los gráficos (300 DPI) y la tabla comparativa en consola

```bash
python generar_graficos.py
```

### Iniciar la aplicación interactiva en Streamlit

```bash
python -m streamlit run app_demo.py
```

La interfaz incluye una pestaña de **Simulador Animado (Turno 12 h)** que reproduce automáticamente los 60 pasos de 12 minutos (con controles Iniciar/Pausar, Paso +1, Reiniciar, velocidades 1x/2x/4x, animación en vivo de la celda Roughing II y gráficas dinámicas), alimentada directamente por los cálculos en Python del GP (`RBF + WhiteKernel`) y las Ecuaciones 23 y 24, junto con las pestañas de análisis estático, distribuciones, descarga CSV y tablas separadas de referencia del artículo.

---

## 7. Interpretación de gráficos y métricas

### Gráficos generados en `resultados/` (300 DPI, datos sintéticos)
1. **`fig7_trayectorias_incertidumbre.png`** *(inspirado en la Figura 7)*: compara la trayectoria del nivel de pulpa en Roughing II (330–380 mm) de ambas políticas frente a la incertidumbre predictiva del GP en el eje secundario, destacando las perturbaciones sintéticas (`P1`, `P2`, `P3`) y el recorte de las acciones discretas $\Delta L$ a `{-10, 0, +10}` mm cuando $u > u_{th}$.
2. **`fig8_distribucion_ley.png`** *(inspirado en la Figura 8)*: muestra la densidad (histograma + KDE) y diagrama de caja de la ley de concentrado $\hat{g}$ para ambas políticas, junto a la línea de referencia del 9 %.
3. **`fig9_distribucion_recuperacion.png`** *(inspirado en la Figura 9)*: compara la distribución y dispersión de la recuperación teórica $\hat{r}$ obtenida por ambas políticas.

### Definición de las métricas calculadas por la simulación sintética
- **`d_JS (acciones)`:** distancia de Jensen-Shannon (base 2, rango $[0, 1]$) calculada con `scipy.spatial.distance.jensenshannon` sobre las distribuciones discretas de frecuencia de las 9 acciones posibles `{-40, -30, -20, -10, 0, +10, +20, +30, +40}` mm (con suavizado de Laplace $10^{-9}$) frente a la trayectoria sintética de referencia.
- **`RMSE acciones (mm)`:** raíz del error cuadrático medio entre las acciones $\Delta L_t$ de cada política y las acciones $\Delta L_t^{\text{ref}}$ de la trayectoria sintética de referencia.
- **`RMSE nivel (mm)` y `MAPE nivel (%)`:** error cuadrático medio y error porcentual absoluto medio evaluados sobre el nivel resultante $L_t \in [330, 380]$ mm (estrictamente positivo, sin riesgo de división por cero).
- **`MAPE acc. ≠0 (%)`:** MAPE sobre las acciones $\Delta L_t$ evaluado únicamente en los pasos donde $\Delta L_t^{\text{ref}} \neq 0$.

---

## 8. Resultados sintéticos vs. valores publicados en el artículo

### A) Resultados calculados por esta simulación sintética (`seed=42`, `umbral=0.62`)

| Política (Simulación Sintética) | `d_JS` (acciones) | RMSE acciones (mm) | RMSE nivel (mm) | MAPE nivel (%) | Ley media ± std (%) | Cumpl. Ley $\ge 9\%$ | Recup. media ± std (%) | Pasos $u > u_{th}$ | Acciones moderadas |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PoliticaReferenciaSinIncertidumbre` | 0.1431 | 4.472 | 8.165 | 1.220 | 9.472 ± 0.270 | 91.7 % | 87.531 ± 0.538 | 0 | 0 |
| `PoliticaConIncertidumbre` | 0.0000 | 2.582 | 3.873 | 0.415 | 9.522 ± 0.188 | 100.0 % | 87.523 ± 0.536 | 23 | 20 |

### B) Valores publicados en el artículo (Wang et al., *Minerals Engineering*, 2022 — solo referencia)

#### Tabla 4 (métricas de imitación en planta real)
| Método | $d_{JS}$ | RMSE | MAPE (%) |
| :--- | :---: | :---: | :---: |
| MaxEnt IRL | 0.47 | 7.331 | 1.179 |
| BC | 0.39 | 6.519 | 0.955 |
| GAIL | 0.35 | 6.225 | 0.831 |
| FlotGAIL | 0.29 | 4.183 | 0.439 |

#### Tabla 5 (ley de concentrado media reportada; requisito $\ge 9\%$)
| Método | Ley media (%) |
| :--- | :---: |
| MaxEnt IRL | 9.459 % |
| BC | 9.007 % |
| GAIL | 9.806 % |
| FlotGAIL | 9.326 % |
| Operación experta | 9.512 % |

#### Tabla 6 (recuperación teórica media y desviación estándar reportadas)
| Método | Recuperación media (%) | Desviación estándar (%) |
| :--- | :---: | :---: |
| MaxEnt IRL | 87.59 % | 0.887 % |
| BC | 87.618 % | 0.846 % |
| GAIL | 87.573 % | 0.716 % |
| FlotGAIL | 87.83 % | 0.494 % |
| Operación experta | 87.88 % | 0.631 % |
