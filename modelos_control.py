"""
modelos_control.py
==================
Estimación didáctica de incertidumbre mediante Procesos Gaussianos (scikit-learn)
y políticas simplificadas de ajuste operativo inspiradas en:

    Wang, X., Zhou, J., Song, T., Liu, D., & Wang, Q. (2022).
    "FlotGAIL: An operational adjustment framework for flotation circuits using
    generative adversarial imitation learning." Minerals Engineering, 183, 107598.

Aclaración metodológica importante:
- ``EstimadorIncertidumbreGP`` usa ``GaussianProcessRegressor`` (kernel RBF + WhiteKernel)
  como aproximación didáctica de la incertidumbre del modelo de transición. No es una
  reproducción exacta de la red neuronal bayesiana (BNN) descrita en el artículo.
- ``PoliticaReferenciaSinIncertidumbre`` y ``PoliticaConIncertidumbre`` son políticas
  simplificadas inspiradas en la lógica de GAIL y FlotGAIL, respectivamente. Este módulo
  no implementa un entrenamiento adversarial completo (generador, discriminador y función
  de recompensa adversarial).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.preprocessing import StandardScaler

from simulador_planta import (
    ACCIONES_DISCRETAS,
    EstadoPlanta,
    LEY_OBJETIVO_MIN,
    NIVEL_MAX_MM,
    NIVEL_MIN_MM,
    NUM_MUESTRAS_PRUEBA,
    PlantaFlotacionSintetica,
    SEMILLA_DEFECTO,
    VENTANAS_PERTURBACION_SINTETICA,
    calcular_ley_concentrado,
)

ACCIONES_CONSERVADORAS: np.ndarray = np.array([-10.0, 0.0, 10.0], dtype=float)


def seleccionar_accion_discreta_valida(
    delta_continuo: float,
    nivel_actual: float,
    acciones_permitidas: np.ndarray = ACCIONES_DISCRETAS,
) -> float:
    """
    Proyecta un ajuste deseado (mm) al paso discreto permitido más cercano tal que
    el nivel resultante permanezca estrictamente dentro de [330, 380] mm.
    """
    validas = [
        float(a)
        for a in acciones_permitidas
        if NIVEL_MIN_MM <= nivel_actual + float(a) <= NIVEL_MAX_MM
    ]
    if not validas:
        return 0.0
    return float(min(validas, key=lambda a: abs(a - delta_continuo)))


# ---------------------------------------------------------------------------
# Estimación didáctica de incertidumbre con GaussianProcessRegressor
# ---------------------------------------------------------------------------
class EstimadorIncertidumbreGP:
    """
    Modelo sustituto de transición basado en ``GaussianProcessRegressor`` con kernel
    compuesto ``RBF + WhiteKernel``.

    Predice el siguiente estado observable clave ``(g_r2, g_s2, indice_espuma)`` a partir
    del estado actual y la acción candidata, y devuelve la desviación estándar predictiva
    como aproximación didáctica de la incertidumbre del modelo (no reproduce la BNN del
    artículo).

    Cómo surgen los picos de incertidumbre:
    - El GP se entrena exclusivamente con transiciones nominales (sin perturbaciones
      ocultas fuertes en la alimentación).
    - Cuando aparece una perturbación oculta durante la prueba, el indicador de espuma
      y las leyes se desplazan fuera del soporte de entrenamiento. La covarianza RBF
      entre el punto consultado y los datos nominales decae, incrementando naturalmente
      la desviación estándar posterior del GP.
    """

    def __init__(
        self,
        random_state: int = SEMILLA_DEFECTO,
        factor_escala_incertidumbre: float = 1.0,
    ) -> None:
        self.random_state = int(random_state)
        self.factor_escala_incertidumbre = float(factor_escala_incertidumbre)
        self.scaler_x = StandardScaler()
        self.scaler_y = StandardScaler()

        self.kernel = RBF(
            length_scale=2.6, length_scale_bounds=(2.0, 10.0)
        ) + WhiteKernel(noise_level=0.03, noise_level_bounds=(1e-3, 0.08))

        self.gp = GaussianProcessRegressor(
            kernel=self.kernel,
            normalize_y=False,
            n_restarts_optimizer=0,
            random_state=self.random_state,
        )
        self.entrenado: bool = False
        self.n_muestras_entrenamiento: int = 0

    @staticmethod
    def _extraer_entrada(estado_vec: np.ndarray, accion_mm: np.ndarray | float) -> np.ndarray:
        """Selecciona variables observables clave [nivel_r2, g_rc, g_r2, indice_espuma] + accion."""
        arr = np.atleast_2d(estado_vec)
        seleccion = arr[:, [0, 1, 5, 8]]
        acc = np.atleast_1d(accion_mm).reshape(-1, 1)
        return np.hstack([seleccion, acc])

    def entrenar(
        self,
        estados_t: np.ndarray,
        acciones_t: np.ndarray,
        estados_sig: np.ndarray,
    ) -> "EstimadorIncertidumbreGP":
        """Ajusta el GP sobre transiciones nominales reproducibles (s_t, a_t) -> s_{t+1}."""
        X = self._extraer_entrada(estados_t, acciones_t)
        # Variables objetivo del siguiente estado: (g_r2, g_s2, indice_espuma)
        Y = estados_sig[:, [5, 6, 8]]

        X_esc = self.scaler_x.fit_transform(X)
        Y_esc = self.scaler_y.fit_transform(Y)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.gp.fit(X_esc, Y_esc)

        self.entrenado = True
        self.n_muestras_entrenamiento = int(len(X))
        return self

    def predecir_siguiente_estado(
        self, estado: EstadoPlanta | np.ndarray, accion_mm: float
    ) -> Tuple[np.ndarray, float]:
        """
        Predice el siguiente estado ``[g_r2, g_s2, indice_espuma]`` y retorna la
        desviación estándar predictiva escalada como medida didáctica de incertidumbre.
        """
        if not self.entrenado:
            raise RuntimeError("El estimador GP debe entrenarse antes de predecir.")

        vec = (
            estado.a_vector()
            if isinstance(estado, EstadoPlanta)
            else np.asarray(estado, dtype=float)
        )
        X_q = self._extraer_entrada(vec, accion_mm)
        X_esc = self.scaler_x.transform(X_q)

        media_esc, std_esc = self.gp.predict(X_esc, return_std=True)
        pred_siguiente = self.scaler_y.inverse_transform(np.atleast_2d(media_esc))[0]
        incertidumbre = float(np.mean(std_esc)) * self.factor_escala_incertidumbre
        return pred_siguiente, incertidumbre

    @property
    def kernel_ajustado(self) -> str:
        """Devuelve el kernel RBF + WhiteKernel optimizado tras el ajuste."""
        return str(self.gp.kernel_) if self.entrenado else str(self.kernel)


# ---------------------------------------------------------------------------
# Trayectoria sintética de referencia y las dos políticas comparadas
# ---------------------------------------------------------------------------
class PoliticaTrayectoriaReferenciaSintetica:
    """
    Generador de la trayectoria sintética de referencia (no corresponde a datos reales
    de planta) utilizada para calcular RMSE, MAPE y distancia Jensen-Shannon (d_JS).

    Representa un criterio operativo estable: sigue el nivel nominal según las
    condiciones medibles de alimentación y evita maniobras agresivas cuando la espuma
    presenta anomalías fuertes.
    """

    def __init__(self, planta: PlantaFlotacionSintetica) -> None:
        self.planta = planta

    def seleccionar_accion(self, estado: EstadoPlanta) -> float:
        nivel_ideal = self.planta.nivel_referencia_nominal(
            estado.g_rc, estado.flujo_pulpa, estado.flotabilidad_mineral
        )
        g_hat = float(calcular_ley_concentrado(estado.g_r1, estado.g_r2))
        correccion_ley = -8.5 * max(0.0, 9.25 - g_hat)
        delta_deseado = (nivel_ideal + correccion_ley) - estado.nivel_r2

        # Comportamiento prudente de referencia ante espuma anómala
        if abs(estado.indice_espuma) > 1.0:
            delta_acotado = float(np.clip(delta_deseado, -10.0, 10.0))
            return seleccionar_accion_discreta_valida(
                delta_acotado, estado.nivel_r2, ACCIONES_CONSERVADORAS
            )

        return seleccionar_accion_discreta_valida(
            delta_deseado, estado.nivel_r2, ACCIONES_DISCRETAS
        )


class PoliticaReferenciaSinIncertidumbre:
    """
    Política simplificada sin gestión de incertidumbre (inspirada conceptualmente en
    una política de imitación estándar que ignora la incertidumbre del modelo).

    Decide ajustes discretos en {-40, -30, -20, -10, 0, +10, +20, +30, +40} mm a partir
    del estado observado sin consultar el estimador GP. Ante desviaciones abruptas de
    espuma o ley provocadas por perturbaciones ocultas, reacciona con cambios amplios
    de nivel (siempre limitando el nivel resultante al rango [330, 380] mm).
    """

    def __init__(
        self,
        planta: PlantaFlotacionSintetica,
        ganancia_espuma: float = 16.0,
        ganancia_ley: float = 18.0,
    ) -> None:
        self.planta = planta
        self.ganancia_espuma = float(ganancia_espuma)
        self.ganancia_ley = float(ganancia_ley)

    def seleccionar_accion(self, estado: EstadoPlanta) -> float:
        nivel_ideal = self.planta.nivel_referencia_nominal(
            estado.g_rc, estado.flujo_pulpa, estado.flotabilidad_mineral
        )
        g_hat = float(calcular_ley_concentrado(estado.g_r1, estado.g_r2))

        delta_nominal = nivel_ideal - estado.nivel_r2
        # Reacción directa a caídas de ley y anomalías observables de espuma sin filtrar por incertidumbre
        correccion_ley = -self.ganancia_ley * max(0.0, 9.25 - g_hat)
        reaccion_espuma = 0.0
        if abs(estado.indice_espuma) > 0.75:
            signo = 1.0 if estado.indice_espuma > 0 else -1.0
            reaccion_espuma = signo * self.ganancia_espuma * (abs(estado.indice_espuma) - 0.75)

        delta_total = float(np.clip(delta_nominal + correccion_ley + reaccion_espuma, -40.0, 40.0))
        return seleccionar_accion_discreta_valida(
            delta_total, estado.nivel_r2, ACCIONES_DISCRETAS
        )


class PoliticaConIncertidumbre:
    """
    Política simplificada inspirada en FlotGAIL que incorpora la incertidumbre estimada
    por el modelo sustituto GP.

    Mecanismo de decisión:
    1. Calcula la acción base ``a_base`` con ``PoliticaReferenciaSinIncertidumbre``.
    2. Consulta el estimador GP para obtener la predicción del siguiente estado y la
       incertidumbre predictiva ``u``.
    3. Si ``u <= umbral_incertidumbre``: aplica ``a_base``.
    4. Si ``u > umbral_incertidumbre``: reduce la magnitud del ajuste y limita
       estrictamente la acción al conjunto conservador ``{-10, 0, +10}`` mm
       (manteniendo el nivel dentro de [330, 380] mm).
    """

    def __init__(
        self,
        politica_base: PoliticaReferenciaSinIncertidumbre,
        estimador_gp: EstimadorIncertidumbreGP,
        umbral_incertidumbre: float = 0.62,
        umbral_mantener_cero: float = 0.90,
    ) -> None:
        self.politica_base = politica_base
        self.estimador_gp = estimador_gp
        self.umbral_incertidumbre = float(umbral_incertidumbre)
        self.umbral_mantener_cero = float(umbral_mantener_cero)

    def seleccionar_accion(
        self, estado: EstadoPlanta
    ) -> Tuple[float, float, float, bool, np.ndarray]:
        """
        Retorna una tupla detallada para transparencia e inspección en la interfaz:
        ``(accion_aplicada_mm, accion_base_mm, incertidumbre_u, umbral_superado, pred_siguiente)``.
        """
        accion_base = self.politica_base.seleccionar_accion(estado)
        pred_sig, u_estado = self.estimador_gp.predecir_siguiente_estado(estado, 0.0)
        pred_cand, u_accion = self.estimador_gp.predecir_siguiente_estado(estado, accion_base)
        incertidumbre = max(u_estado, u_accion)

        if incertidumbre > self.umbral_incertidumbre:
            # Incertidumbre alta: reducir magnitud del ajuste y limitar a {-10, 0, +10} mm
            g_hat = float(calcular_ley_concentrado(estado.g_r1, estado.g_r2))
            if incertidumbre > self.umbral_mantener_cero and g_hat >= LEY_OBJETIVO_MIN + 0.05:
                accion_conservadora = 0.0
            elif g_hat < LEY_OBJETIVO_MIN + 0.05:
                accion_conservadora = seleccionar_accion_discreta_valida(
                    -10.0, estado.nivel_r2, ACCIONES_CONSERVADORAS
                )
            else:
                delta_reducido = float(np.clip(0.35 * accion_base, -10.0, 10.0))
                accion_conservadora = seleccionar_accion_discreta_valida(
                    delta_reducido, estado.nivel_r2, ACCIONES_CONSERVADORAS
                )
            return accion_conservadora, accion_base, incertidumbre, True, pred_sig

        return accion_base, accion_base, incertidumbre, False, pred_cand


# ---------------------------------------------------------------------------
# Motor de simulación cerrada, métricas sintéticas y tablas de referencia del paper
# ---------------------------------------------------------------------------
def _simular_trayectoria(
    planta: PlantaFlotacionSintetica,
    escenario: Dict[str, np.ndarray],
    estimador_gp: EstimadorIncertidumbreGP,
    nombre_politica: str,
    politica: object,
) -> pd.DataFrame:
    """Simula 60 muestras en lazo cerrado para una política dada sobre un escenario común."""
    n = len(escenario["muestra"])
    estado = planta.estado_inicial(
        float(escenario["g_rc"][0]),
        float(escenario["flujo_pulpa"][0]),
        float(escenario["flotabilidad_mineral"][0]),
    )

    filas: List[Dict[str, float | int | bool]] = []
    for i in range(n):
        g_rc_sig = float(escenario["g_rc"][i])
        flujo_sig = float(escenario["flujo_pulpa"][i])
        flot_sig = float(escenario["flotabilidad_mineral"][i])
        perturb = float(escenario["perturbacion_oculta"][i])

        if isinstance(politica, PoliticaConIncertidumbre):
            (
                accion_elegida,
                accion_base,
                u_est,
                umbral_superado,
                pred_sig,
            ) = politica.seleccionar_accion(estado)
        else:
            accion_elegida = float(politica.seleccionar_accion(estado))
            accion_base = accion_elegida
            pred_sig, u_estado = estimador_gp.predecir_siguiente_estado(estado, 0.0)
            _, u_accion = estimador_gp.predecir_siguiente_estado(estado, accion_elegida)
            u_est = max(u_estado, u_accion)
            umbral_superado = False

        siguiente, accion_efectiva, g_hat, r_hat = planta.paso(
            estado=estado,
            accion_mm=accion_elegida,
            g_rc_siguiente=g_rc_sig,
            flujo_siguiente=flujo_sig,
            flotabilidad_siguiente=flot_sig,
            perturbacion_oculta=perturb,
            ruido_r1=float(escenario["ruido_r1"][i]),
            ruido_r2=float(escenario["ruido_r2"][i]),
            ruido_s2=float(escenario["ruido_s2"][i]),
            ruido_espuma=float(escenario["ruido_espuma"][i]),
        )

        filas.append(
            {
                "muestra": int(escenario["muestra"][i]),
                "tiempo_min": int(escenario["tiempo_min"][i]),
                "nivel_r2": siguiente.nivel_r2,
                "accion_base_mm": float(accion_base),
                "accion_mm": float(accion_efectiva),
                "accion_modificada_por_u": bool(abs(accion_efectiva - accion_base) > 1e-6),
                "umbral_superado": bool(umbral_superado),
                "incertidumbre_u": float(u_est),
                "pred_gp_g_r2": float(pred_sig[0]),
                "pred_gp_g_s2": float(pred_sig[1]),
                "pred_gp_espuma": float(pred_sig[2]),
                "g_rc": g_rc_sig,
                "flujo_pulpa": flujo_sig,
                "flotabilidad_mineral": flot_sig,
                "g_r1": siguiente.g_r1,
                "g_r2": siguiente.g_r2,
                "g_s2": siguiente.g_s2,
                "ley_concentrado": g_hat,
                "recuperacion": r_hat,
                "indice_espuma": siguiente.indice_espuma,
                "perturbacion_oculta": perturb,
            }
        )
        estado = siguiente

    df = pd.DataFrame(filas)
    df.attrs["politica"] = nombre_politica
    return df


def calcular_distancia_js_acciones(
    acciones_politica: np.ndarray,
    acciones_referencia: np.ndarray,
    suavizado: float = 1e-9,
) -> float:
    """
    Calcula la distancia de Jensen-Shannon ``d_JS(P, Q)`` (base 2, acotada en [0, 1])
    entre las distribuciones empíricas discretas sobre las 9 acciones disponibles
    ``{-40, -30, -20, -10, 0, +10, +20, +30, +40}`` mm.

    Construcción de las distribuciones:
    - Cada acción se asigna a su categoría discreta exacta en ``ACCIONES_DISCRETAS``.
    - Se calculan las frecuencias absolutas de los 9 bins, se aplica un suavizado
      mínimo de Laplace (``1e-9``) para evitar probabilidades nulas y se normalizan
      para obtener los vectores de probabilidad P y Q.
    - Se retorna ``scipy.spatial.distance.jensenshannon(P, Q, base=2.0)``.
    """
    conteo_p = np.zeros(len(ACCIONES_DISCRETAS), dtype=float)
    conteo_q = np.zeros(len(ACCIONES_DISCRETAS), dtype=float)

    for a in acciones_politica:
        idx = int(np.argmin(np.abs(ACCIONES_DISCRETAS - a)))
        conteo_p[idx] += 1.0
    for a in acciones_referencia:
        idx = int(np.argmin(np.abs(ACCIONES_DISCRETAS - a)))
        conteo_q[idx] += 1.0

    p = (conteo_p + suavizado) / np.sum(conteo_p + suavizado)
    q = (conteo_q + suavizado) / np.sum(conteo_q + suavizado)
    return float(jensenshannon(p, q, base=2.0))


def calcular_metricas_sinteticas(
    df_referencia: pd.DataFrame,
    df_sin_u: pd.DataFrame,
    df_con_u: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calcula las métricas de desempeño obtenidas exclusivamente en la simulación sintética
    para ambas políticas comparadas frente a la trayectoria sintética de referencia.
    """
    acc_ref = df_referencia["accion_mm"].to_numpy()
    niv_ref = df_referencia["nivel_r2"].to_numpy()
    mascara_acc_no_cero = np.abs(acc_ref) > 1e-6

    filas = []
    for nombre, df in [
        ("PoliticaReferenciaSinIncertidumbre", df_sin_u),
        ("PoliticaConIncertidumbre", df_con_u),
    ]:
        acc = df["accion_mm"].to_numpy()
        niv = df["nivel_r2"].to_numpy()
        ley = df["ley_concentrado"].to_numpy()
        rec = df["recuperacion"].to_numpy()

        # Validación de valores finitos en ley y recuperación
        ley_valida = ley[np.isfinite(ley)]
        rec_valida = rec[np.isfinite(rec)]
        casos_invalidos = int(np.sum(~np.isfinite(ley)) + np.sum(~np.isfinite(rec)))

        rmse_acciones = float(np.sqrt(np.mean((acc - acc_ref) ** 2)))
        rmse_nivel = float(np.sqrt(np.mean((niv - niv_ref) ** 2)))
        mape_nivel = float(np.mean(np.abs((niv - niv_ref) / niv_ref)) * 100.0)
        if np.any(mascara_acc_no_cero):
            mape_acciones_nz = float(
                np.mean(
                    np.abs(
                        (acc[mascara_acc_no_cero] - acc_ref[mascara_acc_no_cero])
                        / acc_ref[mascara_acc_no_cero]
                    )
                )
                * 100.0
            )
        else:
            mape_acciones_nz = np.nan

        d_js = calcular_distancia_js_acciones(acc, acc_ref)
        pasos_umbral = int(df["umbral_superado"].sum())
        acciones_mod = int(df["accion_modificada_por_u"].sum())

        filas.append(
            {
                "Política (Simulación Sintética)": nombre,
                "d_JS (acciones)": round(d_js, 4),
                "RMSE acciones (mm)": round(rmse_acciones, 3),
                "RMSE nivel (mm)": round(rmse_nivel, 3),
                "MAPE nivel (%)": round(mape_nivel, 3),
                "MAPE acc. ≠0 (%)": round(mape_acciones_nz, 2) if np.isfinite(mape_acciones_nz) else np.nan,
                "Ley media (%)": round(float(np.mean(ley_valida)), 3) if len(ley_valida) else np.nan,
                "Ley std (%)": round(float(np.std(ley_valida, ddof=1)), 3) if len(ley_valida) > 1 else np.nan,
                "Cumpl. Ley ≥ 9% (%)": round(float(np.mean(ley_valida >= LEY_OBJETIVO_MIN) * 100.0), 1) if len(ley_valida) else np.nan,
                "Recup. media (%)": round(float(np.mean(rec_valida)), 3) if len(rec_valida) else np.nan,
                "Recup. std (%)": round(float(np.std(rec_valida, ddof=1)), 3) if len(rec_valida) > 1 else np.nan,
                "Pasos u > umbral": pasos_umbral,
                "Acciones moderadas": acciones_mod,
                "Inválidos": casos_invalidos,
            }
        )

    return pd.DataFrame(filas)


def obtener_tablas_referencia_articulo() -> Dict[str, pd.DataFrame]:
    """
    Devuelve los valores publicados por Wang et al. (Minerals Engineering, 2022)
    en Tablas 4, 5 y 6, estrictamente separados de los cálculos sintéticos del proyecto.
    """
    tabla_4 = pd.DataFrame(
        [
            {"Método (Artículo)": "MaxEnt IRL", "d_JS": 0.47, "RMSE": 7.331, "MAPE (%)": 1.179},
            {"Método (Artículo)": "BC", "d_JS": 0.39, "RMSE": 6.519, "MAPE (%)": 0.955},
            {"Método (Artículo)": "GAIL", "d_JS": 0.35, "RMSE": 6.225, "MAPE (%)": 0.831},
            {"Método (Artículo)": "FlotGAIL", "d_JS": 0.29, "RMSE": 4.183, "MAPE (%)": 0.439},
        ]
    )

    tabla_5 = pd.DataFrame(
        [
            {"Método (Artículo)": "MaxEnt IRL", "Ley media de concentrado (%)": 9.459, "Requisito artículo": "≥ 9.0 %"},
            {"Método (Artículo)": "BC", "Ley media de concentrado (%)": 9.007, "Requisito artículo": "≥ 9.0 %"},
            {"Método (Artículo)": "GAIL", "Ley media de concentrado (%)": 9.806, "Requisito artículo": "≥ 9.0 %"},
            {"Método (Artículo)": "FlotGAIL", "Ley media de concentrado (%)": 9.326, "Requisito artículo": "≥ 9.0 %"},
            {"Método (Artículo)": "Operación experta", "Ley media de concentrado (%)": 9.512, "Requisito artículo": "≥ 9.0 %"},
        ]
    )

    tabla_6 = pd.DataFrame(
        [
            {"Método (Artículo)": "MaxEnt IRL", "Recuperación teórica media (%)": 87.590, "Desv. estándar recuperación (%)": 0.887},
            {"Método (Artículo)": "BC", "Recuperación teórica media (%)": 87.618, "Desv. estándar recuperación (%)": 0.846},
            {"Método (Artículo)": "GAIL", "Recuperación teórica media (%)": 87.573, "Desv. estándar recuperación (%)": 0.716},
            {"Método (Artículo)": "FlotGAIL", "Recuperación teórica media (%)": 87.830, "Desv. estándar recuperación (%)": 0.494},
            {"Método (Artículo)": "Operación experta", "Recuperación teórica media (%)": 87.880, "Desv. estándar recuperación (%)": 0.631},
        ]
    )

    return {
        "tabla_4": tabla_4,
        "tabla_5": tabla_5,
        "tabla_6": tabla_6,
    }


@dataclass
class ResultadoSimulacion:
    """Contenedor completo de los resultados de la simulación didáctica sintética."""

    df_referencia: pd.DataFrame
    df_sin_incertidumbre: pd.DataFrame
    df_con_incertidumbre: pd.DataFrame
    tabla_metricas_sinteticas: pd.DataFrame
    tablas_articulo: Dict[str, pd.DataFrame]
    estimador_gp: EstimadorIncertidumbreGP
    umbral_incertidumbre: float
    umbral_mantener_cero: float
    intensidad_perturbacion: float
    factor_escala_incertidumbre: float
    seed: int
    ventanas_perturbacion: Dict[str, Tuple[int, int]]


def ejecutar_simulacion_didactica(
    seed: int = SEMILLA_DEFECTO,
    n_muestras: int = NUM_MUESTRAS_PRUEBA,
    umbral_incertidumbre: float = 0.62,
    umbral_mantener_cero: float = 0.90,
    intensidad_perturbacion: float = 1.0,
    factor_escala_incertidumbre: float = 1.0,
    n_muestras_entrenamiento_gp: int = 180,
) -> ResultadoSimulacion:
    """
    Ejecuta la simulación didáctica reproducible con datos sintéticos:
    1. Genera transiciones nominales reproducibles y ajusta el GP (RBF + WhiteKernel).
    2. Genera el escenario sintético de prueba (60 muestras x 12 min) con perturbaciones
       ocultas en la alimentación.
    3. Evalúa ``PoliticaReferenciaSinIncertidumbre`` y ``PoliticaConIncertidumbre``
       junto con una trayectoria sintética de referencia para el cálculo de métricas.
    4. Calcula métricas sintéticas y adjunta por separado las Tablas 4, 5 y 6 publicadas.
    """
    np.random.seed(int(seed))

    planta = PlantaFlotacionSintetica(nivel_inicial=355.0)
    estados_tr, acciones_tr, siguientes_tr = planta.generar_datos_entrenamiento_gp(
        n_muestras=n_muestras_entrenamiento_gp, seed=int(seed)
    )

    estimador_gp = EstimadorIncertidumbreGP(
        random_state=int(seed),
        factor_escala_incertidumbre=float(factor_escala_incertidumbre),
    ).entrenar(estados_tr, acciones_tr, siguientes_tr)

    politica_ref_sintetica = PoliticaTrayectoriaReferenciaSintetica(planta=planta)
    politica_sin_u = PoliticaReferenciaSinIncertidumbre(planta=planta)
    politica_con_u = PoliticaConIncertidumbre(
        politica_base=politica_sin_u,
        estimador_gp=estimador_gp,
        umbral_incertidumbre=float(umbral_incertidumbre),
        umbral_mantener_cero=float(umbral_mantener_cero),
    )

    escenario = planta.generar_escenario_prueba(
        n_muestras=int(n_muestras),
        seed=int(seed),
        intensidad_perturbacion=float(intensidad_perturbacion),
    )

    df_ref = _simular_trayectoria(
        planta, escenario, estimador_gp, "Trayectoria sintética de referencia", politica_ref_sintetica
    )
    df_sin_u = _simular_trayectoria(
        planta, escenario, estimador_gp, "PoliticaReferenciaSinIncertidumbre", politica_sin_u
    )
    df_con_u = _simular_trayectoria(
        planta, escenario, estimador_gp, "PoliticaConIncertidumbre", politica_con_u
    )

    tabla_sintetica = calcular_metricas_sinteticas(df_ref, df_sin_u, df_con_u)
    tablas_articulo = obtener_tablas_referencia_articulo()

    escala = n_muestras / 60.0
    ventanas_esc = {
        k: (max(1, int(round(ini * escala))), min(n_muestras, int(round(fin * escala))))
        for k, (ini, fin) in VENTANAS_PERTURBACION_SINTETICA.items()
    }

    return ResultadoSimulacion(
        df_referencia=df_ref,
        df_sin_incertidumbre=df_sin_u,
        df_con_incertidumbre=df_con_u,
        tabla_metricas_sinteticas=tabla_sintetica,
        tablas_articulo=tablas_articulo,
        estimador_gp=estimador_gp,
        umbral_incertidumbre=float(umbral_incertidumbre),
        umbral_mantener_cero=float(umbral_mantener_cero),
        intensidad_perturbacion=float(intensidad_perturbacion),
        factor_escala_incertidumbre=float(factor_escala_incertidumbre),
        seed=int(seed),
        ventanas_perturbacion=ventanas_esc,
    )
