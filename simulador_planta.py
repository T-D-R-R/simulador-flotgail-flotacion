"""
simulador_planta.py
===================
Generación de datos sintéticos y simulación dinámica didáctica de un circuito de
flotación inspirado en:

    Wang, X., Zhou, J., Song, T., Liu, D., & Wang, Q. (2022).
    "FlotGAIL: An operational adjustment framework for flotation circuits using
    generative adversarial imitation learning." Minerals Engineering, 183, 107598.

Alcance y supuestos principales:
- Simulación didáctica con datos 100 % sintéticos (no utiliza datos reales de planta).
- Simplifica el circuito original del artículo (que considera 4 variables ajustables:
  niveles de pulpa y flujos de aire en varias etapas) a una única variable ajustable:
  el nivel de pulpa en Roughing II, estrictamente acotado al rango [330, 380] mm.
- Incluye variables sintéticas de estado del proceso, condiciones del mineral, ley de
  concentrado, ley de relaves y perturbaciones ocultas no observables directamente
  en la alimentación.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Constantes operativas del entorno sintético (Roughing II)
# ---------------------------------------------------------------------------
ACCIONES_DISCRETAS: np.ndarray = np.array(
    [-40.0, -30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0, 40.0], dtype=float
)
NIVEL_MIN_MM: float = 330.0
NIVEL_MAX_MM: float = 380.0
INTERVALO_MINUTOS: int = 12
NUM_MUESTRAS_PRUEBA: int = 60
LEY_OBJETIVO_MIN: float = 9.0
SEMILLA_DEFECTO: int = 42
EPS_NUMERICO: float = 1e-9

# Ventanas de perturbaciones sintéticas ocultas en la alimentación (muestras base 1)
VENTANAS_PERTURBACION_SINTETICA: Dict[str, Tuple[int, int]] = {
    "P1": (13, 18),  # Episodio 1: incremento transitorio de lamas / mineral fino
    "P2": (32, 37),  # Episodio 2: oxidación superficial / caída de flotabilidad
    "P3": (48, 53),  # Episodio 3: variación abrupta de dureza y liberación
}


# ---------------------------------------------------------------------------
# Ecuaciones metalúrgicas (Ecs. 23 y 24 del artículo) con validación numérica
# ---------------------------------------------------------------------------
def calcular_ley_concentrado(
    g_r1: float | np.ndarray, g_r2: float | np.ndarray
) -> float | np.ndarray:
    """
    Calcula la ley de concentrado estimada según la Ecuación 23 del artículo:

        g_hat = (g_r1 + g_r2) / 2

    Validaciones numéricas:
    - Si alguna entrada es no finita (NaN, +inf, -inf) o negativa, el resultado
      para esa posición se marca como ``np.nan`` para evitar propagar valores
      inválidos en los resúmenes estadísticos.
    """
    es_escalar = np.ndim(g_r1) == 0 and np.ndim(g_r2) == 0
    a1 = np.asarray(g_r1, dtype=float)
    a2 = np.asarray(g_r2, dtype=float)

    valido = np.isfinite(a1) & np.isfinite(a2) & (a1 >= 0.0) & (a2 >= 0.0)
    resultado = np.where(valido, 0.5 * (a1 + a2), np.nan)

    if es_escalar:
        return float(resultado)
    return resultado


def calcular_recuperacion(
    g_hat: float | np.ndarray,
    g_rc: float | np.ndarray,
    g_s2_hat: float | np.ndarray,
) -> float | np.ndarray:
    """
    Calcula la recuperación teórica (%) según la Ecuación 24 del artículo
    (balance másico clásico de dos productos):

        r_hat = [g_hat * (g_rc - g_s2_hat)] / [g_rc * (g_hat - g_s2_hat)] * 100

    Validaciones numéricas implementadas para evitar errores de dominio:
    1. Finitud: rechaza entradas NaN o infinitas (devuelve ``np.nan``).
    2. Ley de alimentación válida: exige ``g_rc > EPS_NUMERICO`` para evitar
       división entre cero o leyes de alimentación nulas/negativas.
    3. Denominador válido: exige ``(g_hat - g_s2_hat) > EPS_NUMERICO`` (la ley del
       concentrado debe ser estrictamente mayor que la ley de relaves).
    4. Consistencia física del balance: exige ``g_s2_hat >= 0`` y
       ``g_rc >= g_s2_hat`` (el relave no puede superar la ley de alimentación).
       Cualquier caso que viole estas condiciones se marca explícitamente como
       ``np.nan`` en lugar de generar ``inf`` o valores fuera de sentido físico.
    """
    es_escalar = (
        np.ndim(g_hat) == 0 and np.ndim(g_rc) == 0 and np.ndim(g_s2_hat) == 0
    )
    c = np.asarray(g_hat, dtype=float)
    f = np.asarray(g_rc, dtype=float)
    t = np.asarray(g_s2_hat, dtype=float)

    finitos = np.isfinite(c) & np.isfinite(f) & np.isfinite(t)
    denominador = f * (c - t)
    valido = (
        finitos
        & (f > EPS_NUMERICO)
        & (t >= 0.0)
        & ((c - t) > EPS_NUMERICO)
        & (f >= t)
        & (np.abs(denominador) > EPS_NUMERICO)
    )

    numerador = np.where(valido, c * (f - t), 0.0)
    denom_seguro = np.where(valido, denominador, 1.0)
    resultado = np.where(valido, (numerador / denom_seguro) * 100.0, np.nan)

    if es_escalar:
        return float(resultado)
    return resultado


def limitar_nivel_pulpa(nivel: float) -> float:
    """Restringe estrictamente el nivel de pulpa al rango operativo [330, 380] mm."""
    return float(np.clip(nivel, NIVEL_MIN_MM, NIVEL_MAX_MM))


@dataclass
class EstadoPlanta:
    """
    Estado observable del proceso de flotación en el instante t.
    La perturbación oculta del mineral NO forma parte de este vector observable.
    """

    nivel_r2: float              # Nivel de pulpa en Roughing II (mm), acotado a [330, 380]
    g_rc: float                  # Ley de alimentación al circuito de desbaste (%)
    flujo_pulpa: float           # Flujo/carga medible de pulpa normalizado (u.a.)
    flotabilidad_mineral: float  # Indicador medible/estimado de condición del mineral (u.a.)
    g_r1: float                  # Ley de concentrado en Roughing I (%)
    g_r2: float                  # Ley de concentrado en Roughing II (%)
    g_s2: float                  # Ley de relaves en Scavenging II (%)
    indice_espuma: float         # Indicador observable de estabilidad/velocidad de espuma (u.a.)
    ultima_accion_mm: float = 0.0

    def a_vector(self) -> np.ndarray:
        """Devuelve el vector numérico de variables observables para políticas y GP."""
        g_hat = float(calcular_ley_concentrado(self.g_r1, self.g_r2))
        return np.array(
            [
                self.nivel_r2,             # 0: nivel Roughing II (mm)
                self.g_rc,                 # 1: ley alimentación (%)
                self.flujo_pulpa,          # 2: flujo de pulpa normalizado
                self.flotabilidad_mineral, # 3: condición nominal del mineral
                self.g_r1,                 # 4: ley Roughing I (%)
                self.g_r2,                 # 5: ley Roughing II (%)
                self.g_s2,                 # 6: ley relave Scavenging II (%)
                g_hat,                     # 7: ley concentrado promedio (%)
                self.indice_espuma,        # 8: indicador de espuma (u.a.)
            ],
            dtype=float,
        )


class PlantaFlotacionSintetica:
    """
    Simulador didáctico discreto del circuito de flotación (pasos de 12 minutos).

    Relaciones físicas simplificadas modeladas:
    - Nivel de pulpa más alto en Roughing II (menor colchón de espuma) incrementa el
      arrastre másico -> reduce ley de relaves g_s2 (mayor recuperación), pero reduce
      la selectividad -> disminuye la ley de concentrado g_r2.
    - Nivel de pulpa más bajo (colchón más profundo) mejora el drenaje de ganga ->
      eleva la ley g_r2, pero aumenta pérdidas en relaves g_s2.
    - Ajustes bruscos de nivel (|ΔL| >= 20 mm), en especial cuando existen perturbaciones
      ocultas en el mineral de alimentación (lamas, oxidación, cambios de liberación),
      desestabilizan la espuma y degradan tanto la ley como la recuperación.
    """

    def __init__(self, nivel_inicial: float = 355.0) -> None:
        self.nivel_inicial = limitar_nivel_pulpa(nivel_inicial)

    @staticmethod
    def nivel_referencia_nominal(
        g_rc: float, flujo_pulpa: float, flotabilidad: float
    ) -> float:
        """
        Nivel de pulpa sintético ideal en condiciones nominales (sin perturbación oculta),
        acotado al rango operativo [330, 380] mm.
        """
        objetivo = (
            355.0
            + 55.0 * (g_rc - 0.85)
            + 8.0 * (flujo_pulpa - 1.0)
            - 6.0 * (flotabilidad - 1.0)
        )
        return float(np.clip(objetivo, NIVEL_MIN_MM + 12.0, NIVEL_MAX_MM - 12.0))

    def estado_inicial(
        self,
        g_rc_0: float = 0.85,
        flujo_0: float = 1.0,
        flotabilidad_0: float = 1.0,
    ) -> EstadoPlanta:
        """Construye un estado inicial físicamente consistente dentro de [330, 380] mm."""
        nivel_0 = self.nivel_inicial
        g_r1_0 = 10.10 + 1.20 * (g_rc_0 - 0.85)
        g_r2_0 = 9.05 - 0.022 * (nivel_0 - 355.0) + 0.90 * (g_rc_0 - 0.85)
        g_s2_0 = 0.1120 - 0.00025 * (nivel_0 - 355.0) + 0.105 * (g_rc_0 - 0.85)
        return EstadoPlanta(
            nivel_r2=nivel_0,
            g_rc=g_rc_0,
            flujo_pulpa=flujo_0,
            flotabilidad_mineral=flotabilidad_0,
            g_r1=g_r1_0,
            g_r2=g_r2_0,
            g_s2=g_s2_0,
            indice_espuma=0.0,
            ultima_accion_mm=0.0,
        )

    def generar_escenario_prueba(
        self,
        n_muestras: int = NUM_MUESTRAS_PRUEBA,
        seed: int = SEMILLA_DEFECTO,
        intensidad_perturbacion: float = 1.0,
    ) -> Dict[str, np.ndarray]:
        """
        Genera el escenario sintético reproducible de prueba (60 muestras x 12 min = 12 h):
        - Condiciones medibles de alimentación (g_rc, flujo_pulpa, flotabilidad_mineral).
        - Perturbaciones ocultas no medibles directamente en tres episodios (P1, P2, P3).
        - Secuencia común de ruido de proceso (CRN) para comparar políticas en igualdad
          de condiciones.
        """
        rng = np.random.default_rng(seed)
        t = np.arange(n_muestras, dtype=float)

        g_rc = np.clip(
            0.85
            + 0.085 * np.sin(2.0 * np.pi * t / 36.0 + 0.25)
            + 0.040 * np.cos(2.0 * np.pi * t / 19.0 - 0.35)
            + rng.normal(0.0, 0.012, size=n_muestras),
            0.68,
            1.05,
        )

        flujo_pulpa = np.clip(
            1.00
            + 0.55 * np.sin(2.0 * np.pi * t / 42.0 - 0.40)
            + 0.28 * np.cos(2.0 * np.pi * t / 20.0 + 0.25)
            + rng.normal(0.0, 0.05, size=n_muestras),
            0.25,
            1.80,
        )

        flotabilidad = np.clip(
            1.00
            + 0.22 * np.cos(2.0 * np.pi * t / 48.0 + 0.60)
            + rng.normal(0.0, 0.04, size=n_muestras),
            0.60,
            1.40,
        )

        # Perturbaciones ocultas no observables directamente en la alimentación
        perturbacion_oculta = np.zeros(n_muestras, dtype=float)
        pulsos = [
            (14.5, 1.8, 1.15),   # P1: exceso de lamas -> espuma sobrecargada
            (33.5, 1.9, -1.25),  # P2: mineral oxidado -> espuma inestable / colapso
            (49.5, 1.8, 1.20),   # P3: cambio brusco de liberación/dureza
        ]
        for centro, ancho, amplitud in pulsos:
            c_esc = centro * (n_muestras / 60.0)
            a_esc = max(1.2, ancho * (n_muestras / 60.0))
            perturbacion_oculta += amplitud * np.exp(-0.5 * ((t - c_esc) / a_esc) ** 2)

        perturbacion_oculta *= float(intensidad_perturbacion)

        return {
            "muestra": np.arange(1, n_muestras + 1, dtype=int),
            "tiempo_min": np.arange(n_muestras, dtype=int) * INTERVALO_MINUTOS,
            "g_rc": g_rc,
            "flujo_pulpa": flujo_pulpa,
            "flotabilidad_mineral": flotabilidad,
            "perturbacion_oculta": perturbacion_oculta,
            "ruido_r1": rng.normal(0.0, 0.16, size=n_muestras),
            "ruido_r2": rng.normal(0.0, 0.18, size=n_muestras),
            "ruido_s2": rng.normal(0.0, 0.0038, size=n_muestras),
            "ruido_espuma": rng.normal(0.0, 0.10, size=n_muestras),
        }

    def paso(
        self,
        estado: EstadoPlanta,
        accion_mm: float,
        g_rc_siguiente: float,
        flujo_siguiente: float,
        flotabilidad_siguiente: float,
        perturbacion_oculta: float,
        ruido_r1: float = 0.0,
        ruido_r2: float = 0.0,
        ruido_s2: float = 0.0,
        ruido_espuma: float = 0.0,
    ) -> Tuple[EstadoPlanta, float, float, float]:
        """
        Avanza el proceso un intervalo de 12 minutos tras aplicar ``accion_mm``.

        El nivel resultante se limita estrictamente al rango [330, 380] mm.
        Retorna: ``(nuevo_estado, accion_efectiva_mm, ley_concentrado_hat, recuperacion_hat)``.
        """
        nuevo_nivel = limitar_nivel_pulpa(estado.nivel_r2 + float(accion_mm))
        accion_efectiva = nuevo_nivel - estado.nivel_r2

        nivel_ideal = self.nivel_referencia_nominal(
            g_rc_siguiente, flujo_siguiente, flotabilidad_siguiente
        )
        desvio_nivel = nuevo_nivel - nivel_ideal
        mag_perturb = abs(perturbacion_oculta)

        # La perturbación oculta no se mide directamente, pero altera la dinámica
        # observable de la espuma y desplaza las leyes respecto al régimen nominal.
        indice_espuma_nuevo = (
            0.30 * estado.indice_espuma
            + 2.40 * perturbacion_oculta
            + 0.018 * accion_efectiva
            + ruido_espuma
        )

        # Desestabilización hidrodinámica del lecho de espuma por cambios bruscos (|ΔL| > 10 mm)
        exceso_cambio = max(0.0, abs(accion_efectiva) - 10.0)
        inestabilidad_hidro = (exceso_cambio / 25.0) ** 1.35
        penalizacion_dinamica = inestabilidad_hidro * (1.0 + 1.50 * mag_perturb)

        # Ley de concentrado en Roughing I (%)
        g_r1_objetivo = (
            10.15
            + 1.25 * (g_rc_siguiente - 0.85)
            + 0.25 * (flotabilidad_siguiente - 1.0)
            - 0.28 * mag_perturb
            - 0.16 * penalizacion_dinamica
        )
        g_r1_nuevo = float(np.clip(0.30 * estado.g_r1 + 0.70 * g_r1_objetivo + ruido_r1, 7.0, 12.5))

        # Ley de concentrado en Roughing II (%)
        g_r2_objetivo = (
            9.05
            + 0.95 * (g_rc_siguiente - 0.85)
            + 0.20 * (flotabilidad_siguiente - 1.0)
            - 0.024 * (nuevo_nivel - 355.0)
            - 0.45 * mag_perturb
            - 0.72 * penalizacion_dinamica
            - 0.00045 * (desvio_nivel ** 2)
        )
        g_r2_nuevo = float(np.clip(0.28 * estado.g_r2 + 0.72 * g_r2_objetivo + ruido_r2, 6.5, 12.0))

        # Ley de relaves en Scavenging II (%)
        # Compromiso físico ley-recuperación: mayor nivel reduce g_s2 en un rango moderado,
        # mientras que desvíos grandes y cambios bruscos bajo perturbación elevan pérdidas.
        g_s2_base = (
            0.1130
            + 0.105 * (g_rc_siguiente - 0.85)
            - 0.004 * (flotabilidad_siguiente - 1.0)
        )
        g_s2_objetivo = (
            g_s2_base
            - 0.00028 * desvio_nivel
            + 0.000012 * (desvio_nivel ** 2)
            + 0.0026 * mag_perturb
            + 0.0068 * penalizacion_dinamica
        )
        g_s2_nuevo = float(np.clip(0.25 * estado.g_s2 + 0.75 * g_s2_objetivo + ruido_s2, 0.055, 0.280))

        nuevo_estado = EstadoPlanta(
            nivel_r2=nuevo_nivel,
            g_rc=g_rc_siguiente,
            flujo_pulpa=flujo_siguiente,
            flotabilidad_mineral=flotabilidad_siguiente,
            g_r1=g_r1_nuevo,
            g_r2=g_r2_nuevo,
            g_s2=g_s2_nuevo,
            indice_espuma=indice_espuma_nuevo,
            ultima_accion_mm=accion_efectiva,
        )

        g_hat = float(calcular_ley_concentrado(g_r1_nuevo, g_r2_nuevo))
        r_hat = float(calcular_recuperacion(g_hat, g_rc_siguiente, g_s2_nuevo))
        return nuevo_estado, accion_efectiva, g_hat, r_hat

    def generar_datos_entrenamiento_gp(
        self, n_muestras: int = 180, seed: int = SEMILLA_DEFECTO
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Genera un conjunto reproducible de transiciones nominales (s_t, a_t, s_{t+1})
        sin perturbaciones ocultas severas para entrenar el modelo sustituto GP.

        Procedimiento documentado:
        1. Se muestrean trayectorias nominales de alimentación (g_rc, flujo, flotabilidad)
           con una semilla derivada fija (seed + 101).
        2. En cada paso se aplican ajustes discretos variados dentro de [330, 380] mm
           cubriendo el régimen operativo normal (sin perturbaciones ocultas fuertes).
        3. Las transiciones resultantes definen el soporte nominal del GP: cuando durante
           la prueba aparece una perturbación oculta que desplaza espuma y leyes fuera de
           este soporte, la varianza posterior del GP aumenta de forma natural.
        """
        rng = np.random.default_rng(seed + 101)
        t = np.arange(n_muestras + 1, dtype=float)

        g_rc_serie = np.clip(
            0.85
            + 0.09 * np.sin(2.0 * np.pi * t / 31.0)
            + 0.045 * np.cos(2.0 * np.pi * t / 17.0 + 0.5)
            + rng.normal(0.0, 0.012, size=n_muestras + 1),
            0.68,
            1.05,
        )
        flujo_serie = np.clip(
            1.00
            + 0.58 * np.sin(2.0 * np.pi * t / 38.0 - 0.3)
            + 0.30 * np.cos(2.0 * np.pi * t / 19.0 + 0.2)
            + rng.normal(0.0, 0.06, size=n_muestras + 1),
            0.25,
            1.80,
        )
        flot_serie = np.clip(
            1.00
            + 0.24 * np.sin(2.0 * np.pi * t / 41.0 + 0.4)
            + rng.normal(0.0, 0.04, size=n_muestras + 1),
            0.60,
            1.40,
        )

        estado = self.estado_inicial(
            float(g_rc_serie[0]), float(flujo_serie[0]), float(flot_serie[0])
        )
        estados_t: List[np.ndarray] = []
        acciones_t: List[float] = []
        estados_sig: List[np.ndarray] = []

        for k in range(n_muestras):
            nivel_ideal = self.nivel_referencia_nominal(
                estado.g_rc, estado.flujo_pulpa, estado.flotabilidad_mineral
            )
            delta_nominal = nivel_ideal - estado.nivel_r2 + rng.normal(0.0, 6.0)
            validas = [
                a
                for a in ACCIONES_DISCRETAS
                if NIVEL_MIN_MM <= estado.nivel_r2 + a <= NIVEL_MAX_MM
            ]
            accion = float(min(validas, key=lambda a: abs(a - delta_nominal)))

            # Operación nominal: perturbación oculta casi nula
            perturb_nominal = float(rng.normal(0.0, 0.04))
            siguiente, accion_ef, _, _ = self.paso(
                estado=estado,
                accion_mm=accion,
                g_rc_siguiente=float(g_rc_serie[k + 1]),
                flujo_siguiente=float(flujo_serie[k + 1]),
                flotabilidad_siguiente=float(flot_serie[k + 1]),
                perturbacion_oculta=perturb_nominal,
                ruido_r1=float(rng.normal(0.0, 0.14)),
                ruido_r2=float(rng.normal(0.0, 0.16)),
                ruido_s2=float(rng.normal(0.0, 0.0032)),
                ruido_espuma=float(rng.normal(0.0, 0.08)),
            )

            estados_t.append(estado.a_vector())
            acciones_t.append(accion_ef)
            estados_sig.append(siguiente.a_vector())
            estado = siguiente

        return (
            np.asarray(estados_t, dtype=float),
            np.asarray(acciones_t, dtype=float),
            np.asarray(estados_sig, dtype=float),
        )
