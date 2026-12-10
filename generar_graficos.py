"""
generar_graficos.py
===================
Ejecuta la simulación didáctica con datos sintéticos, imprime en consola:
  1. Tabla de métricas calculadas por la simulación sintética.
  2. Definiciones matemáticas exactas usadas para d_JS, RMSE y MAPE.
  3. Tablas separadas con los valores publicados en el artículo (Tablas 4, 5 y 6)
     exclusivamente como referencia contextual.

Y guarda automáticamente en ``resultados/`` tres figuras PNG en alta resolución (300 DPI):
  - resultados/fig7_trayectorias_incertidumbre.png  (Inspirado en Fig. 7)
  - resultados/fig8_distribucion_ley.png            (Inspirado en Fig. 8)
  - resultados/fig9_distribucion_recuperacion.png   (Inspirado en Fig. 9)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

from modelos_control import ResultadoSimulacion, ejecutar_simulacion_didactica
from simulador_planta import (
    INTERVALO_MINUTOS,
    LEY_OBJETIVO_MIN,
    NIVEL_MAX_MM,
    NIVEL_MIN_MM,
    SEMILLA_DEFECTO,
)

# Paleta visual limpia y contrastada
COLOR_REF_SINTETICA = "#475569"
COLOR_SIN_U = "#D64545"
COLOR_CON_U = "#0B7285"
COLOR_INCERTIDUMBRE = "#7C3AED"
COLOR_PERTURBACION = "#FEF3C7"
COLOR_OBJETIVO = "#B45309"

NOTA_SINTETICA = (
    "Nota: Simulación didáctica con datos sintéticos (1 variable ajustable: nivel Roughing II en 330–380 mm; "
    "incertidumbre estimada mediante GP RBF + WhiteKernel). No reproduce los datos reales de planta del artículo."
)


def _configurar_estilo() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.2,
            "axes.titlesize": 12.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.8,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.6,
            "ytick.labelsize": 9.6,
            "legend.fontsize": 9.2,
            "figure.facecolor": "white",
            "axes.facecolor": "#FFFFFF",
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
        }
    )


def graficar_fig7_trayectorias(res: ResultadoSimulacion, ruta_salida: Path) -> None:
    """
    Gráfico inspirado en la Figura 7 (datos sintéticos):
    Trayectorias del nivel de pulpa en Roughing II (330–380 mm) para ambas políticas
    comparadas, con incertidumbre predictiva del GP en el eje secundario, zonas de
    perturbación oculta y panel inferior de acciones discretas aplicadas ΔL (mm).
    """
    df_ref = res.df_referencia
    df_sin = res.df_sin_incertidumbre
    df_con = res.df_con_incertidumbre
    x = df_sin["muestra"].to_numpy()
    u_vals = df_con["incertidumbre_u"].to_numpy()

    fig, (ax1, ax_act) = plt.subplots(
        2,
        1,
        figsize=(13.2, 8.0),
        sharex=True,
        gridspec_kw={"height_ratios": [3.1, 1.2], "hspace": 0.14},
    )

    # Banda operativa estricta 330–380 mm
    ax1.axhspan(
        NIVEL_MIN_MM,
        NIVEL_MAX_MM,
        color="#F8FAFC",
        alpha=0.95,
        zorder=0,
        label="Rango permitido Roughing II (330–380 mm)",
    )
    ax1.axhline(NIVEL_MIN_MM, color="#94A3B8", linestyle=":", linewidth=1.0, zorder=1)
    ax1.axhline(NIVEL_MAX_MM, color="#94A3B8", linestyle=":", linewidth=1.0, zorder=1)

    # Sombreado y etiquetas de las perturbaciones sintéticas ocultas
    for clave, (ini, fin) in res.ventanas_perturbacion.items():
        x0, x1 = ini + 0.5, fin + 2.5
        ax1.axvspan(x0, x1, color=COLOR_PERTURBACION, alpha=0.55, zorder=0)
        ax_act.axvspan(x0, x1, color=COLOR_PERTURBACION, alpha=0.55, zorder=0)
        ax1.text(
            0.5 * (x0 + x1),
            385.8,
            f"Perturbación sintética {clave}",
            ha="center",
            va="top",
            fontsize=8.9,
            fontweight="bold",
            color="#92400E",
            bbox=dict(
                boxstyle="round,pad=0.24",
                facecolor="#FFFBEB",
                edgecolor="#F59E0B",
                linewidth=0.9,
            ),
            zorder=8,
        )

    # Trayectoria sintética de referencia (contexto)
    ax1.plot(
        x,
        df_ref["nivel_r2"],
        color=COLOR_REF_SINTETICA,
        linestyle="--",
        linewidth=1.5,
        alpha=0.72,
        label="Trayectoria sintética de referencia",
        zorder=3,
    )

    # Las dos políticas comparadas
    ax1.plot(
        x,
        df_sin["nivel_r2"],
        color=COLOR_SIN_U,
        linestyle="-",
        linewidth=1.9,
        marker="^",
        markersize=4.3,
        alpha=0.90,
        label="PoliticaReferenciaSinIncertidumbre (sin GP)",
        zorder=5,
    )
    ax1.plot(
        x,
        df_con["nivel_r2"],
        color=COLOR_CON_U,
        linestyle="-",
        linewidth=2.3,
        marker="s",
        markersize=4.0,
        label="PoliticaConIncertidumbre (inspirada en FlotGAIL)",
        zorder=6,
    )

    ax1.set_ylabel("Nivel de pulpa en Roughing II (mm)", color="#1E293B", fontweight="bold")
    ax1.set_ylim(326, 388)
    ax1.grid(True, axis="both", alpha=0.75)

    # Eje secundario: incertidumbre predictiva del GP (RBF + WhiteKernel)
    ax2 = ax1.twinx()
    ax2.plot(
        x,
        u_vals,
        color=COLOR_INCERTIDUMBRE,
        linestyle="-.",
        linewidth=1.6,
        alpha=0.90,
        label="Incertidumbre predictiva GP (desv. est.)",
        zorder=4,
    )
    ax2.fill_between(x, 0.0, u_vals, color=COLOR_INCERTIDUMBRE, alpha=0.10, zorder=2)
    ax2.axhline(
        res.umbral_incertidumbre,
        color=COLOR_INCERTIDUMBRE,
        linestyle=":",
        linewidth=1.4,
        alpha=0.95,
        label=f"Umbral configurable ($u_{{th}} = {res.umbral_incertidumbre:.2f}$)",
        zorder=4,
    )
    u_tope = max(1.35, float(np.max(u_vals)) * 1.25, res.umbral_incertidumbre * 1.35)
    ax2.set_ylim(0.0, u_tope)
    ax2.set_ylabel(
        "Incertidumbre estimada $u$ (GP std)",
        color=COLOR_INCERTIDUMBRE,
        fontweight="bold",
    )
    ax2.tick_params(axis="y", colors=COLOR_INCERTIDUMBRE)

    # Eje superior en horas
    ax_top = ax1.twiny()
    ax_top.set_xlim(ax1.get_xlim())
    ticks_m = np.linspace(1, len(x), 7, dtype=int)
    ax_top.set_xticks(ticks_m)
    ax_top.set_xticklabels(
        [f"{(m - 1) * INTERVALO_MINUTOS / 60.0:.1f} h" for m in ticks_m]
    )
    ax_top.set_xlabel("Tiempo simulado (intervalos de 12 min)", fontsize=9.6, color="#475569")

    # Leyenda unificada debajo de toda la figura
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(
        h1 + h2,
        l1 + l2,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.98,
    )

    # Panel inferior: acciones discretas aplicadas ΔL (mm)
    ancho = 0.37
    ax_act.bar(
        x - ancho / 2,
        df_sin["accion_mm"],
        width=ancho,
        color=COLOR_SIN_U,
        alpha=0.82,
        label="ΔL PoliticaReferenciaSinIncertidumbre",
        zorder=3,
    )
    ax_act.bar(
        x + ancho / 2,
        df_con["accion_mm"],
        width=ancho,
        color=COLOR_CON_U,
        alpha=0.90,
        label="ΔL PoliticaConIncertidumbre (acotada a ±10/0 mm si u > umbral)",
        zorder=4,
    )
    ax_act.axhline(0, color="#64748B", linewidth=0.9)
    ax_act.axhline(10, color=COLOR_CON_U, linestyle=":", linewidth=0.85, alpha=0.65)
    ax_act.axhline(-10, color=COLOR_CON_U, linestyle=":", linewidth=0.85, alpha=0.65)
    ax_act.set_ylabel("Ajuste $\\Delta L$ (mm)", fontweight="bold")
    ax_act.set_xlabel(
        f"Muestra de prueba (k = 1, ..., {len(x)}; intervalo = {INTERVALO_MINUTOS} min; semilla = {res.seed})",
        fontweight="bold",
    )
    ax_act.set_yticks([-40, -20, -10, 0, 10, 20, 40])
    ax_act.set_ylim(-45, 45)
    ax_act.set_xlim(0.2, len(x) + 0.8)
    ax_act.grid(True, axis="y", alpha=0.75)
    ax_act.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", framealpha=0.93)

    fig.suptitle(
        "Inspirado en Fig. 7 (Datos Sintéticos) — Nivel de Pulpa en Roughing II e Incertidumbre Estimada (GP)",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
        color="#0F172A",
    )
    fig.text(
        0.5,
        -0.015,
        NOTA_SINTETICA,
        ha="center",
        va="top",
        fontsize=8.6,
        color="#475569",
        style="italic",
    )

    fig.subplots_adjust(bottom=0.17, top=0.90)
    fig.savefig(ruta_salida, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _graficar_distribucion_comparativa(
    valores_sin_u: np.ndarray,
    valores_con_u: np.ndarray,
    titulo: str,
    etiqueta_x: str,
    ruta_salida: Path,
    seed: int,
    linea_objetivo: float | None = None,
    etiqueta_objetivo: str | None = None,
    mostrar_cumplimiento: bool = False,
) -> None:
    """Genera una figura de distribución (KDE + histograma + boxplot) para ambas políticas."""
    arr_sin = valores_sin_u[np.isfinite(valores_sin_u)]
    arr_con = valores_con_u[np.isfinite(valores_con_u)]

    fig, (ax_kde, ax_box) = plt.subplots(
        2,
        1,
        figsize=(10.8, 6.8),
        sharex=True,
        gridspec_kw={"height_ratios": [2.8, 1.15], "hspace": 0.12},
    )

    todos = np.concatenate([arr_sin, arr_con])
    margen = 0.18 * max(float(np.max(todos) - np.min(todos)), 0.5)
    x_min = float(np.min(todos) - margen)
    x_max = float(np.max(todos) + margen)
    if linea_objetivo is not None:
        x_min = min(x_min, linea_objetivo - 0.35)
    x_grid = np.linspace(x_min, x_max, 400)
    bins = np.linspace(x_min, x_max, 22)

    if linea_objetivo is not None:
        ax_kde.axvspan(x_min, linea_objetivo, color="#FEE2E2", alpha=0.42, zorder=0)
        ax_box.axvspan(x_min, linea_objetivo, color="#FEE2E2", alpha=0.42, zorder=0)
        ax_kde.axvline(
            linea_objetivo,
            color=COLOR_OBJETIVO,
            linestyle="--",
            linewidth=2.0,
            label=etiqueta_objetivo or f"Referencia = {linea_objetivo:.1f} %",
            zorder=5,
        )
        ax_box.axvline(
            linea_objetivo,
            color=COLOR_OBJETIVO,
            linestyle="--",
            linewidth=2.0,
            zorder=5,
        )

    series = [
        ("PoliticaReferenciaSinIncertidumbre", arr_sin, COLOR_SIN_U, "-."),
        ("PoliticaConIncertidumbre", arr_con, COLOR_CON_U, "-"),
    ]
    for nombre, arr, color, ls in series:
        media = float(np.mean(arr))
        std = float(np.std(arr, ddof=1))
        if mostrar_cumplimiento and linea_objetivo is not None:
            cumpl = float(np.mean(arr >= linea_objetivo) * 100.0)
            etiqueta = f"{nombre} ($\\mu={media:.2f}\\%$, $\\sigma={std:.2f}\\%$, $\\geq 9\\%$: {cumpl:.1f}%)"
        else:
            etiqueta = f"{nombre} ($\\mu={media:.2f}\\%$, $\\sigma={std:.2f}\\%$)"

        ax_kde.hist(
            arr,
            bins=bins,
            density=True,
            color=color,
            alpha=0.18,
            edgecolor=color,
            linewidth=0.65,
            zorder=2,
        )
        if np.std(arr) > 1e-6:
            kde = gaussian_kde(arr)
            ax_kde.plot(
                x_grid,
                kde(x_grid),
                color=color,
                linestyle=ls,
                linewidth=2.4,
                label=etiqueta,
                zorder=4,
            )
        ax_kde.axvline(media, color=color, linestyle=":", linewidth=1.35, alpha=0.85, zorder=3)

    ax_kde.set_ylabel("Densidad de probabilidad", fontweight="bold")
    ax_kde.set_title(titulo, pad=12, color="#0F172A")
    ax_kde.grid(True, alpha=0.7)
    ax_kde.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.96,
    )

    datos_box = [arr_con, arr_sin]
    etiquetas_box = ["Con incertidumbre\n(inspirada FlotGAIL)", "Sin incertidumbre\n(referencia)"]
    colores_box = [COLOR_CON_U, COLOR_SIN_U]

    bp = ax_box.boxplot(
        datos_box,
        orientation="horizontal",
        positions=[1, 2],
        widths=0.50,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="#0F172A", markersize=5.5),
        medianprops=dict(color="#0F172A", linewidth=1.8),
        whiskerprops=dict(linewidth=1.2, color="#475569"),
        capprops=dict(linewidth=1.2, color="#475569"),
        flierprops=dict(marker="o", markersize=4, alpha=0.6),
    )

    rng_jitter = np.random.default_rng(seed)
    for idx, (patch, arr, col) in enumerate(zip(bp["boxes"], datos_box, colores_box), start=1):
        patch.set_facecolor(col)
        patch.set_alpha(0.35)
        patch.set_edgecolor(col)
        patch.set_linewidth(1.5)
        y_pts = idx + rng_jitter.uniform(-0.14, 0.14, size=len(arr))
        ax_box.scatter(arr, y_pts, color=col, s=15, alpha=0.68, zorder=4)

    ax_box.set_yticks([1, 2])
    ax_box.set_yticklabels(etiquetas_box, fontweight="bold")
    ax_box.set_xlabel(etiqueta_x, fontweight="bold")
    ax_box.set_xlim(x_min, x_max)
    ax_box.grid(True, axis="x", alpha=0.7)

    fig.text(
        0.5,
        -0.015,
        NOTA_SINTETICA,
        ha="center",
        va="top",
        fontsize=8.4,
        color="#475569",
        style="italic",
    )

    fig.savefig(ruta_salida, dpi=300, bbox_inches="tight")
    plt.close(fig)


def graficar_fig8_ley(res: ResultadoSimulacion, ruta_salida: Path) -> None:
    """Gráfico inspirado en la Figura 8 (datos sintéticos): distribución de ley g_hat (%)."""
    _graficar_distribucion_comparativa(
        valores_sin_u=res.df_sin_incertidumbre["ley_concentrado"].to_numpy(),
        valores_con_u=res.df_con_incertidumbre["ley_concentrado"].to_numpy(),
        titulo="Inspirado en Fig. 8 (Datos Sintéticos) — Distribución de Ley de Concentrado $\\hat{g} = (\\hat{g}_{r1} + \\hat{g}_{r2})/2$",
        etiqueta_x="Ley de concentrado $\\hat{g}$ (%)",
        ruta_salida=ruta_salida,
        seed=res.seed,
        linea_objetivo=LEY_OBJETIVO_MIN,
        etiqueta_objetivo="Línea de referencia del artículo ($\\hat{g} \\geq 9.0\\%$)",
        mostrar_cumplimiento=True,
    )


def graficar_fig9_recuperacion(res: ResultadoSimulacion, ruta_salida: Path) -> None:
    """Gráfico inspirado en la Figura 9 (datos sintéticos): distribución de recuperación r_hat (%)."""
    _graficar_distribucion_comparativa(
        valores_sin_u=res.df_sin_incertidumbre["recuperacion"].to_numpy(),
        valores_con_u=res.df_con_incertidumbre["recuperacion"].to_numpy(),
        titulo="Inspirado en Fig. 9 (Datos Sintéticos) — Distribución de Recuperación Teórica $\\hat{r}$",
        etiqueta_x="Recuperación teórica $\\hat{r}$ (%)",
        ruta_salida=ruta_salida,
        seed=res.seed,
        linea_objetivo=None,
        mostrar_cumplimiento=False,
    )


def generar_todos_los_graficos(
    res: ResultadoSimulacion | None = None,
    carpeta_salida: str | os.PathLike = "resultados",
) -> Tuple[ResultadoSimulacion, List[Path]]:
    """Ejecuta (si no se entrega) la simulación sintética y guarda las 3 figuras PNG a 300 DPI."""
    _configurar_estilo()
    if res is None:
        res = ejecutar_simulacion_didactica(seed=SEMILLA_DEFECTO)

    directorio = Path(carpeta_salida)
    directorio.mkdir(parents=True, exist_ok=True)

    ruta_fig7 = directorio / "fig7_trayectorias_incertidumbre.png"
    ruta_fig8 = directorio / "fig8_distribucion_ley.png"
    ruta_fig9 = directorio / "fig9_distribucion_recuperacion.png"

    graficar_fig7_trayectorias(res, ruta_fig7)
    graficar_fig8_ley(res, ruta_fig8)
    graficar_fig9_recuperacion(res, ruta_fig9)

    return res, [ruta_fig7, ruta_fig8, ruta_fig9]


def imprimir_resumen_consola(res: ResultadoSimulacion, rutas: List[Path]) -> None:
    """Imprime las métricas sintéticas, definiciones matemáticas y tablas de referencia del paper."""
    sep = "=" * 108
    sub = "-" * 108

    print("\n" + sep)
    print("  SIMULACIÓN DIDÁCTICA INSPIRADA EN FLOTGAIL (DATOS SINTÉTICOS — NO DATOS REALES DE PLANTA)")
    print(sep)
    print(
        f"  Semilla: {res.seed} | Muestras de prueba: {len(res.df_con_incertidumbre)} (12 min c/u) | "
        f"Nivel acotado: [{NIVEL_MIN_MM:.0f}, {NIVEL_MAX_MM:.0f}] mm"
    )
    print(
        f"  Estimador GP (aprox. didáctica, no BNN): {res.estimador_gp.kernel_ajustado} "
        f"(entrenado con {res.estimador_gp.n_muestras_entrenamiento} transiciones nominales)"
    )
    u_serie = res.df_con_incertidumbre["incertidumbre_u"]
    print(
        f"  Incertidumbre GP u: min={u_serie.min():.3f} | mediana={u_serie.median():.3f} | "
        f"max={u_serie.max():.3f} | umbral={res.umbral_incertidumbre:.2f}"
    )

    print("\n" + sub)
    print("  A) MÉTRICAS CALCULADAS POR LA SIMULACIÓN SINTÉTICA (comparadas contra trayectoria sintética de referencia)")
    print(sub)
    print(res.tabla_metricas_sinteticas.to_string(index=False))

    print("\n  Definiciones exactas usadas en la simulación sintética:")
    print("   - d_JS (acciones): Distancia de Jensen-Shannon (base 2, rango [0, 1]) calculada con")
    print("     scipy.spatial.distance.jensenshannon sobre las distribuciones de frecuencia discreta de las")
    print("     9 acciones {-40, -30, -20, -10, 0, +10, +20, +30, +40} mm (suavizado de Laplace = 1e-9).")
    print("   - RMSE acciones (mm): Raíz del error cuadrático medio entre ΔL_t de cada política y ΔL_t de referencia.")
    print("   - RMSE nivel (mm): Raíz del error cuadrático medio entre el nivel resultante L_t y L_t de referencia.")
    print("   - MAPE nivel (%): Error porcentual absoluto medio sobre L_t ∈ [330, 380] mm (siempre > 0).")
    print("   - MAPE acc. ≠0 (%): MAPE sobre ΔL_t restringido a los pasos donde ΔL_t de referencia ≠ 0 (evita /0).")

    print("\n" + sub)
    print("  B) VALORES PUBLICADOS EN EL ARTÍCULO (Wang et al., Minerals Engineering 2022) — SOLO REFERENCIA")
    print(sub)
    print("  [Tabla 4 — Métricas de imitación reportadas en planta real]")
    print(res.tablas_articulo["tabla_4"].to_string(index=False))
    print("\n  [Tabla 5 — Ley media de concentrado reportada (requisito ≥ 9 %)]")
    print(res.tablas_articulo["tabla_5"].to_string(index=False))
    print("\n  [Tabla 6 — Recuperación teórica media y desviación estándar reportadas]")
    print(res.tablas_articulo["tabla_6"].to_string(index=False))

    print("\n" + sub)
    print("  Gráficos sintéticos guardados en alta resolución (300 DPI):")
    for r in rutas:
        print(f"    -> {r.resolve()}")
    print(sep + "\n")


if __name__ == "__main__":
    resultado, archivos = generar_todos_los_graficos()
    imprimir_resumen_consola(resultado, archivos)
