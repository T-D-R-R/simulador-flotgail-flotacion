"""
app_demo.py
===========
Aplicación interactiva en Streamlit para la simulación didáctica inspirada en:
    "FlotGAIL: An operational adjustment framework for flotation circuits using
    generative adversarial imitation learning" (Minerals Engineering, 2022).

Ejecución:
    python -m streamlit run app_demo.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import gaussian_kde
import streamlit as st
import streamlit.components.v1 as components

from generar_graficos import (
    COLOR_CON_U,
    COLOR_INCERTIDUMBRE,
    COLOR_REF_SINTETICA,
    COLOR_SIN_U,
    generar_todos_los_graficos,
)
from modelos_control import ResultadoSimulacion, ejecutar_simulacion_didactica
from simulador_planta import (
    INTERVALO_MINUTOS,
    LEY_OBJETIVO_MIN,
    NIVEL_MAX_MM,
    NIVEL_MIN_MM,
    NUM_MUESTRAS_PRUEBA,
    SEMILLA_DEFECTO,
)

st.set_page_config(
    page_title="Simulación Didáctica Inspirada en FlotGAIL",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

VALORES_DEFECTO = {
    "seed": SEMILLA_DEFECTO,
    "intensidad_perturbacion": 1.0,
    "factor_escala_incertidumbre": 1.0,
    "umbral_incertidumbre": 0.62,
    "umbral_mantener_cero": 0.90,
}


def _inicializar_estado() -> None:
    for clave, valor in VALORES_DEFECTO.items():
        if clave not in st.session_state:
            st.session_state[clave] = valor


def _reiniciar_valores() -> None:
    for clave, valor in VALORES_DEFECTO.items():
        st.session_state[clave] = valor


@st.cache_data(show_spinner="Entrenando modelo sustituto GP (RBF + WhiteKernel) y ejecutando simulación sintética...")
def correr_simulacion_cacheada(
    seed: int,
    intensidad_perturbacion: float,
    factor_escala_incertidumbre: float,
    umbral_incertidumbre: float,
    umbral_mantener_cero: float,
) -> ResultadoSimulacion:
    return ejecutar_simulacion_didactica(
        seed=seed,
        n_muestras=NUM_MUESTRAS_PRUEBA,
        umbral_incertidumbre=umbral_incertidumbre,
        umbral_mantener_cero=umbral_mantener_cero,
        intensidad_perturbacion=intensidad_perturbacion,
        factor_escala_incertidumbre=factor_escala_incertidumbre,
    )


def crear_figura_trayectorias_plotly(res: ResultadoSimulacion) -> go.Figure:
    """Construye gráfico interactivo inspirado en Fig. 7 (datos sintéticos)."""
    df_ref = res.df_referencia
    df_sin = res.df_sin_incertidumbre
    df_con = res.df_con_incertidumbre
    x = df_sin["muestra"]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.68, 0.32],
        specs=[[{"secondary_y": True}], [{"secondary_y": False}]],
        subplot_titles=(
            "Nivel de Pulpa en Roughing II (330–380 mm) e Incertidumbre Predictiva del GP (Datos Sintéticos)",
            "Acciones Discretas Aplicadas ΔL ∈ {-40, ..., +40} mm (Acotadas a {-10, 0, +10} mm cuando u > umbral)",
        ),
    )

    # Rango permitido 330–380 mm
    fig.add_hrect(
        y0=NIVEL_MIN_MM,
        y1=NIVEL_MAX_MM,
        fillcolor="rgba(148, 163, 184, 0.12)",
        line_width=0,
        row=1,
        col=1,
    )

    # Sombreado de perturbaciones ocultas sintéticas
    for clave, (ini, fin) in res.ventanas_perturbacion.items():
        x0, x1 = ini + 0.5, fin + 2.5
        for r in (1, 2):
            fig.add_vrect(
                x0=x0,
                x1=x1,
                fillcolor="rgba(245, 158, 11, 0.16)",
                line_width=0,
                row=r,
                col=1,
            )
        fig.add_annotation(
            x=0.5 * (x0 + x1),
            y=385.5,
            text=f"<b>Perturb. {clave}</b>",
            showarrow=False,
            font=dict(color="#92400E", size=11),
            bgcolor="#FFFBEB",
            bordercolor="#F59E0B",
            borderwidth=1,
            row=1,
            col=1,
        )

    # Trayectoria sintética de referencia
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df_ref["nivel_r2"],
            name="Trayectoria sintética de referencia",
            mode="lines",
            line=dict(color=COLOR_REF_SINTETICA, width=1.6, dash="dash"),
            hovertemplate="Muestra %{x}<br>Ref. sintética: %{y:.1f} mm<extra></extra>",
        ),
        row=1,
        col=1,
        secondary_y=False,
    )

    # Política sin incertidumbre
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df_sin["nivel_r2"],
            name="PoliticaReferenciaSinIncertidumbre",
            mode="lines+markers",
            line=dict(color=COLOR_SIN_U, width=2.0),
            marker=dict(size=6, symbol="triangle-up"),
            customdata=df_sin[["accion_mm", "ley_concentrado", "recuperacion"]],
            hovertemplate=(
                "Muestra %{x}<br>Sin incertidumbre: %{y:.1f} mm<br>"
                "Acción: %{customdata[0]:+.0f} mm<br>"
                "Ley: %{customdata[1]:.2f}% | Recup.: %{customdata[2]:.2f}%<extra></extra>"
            ),
        ),
        row=1,
        col=1,
        secondary_y=False,
    )

    # Política con incertidumbre
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df_con["nivel_r2"],
            name="PoliticaConIncertidumbre",
            mode="lines+markers",
            line=dict(color=COLOR_CON_U, width=2.6),
            marker=dict(size=5.5, symbol="square"),
            customdata=df_con[
                ["accion_base_mm", "accion_mm", "incertidumbre_u", "umbral_superado", "ley_concentrado", "recuperacion"]
            ],
            hovertemplate=(
                "Muestra %{x}<br>Con incertidumbre: %{y:.1f} mm<br>"
                "Acción base: %{customdata[0]:+.0f} mm → Aplicada: %{customdata[1]:+.0f} mm<br>"
                "u (GP): %{customdata[2]:.3f} | u > umbral: %{customdata[3]}<br>"
                "Ley: %{customdata[4]:.2f}% | Recup.: %{customdata[5]:.2f}%<extra></extra>"
            ),
        ),
        row=1,
        col=1,
        secondary_y=False,
    )

    # Incertidumbre GP en eje secundario
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df_con["incertidumbre_u"],
            name="Incertidumbre predictiva GP (u)",
            mode="lines",
            line=dict(color=COLOR_INCERTIDUMBRE, width=1.8, dash="dot"),
            fill="tozeroy",
            fillcolor="rgba(124, 58, 237, 0.10)",
            hovertemplate="Muestra %{x}<br>Incertidumbre GP u: %{y:.3f}<extra></extra>",
        ),
        row=1,
        col=1,
        secondary_y=True,
    )
    fig.add_trace(
        go.Scatter(
            x=[int(x.min()), int(x.max())],
            y=[res.umbral_incertidumbre, res.umbral_incertidumbre],
            name=f"Umbral u_th = {res.umbral_incertidumbre:.2f}",
            mode="lines",
            line=dict(color=COLOR_INCERTIDUMBRE, width=1.4, dash="dash"),
            hoverinfo="skip",
        ),
        row=1,
        col=1,
        secondary_y=True,
    )

    # Panel inferior: acciones discretas aplicadas
    fig.add_trace(
        go.Bar(
            x=x,
            y=df_sin["accion_mm"],
            name="ΔL Sin incertidumbre",
            marker_color=COLOR_SIN_U,
            opacity=0.78,
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=x,
            y=df_con["accion_mm"],
            name="ΔL Con incertidumbre",
            marker_color=COLOR_CON_U,
            opacity=0.90,
        ),
        row=2,
        col=1,
    )

    # Marcar muestras donde u superó el umbral y modificó la acción
    df_mod = df_con[df_con["accion_modificada_por_u"]]
    if not df_mod.empty:
        fig.add_trace(
            go.Scatter(
                x=df_mod["muestra"],
                y=df_mod["accion_mm"],
                mode="markers",
                name="Acción limitada por u > umbral",
                marker=dict(
                    symbol="diamond",
                    size=9,
                    color="#F59E0B",
                    line=dict(color="#78350F", width=1.2),
                ),
                customdata=df_mod[["accion_base_mm", "incertidumbre_u"]],
                hovertemplate=(
                    "Muestra %{x}: Acción reducida de %{customdata[0]:+.0f} mm a %{y:+.0f} mm "
                    "(u = %{customdata[1]:.3f})<extra></extra>"
                ),
            ),
            row=2,
            col=1,
        )

    u_max_eje = max(
        1.35,
        float(df_con["incertidumbre_u"].max()) * 1.22,
        res.umbral_incertidumbre * 1.35,
    )
    fig.update_yaxes(
        title_text="Nivel Roughing II (mm)", range=[326, 388], row=1, col=1, secondary_y=False
    )
    fig.update_yaxes(
        title_text="Incertidumbre GP u",
        range=[0.0, u_max_eje],
        title_font=dict(color=COLOR_INCERTIDUMBRE),
        tickfont=dict(color=COLOR_INCERTIDUMBRE),
        row=1,
        col=1,
        secondary_y=True,
    )
    fig.update_yaxes(title_text="Ajuste ΔL (mm)", range=[-45, 45], row=2, col=1)
    fig.update_xaxes(
        title_text=f"Muestra de prueba (intervalos de {INTERVALO_MINUTOS} min)", row=2, col=1
    )

    fig.update_layout(
        height=650,
        barmode="group",
        hovermode="x unified",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="center", x=0.5),
        margin=dict(l=55, r=55, t=85, b=45),
    )
    return fig


def crear_figura_distribucion_plotly(
    res: ResultadoSimulacion,
    columna: str,
    titulo: str,
    etiqueta_x: str,
    linea_objetivo: float | None = None,
) -> go.Figure:
    """Construye gráficos interactivos de distribución (KDE + histograma + boxplot) para ambas políticas."""
    arr_sin = res.df_sin_incertidumbre[columna].to_numpy()
    arr_con = res.df_con_incertidumbre[columna].to_numpy()
    arr_sin = arr_sin[np.isfinite(arr_sin)]
    arr_con = arr_con[np.isfinite(arr_con)]

    todos = np.concatenate([arr_sin, arr_con])
    margen = 0.16 * max(float(np.max(todos) - np.min(todos)), 0.5)
    x_min = float(np.min(todos) - margen)
    x_max = float(np.max(todos) + margen)
    if linea_objetivo is not None:
        x_min = min(x_min, linea_objetivo - 0.30)
    x_grid = np.linspace(x_min, x_max, 250)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.68, 0.32],
    )

    if linea_objetivo is not None:
        for r in (1, 2):
            fig.add_vrect(
                x0=x_min,
                x1=linea_objetivo,
                fillcolor="rgba(239, 68, 68, 0.10)",
                line_width=0,
                row=r,
                col=1,
            )
            fig.add_vline(
                x=linea_objetivo,
                line_dash="dash",
                line_color="#B45309",
                line_width=2,
                row=r,
                col=1,
            )

    for nombre, arr, color, dash in [
        ("PoliticaReferenciaSinIncertidumbre", arr_sin, COLOR_SIN_U, "dashdot"),
        ("PoliticaConIncertidumbre", arr_con, COLOR_CON_U, "solid"),
    ]:
        fig.add_trace(
            go.Histogram(
                x=arr,
                histnorm="probability density",
                marker_color=color,
                opacity=0.18,
                nbinsx=18,
                showlegend=False,
            ),
            row=1,
            col=1,
        )
        if np.std(arr) > 1e-6:
            kde = gaussian_kde(arr)
            fig.add_trace(
                go.Scatter(
                    x=x_grid,
                    y=kde(x_grid),
                    mode="lines",
                    name=f"{nombre} (μ={np.mean(arr):.2f}%, σ={np.std(arr, ddof=1):.2f}%)",
                    line=dict(color=color, width=2.4, dash=dash),
                ),
                row=1,
                col=1,
            )
        fig.add_trace(
            go.Box(
                x=arr,
                name="Con incertidumbre" if "Con" in nombre else "Sin incertidumbre",
                marker_color=color,
                boxmean="sd",
                showlegend=False,
            ),
            row=2,
            col=1,
        )

    fig.update_yaxes(title_text="Densidad", row=1, col=1)
    fig.update_xaxes(title_text=etiqueta_x, range=[x_min, x_max], row=2, col=1)
    fig.update_layout(
        title=titulo,
        height=460,
        barmode="overlay",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
        margin=dict(l=45, r=25, t=55, b=85),
    )
    return fig


def construir_reproductor_html_animado(res: ResultadoSimulacion) -> str:
    """
    Construye un reproductor HTML5/Canvas + Chart.js animado para el turno de 12 horas
    (60 pasos de 12 min), alimentado 100 % con las trayectorias, incertidumbres del GP
    (RBF + WhiteKernel) y leyes/recuperaciones (Ecs. 23 y 24) calculadas en Python.
    """
    df_con = res.df_con_incertidumbre
    df_sin = res.df_sin_incertidumbre
    df_ref = res.df_referencia

    payload = {
        "n_steps": int(len(df_con)),
        "seed": int(res.seed),
        "umbral_u": round(float(res.umbral_incertidumbre), 3),
        "kernel_gp": res.estimador_gp.kernel_ajustado,
        "labels": [f"{t / 60.0:.1f}h" for t in df_con["tiempo_min"].tolist()],
        "muestra": [int(m) for m in df_con["muestra"].tolist()],
        "nivel_con_u": [round(float(v), 2) for v in df_con["nivel_r2"].tolist()],
        "nivel_sin_u": [round(float(v), 2) for v in df_sin["nivel_r2"].tolist()],
        "nivel_ref": [round(float(v), 2) for v in df_ref["nivel_r2"].tolist()],
        "accion_con_u": [int(round(v)) for v in df_con["accion_mm"].tolist()],
        "accion_base_con_u": [int(round(v)) for v in df_con["accion_base_mm"].tolist()],
        "accion_sin_u": [int(round(v)) for v in df_sin["accion_mm"].tolist()],
        "incertidumbre_u": [round(float(v), 3) for v in df_con["incertidumbre_u"].tolist()],
        "umbral_superado": [bool(v) for v in df_con["umbral_superado"].tolist()],
        "ley_con_u": [round(float(v), 2) for v in df_con["ley_concentrado"].tolist()],
        "ley_sin_u": [round(float(v), 2) for v in df_sin["ley_concentrado"].tolist()],
        "rec_con_u": [round(float(v), 2) for v in df_con["recuperacion"].tolist()],
        "rec_sin_u": [round(float(v), 2) for v in df_sin["recuperacion"].tolist()],
        "perturbacion": [round(float(v), 2) for v in df_con["perturbacion_oculta"].tolist()],
        "u_max_eje": round(
            max(
                1.4,
                float(df_con["incertidumbre_u"].max()) * 1.25,
                float(res.umbral_incertidumbre) * 1.35,
            ),
            2,
        ),
    }
    datos_json = json.dumps(payload, ensure_ascii=False)

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: 'Segoe UI', Inter, system-ui, -apple-system, sans-serif;
    background-color: #18181b;
    color: #f4f4f5;
    padding: 14px;
  }}
  .container {{ max-width: 1280px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }}
  .panel {{
    background-color: #27272a;
    border: 1px solid #3f3f46;
    border-radius: 14px;
    padding: 14px 16px;
    box-shadow: 0 4px 14px rgba(0,0,0,0.32);
  }}
  .header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 6px; }}
  .badge {{
    font-size: 11px; font-weight: 600; padding: 3px 9px; border-radius: 999px;
    border: 1px solid #3f3f46;
  }}
  .badge-amber {{ background: rgba(245,158,11,0.16); color: #fbbf24; border-color: rgba(245,158,11,0.35); }}
  .badge-emerald {{ background: rgba(16,185,129,0.15); color: #34d399; border-color: rgba(16,185,129,0.35); }}
  .badge-purple {{ background: rgba(139,92,246,0.16); color: #c4b5fd; border-color: rgba(139,92,246,0.35); }}
  .title {{ font-size: 18px; font-weight: 700; color: #f4f4f5; }}
  .subtitle {{ font-size: 12px; color: #a1a1aa; margin-top: 3px; }}
  .clock-box {{
    display: flex; align-items: center; gap: 14px; background: #18181b;
    border: 1px solid #3f3f46; border-radius: 12px; padding: 10px 14px;
  }}
  .clock-label {{ font-size: 10px; font-weight: 700; text-transform: uppercase; color: #a1a1aa; letter-spacing: 0.05em; }}
  .clock-val {{ font-size: 22px; font-weight: 700; color: #fbbf24; }}
  .clock-sep {{ width: 1px; height: 32px; background: #3f3f46; }}
  .controls {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; }}
  .btn-group {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  button {{
    border: none; cursor: pointer; font-family: inherit; font-weight: 600; font-size: 13px;
    border-radius: 10px; padding: 8px 14px; transition: all 0.15s ease;
  }}
  button:active {{ transform: scale(0.97); }}
  .btn-play {{ background: #34d399; color: #052e16; }}
  .btn-play:hover {{ background: #6ee7b7; }}
  .btn-pause {{ background: #fbbf24; color: #451a03; }}
  .btn-pause:hover {{ background: #fcd34d; }}
  .btn-sec {{ background: #3f3f46; color: #f4f4f5; border: 1px solid #52525b; }}
  .btn-sec:hover {{ background: #52525b; }}
  .speed-wrap {{
    display: inline-flex; background: #18181b; border: 1px solid #3f3f46;
    border-radius: 10px; padding: 3px; gap: 3px;
  }}
  .speed-btn {{
    padding: 5px 10px; font-size: 12px; border-radius: 7px;
    background: transparent; color: #a1a1aa;
  }}
  .speed-btn.active {{ background: #3f3f46; color: #fbbf24; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }}
  @media (max-width: 960px) {{ .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  @media (max-width: 560px) {{ .kpi-grid {{ grid-template-columns: 1fr; }} }}
  .kpi-top {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; }}
  .kpi-label {{ font-size: 11px; font-weight: 700; text-transform: uppercase; color: #a1a1aa; letter-spacing: 0.04em; }}
  .kpi-pill {{ font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 6px; background: #3f3f46; color: #e4e4e7; }}
  .kpi-main {{ margin-top: 6px; display: flex; align-items: baseline; gap: 6px; }}
  .kpi-num {{ font-size: 26px; font-weight: 700; }}
  .kpi-unit {{ font-size: 11.5px; color: #a1a1aa; }}
  .kpi-foot {{
    margin-top: 8px; padding-top: 7px; border-top: 1px solid #3f3f46;
    display: flex; justify-content: space-between; font-size: 11.5px; color: #a1a1aa;
  }}
  .bar-bg {{
    width: 100%; height: 7px; background: #18181b; border: 1px solid #3f3f46;
    border-radius: 999px; overflow: hidden; margin-top: 8px;
  }}
  .bar-fill {{ height: 100%; border-radius: 999px; transition: width 0.25s ease; background: #34d399; }}
  @keyframes pulse-amber {{
    0%, 100% {{ border-color: #d97706; box-shadow: 0 0 0 0 rgba(217,119,6,0.30); }}
    50% {{ border-color: #fbbf24; box-shadow: 0 0 14px 2px rgba(251,191,36,0.28); }}
  }}
  .cautious-glow {{ animation: pulse-amber 1.6s infinite; }}
  .main-grid {{ display: grid; grid-template-columns: 5fr 7fr; gap: 14px; }}
  @media (max-width: 980px) {{ .main-grid {{ grid-template-columns: 1fr; }} }}
  .canvas-box {{
    width: 100%; border-radius: 12px; overflow: hidden;
    border: 1px solid #3f3f46; background: #18181b;
  }}
  canvas {{ display: block; width: 100%; }}
  .stages {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin-top: 10px; text-align: center; }}
  .stage {{ background: #18181b; border: 1px solid #3f3f46; border-radius: 8px; padding: 7px 4px; font-size: 11px; }}
  .stage-active {{ background: rgba(245,158,11,0.14); border-color: #fbbf24; }}
  .chart-wrap {{ height: 215px; width: 100%; position: relative; margin-top: 6px; }}
  .text-emerald {{ color: #34d399; }}
  .text-amber {{ color: #fbbf24; }}
  .text-rose {{ color: #fb7185; }}
  .note-footer {{ font-size: 11px; color: #a1a1aa; text-align: center; padding-top: 2px; }}
</style>
</head>
<body>
<div class="container">

  <!-- Encabezado y Reloj del Turno -->
  <div class="panel header">
    <div>
      <div class="badges">
        <span class="badge badge-amber">Datos 100 % Sintéticos • Simulación Didáctica</span>
        <span class="badge badge-purple">GP (RBF + WhiteKernel) calculado en Python</span>
        <span class="badge badge-emerald">Semilla: {payload["seed"]} • 1 Variable (Roughing II)</span>
      </div>
      <div class="title">Reproducción Automática del Turno de 12 Horas (60 pasos × 12 min)</div>
      <div class="subtitle">
        Todas las curvas, niveles (330–380 mm), incertidumbre GP (u) y leyes/recuperaciones (Ecs. 23–24) provienen directamente del motor Python.
      </div>
    </div>
    <div class="clock-box">
      <div>
        <div class="clock-label">Turno Simulado</div>
        <div><span id="time-hours" class="clock-val">0.0 h</span> <span style="font-size:12px;color:#71717a;">/ 12.0 h</span></div>
      </div>
      <div class="clock-sep"></div>
      <div>
        <div class="clock-label">Muestreo (12 min)</div>
        <div style="font-size:14px;font-weight:700;">Paso <span id="step-count" class="text-emerald">1</span> / {payload["n_steps"]}</div>
      </div>
    </div>
  </div>

  <!-- Barra de Controles -->
  <div class="panel controls">
    <div class="btn-group">
      <button id="btn-toggle" class="btn-play">▶ Iniciar Turno (12h)</button>
      <button id="btn-step" class="btn-sec">⏭ Paso +1</button>
      <button id="btn-end" class="btn-sec">⏩ Ir al final</button>
      <button id="btn-reset" class="btn-sec">↺ Reiniciar</button>
    </div>
    <div class="btn-group" style="font-size:12px;color:#a1a1aa;">
      <span>Velocidad:</span>
      <div class="speed-wrap">
        <button type="button" data-speed="650" class="speed-btn active">1x</button>
        <button type="button" data-speed="300" class="speed-btn">2x</button>
        <button type="button" data-speed="120" class="speed-btn">4x</button>
      </div>
    </div>
  </div>

  <!-- 4 Tarjetas KPI en Tiempo Real -->
  <div class="kpi-grid">
    <div class="panel">
      <div class="kpi-top">
        <span class="kpi-label">Nivel Roughing II</span>
        <span id="kpi-action-badge" class="kpi-pill">ΔL: 0 mm</span>
      </div>
      <div class="kpi-main">
        <span id="kpi-level-con" class="kpi-num text-amber">355</span>
        <span class="kpi-unit">mm (Con u)</span>
      </div>
      <div class="kpi-foot">
        <span>Rango: 330–380 mm</span>
        <span>Sin u: <strong id="kpi-level-sin" style="color:#e4e4e7;">355 mm</strong></span>
      </div>
    </div>

    <div id="uncertainty-card" class="panel">
      <div class="kpi-top">
        <span class="kpi-label">Incertidumbre GP (u)</span>
        <span id="kpi-u-level" class="kpi-pill">BAJA</span>
      </div>
      <div class="kpi-main">
        <span id="kpi-u-val" class="kpi-num">0.30</span>
        <span class="kpi-unit">umbral: {payload["umbral_u"]:.2f}</span>
      </div>
      <div class="bar-bg"><div id="kpi-u-bar" class="bar-fill" style="width:20%;"></div></div>
      <div id="kpi-u-msg" style="font-size:11px;color:#a1a1aa;margin-top:6px;">Régimen nominal del GP.</div>
    </div>

    <div class="panel">
      <div class="kpi-top">
        <span class="kpi-label">Ley Concentrado ĝ (Ec. 23)</span>
        <span class="kpi-pill" style="background:rgba(245,158,11,0.18);color:#fcd34d;">Ref ≥ 9.0%</span>
      </div>
      <div class="kpi-main">
        <span id="kpi-grade-con" class="kpi-num text-emerald">9.50%</span>
        <span class="kpi-unit">Con u</span>
      </div>
      <div class="kpi-foot">
        <span>Prom: <strong id="kpi-grade-con-avg" class="text-emerald">9.50%</strong></span>
        <span>Sin u: <strong id="kpi-grade-sin" class="text-rose">9.50%</strong></span>
      </div>
    </div>

    <div class="panel">
      <div class="kpi-top">
        <span class="kpi-label">Recuperación r̂ (Ec. 24)</span>
        <span class="kpi-pill" style="background:rgba(16,185,129,0.16);color:#6ee7b7;">Sintética</span>
      </div>
      <div class="kpi-main">
        <span id="kpi-rec-con" class="kpi-num text-emerald">87.50%</span>
        <span class="kpi-unit">Con u</span>
      </div>
      <div class="kpi-foot">
        <span>Prom: <strong id="kpi-rec-con-avg" class="text-emerald">87.50%</strong></span>
        <span>Sin u: <strong id="kpi-rec-sin" class="text-rose">87.50%</strong></span>
      </div>
    </div>
  </div>

  <!-- Sección Principal: Celda Roughing II + Gráficas Dinámicas -->
  <div class="main-grid">
    <!-- Celda Animada -->
    <div class="panel" style="display:flex;flex-direction:column;justify-content:space-between;">
      <div>
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px;">
          <div style="font-size:14px;font-weight:700;">Celda Roughing II (Animación en Vivo)</div>
          <span id="system-mode-badge" class="badge badge-emerald">● Modo Nominal</span>
        </div>
        <div style="font-size:11.5px;color:#a1a1aa;margin-bottom:10px;">
          Subir el nivel adelgaza la espuma (más arrastre/recuperación); bajarlo espesa la espuma (mayor selectividad/ley).
        </div>
      </div>

      <div id="canvas-wrapper" class="canvas-box">
        <canvas id="flotationCanvas"></canvas>
      </div>

      <div style="margin-top:10px;padding-top:10px;border-top:1px solid #3f3f46;">
        <div style="font-size:10.5px;font-weight:700;color:#a1a1aa;text-transform:uppercase;">
          Simplificación didáctica: 1 de 4 etapas ajustable (Roughing II)
        </div>
        <div class="stages">
          <div class="stage"><div style="font-weight:700;">Roughing I</div><div style="font-size:10px;color:#a1a1aa;">g_r1 sint.</div></div>
          <div class="stage stage-active"><div style="font-weight:700;color:#fcd34d;">Roughing II</div><div style="font-size:10px;color:#fbbf24;">Ajustable</div></div>
          <div class="stage"><div style="font-weight:700;">Scavenging I</div><div style="font-size:10px;color:#a1a1aa;">Fija</div></div>
          <div class="stage"><div style="font-weight:700;">Scavenging II</div><div style="font-size:10px;color:#a1a1aa;">Relave g_s2</div></div>
        </div>
      </div>
    </div>

    <!-- Dos Gráficas Dinámicas -->
    <div style="display:flex;flex-direction:column;gap:14px;">
      <div class="panel">
        <div style="font-size:14px;font-weight:700;">1. Nivel de Pulpa (330–380 mm) vs. Incertidumbre GP (Inspirado en Fig. 7)</div>
        <div style="font-size:11.5px;color:#a1a1aa;">
          Cuando u (curva ámbar) supera el umbral ({payload["umbral_u"]:.2f}), PoliticaConIncertidumbre acota la acción a {{-10, 0, +10}} mm.
        </div>
        <div class="chart-wrap"><canvas id="chartLevel"></canvas></div>
      </div>

      <div class="panel">
        <div style="font-size:14px;font-weight:700;">2. Evolución de Ley de Concentrado ĝ (Ec. 23) y Recuperación r̂ (Ec. 24)</div>
        <div style="font-size:11.5px;color:#a1a1aa;">
          Comparación paso a paso entre PoliticaConIncertidumbre (líneas sólidas) y PoliticaReferenciaSinIncertidumbre (punteadas).
        </div>
        <div class="chart-wrap"><canvas id="chartQuality"></canvas></div>
      </div>
    </div>
  </div>

  <div class="note-footer">
    Ajusta la semilla, intensidad de perturbaciones, escala de incertidumbre o umbral desde la barra lateral de Streamlit para recalcular el GP en Python.
  </div>
</div>

<script>
const SIM = {datos_json};
let idx = 0; // índice 0 .. SIM.n_steps - 1
let isRunning = false;
let timerId = null;
let stepIntervalMs = 650;
let chartLevel = null;
let chartQuality = null;
let visualLevelMm = SIM.nivel_con_u[0];

function sliceUpTo(arr, k) {{ return arr.slice(0, k + 1); }}
function avg(arr) {{ return arr.reduce((a, b) => a + b, 0) / Math.max(arr.length, 1); }}

function initCharts() {{
  if (typeof Chart === 'undefined') return;
  Chart.defaults.color = '#a1a1aa';
  Chart.defaults.borderColor = '#3f3f46';

  const ctxL = document.getElementById('chartLevel').getContext('2d');
  chartLevel = new Chart(ctxL, {{
    type: 'line',
    data: {{
      labels: [SIM.labels[0]],
      datasets: [
        {{
          label: 'Con incertidumbre (mm)',
          data: [SIM.nivel_con_u[0]],
          borderColor: '#34d399',
          borderWidth: 2.5,
          stepped: true,
          pointRadius: 2,
          yAxisID: 'y'
        }},
        {{
          label: 'Sin incertidumbre (mm)',
          data: [SIM.nivel_sin_u[0]],
          borderColor: '#fb7185',
          borderDash: [5, 4],
          borderWidth: 1.9,
          stepped: true,
          pointRadius: 0,
          yAxisID: 'y'
        }},
        {{
          label: 'Incertidumbre GP (u)',
          data: [SIM.incertidumbre_u[0]],
          borderColor: '#fbbf24',
          backgroundColor: 'rgba(251,191,36,0.14)',
          borderWidth: 2,
          fill: true,
          tension: 0.25,
          pointRadius: 0,
          yAxisID: 'y1'
        }},
        {{
          label: 'Umbral u_th',
          data: [SIM.umbral_u],
          borderColor: '#c4b5fd',
          borderDash: [3, 3],
          borderWidth: 1.4,
          pointRadius: 0,
          yAxisID: 'y1'
        }}
      ]
    }},
    options: {{
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      interaction: {{ mode: 'index', intersect: false }},
      plugins: {{ legend: {{ position: 'top', labels: {{ boxWidth: 11, font: {{ size: 10.5 }} }} }} }},
      scales: {{
        x: {{ grid: {{ display: false }}, ticks: {{ maxTicksLimit: 12, font: {{ size: 10 }} }} }},
        y: {{
          type: 'linear', position: 'left', min: 326, max: 384,
          title: {{ display: true, text: 'Nivel (mm)', color: '#d4d4d8', font: {{ size: 10.5 }} }}
        }},
        y1: {{
          type: 'linear', position: 'right', min: 0, max: SIM.u_max_eje,
          grid: {{ drawOnChartArea: false }},
          title: {{ display: true, text: 'GP std (u)', color: '#fbbf24', font: {{ size: 10.5 }} }}
        }}
      }}
    }}
  }});

  const ctxQ = document.getElementById('chartQuality').getContext('2d');
  chartQuality = new Chart(ctxQ, {{
    type: 'line',
    data: {{
      labels: [SIM.labels[0]],
      datasets: [
        {{
          label: 'Ley ĝ Con u (%)',
          data: [SIM.ley_con_u[0]],
          borderColor: '#fbbf24',
          borderWidth: 2.2,
          tension: 0.22,
          pointRadius: 1.5,
          yAxisID: 'yG'
        }},
        {{
          label: 'Ley ĝ Sin u (%)',
          data: [SIM.ley_sin_u[0]],
          borderColor: '#fb7185',
          borderDash: [4, 4],
          borderWidth: 1.6,
          tension: 0.22,
          pointRadius: 0,
          yAxisID: 'yG'
        }},
        {{
          label: 'Recup. r̂ Con u (%)',
          data: [SIM.rec_con_u[0]],
          borderColor: '#34d399',
          borderWidth: 2.2,
          tension: 0.22,
          pointRadius: 1.5,
          yAxisID: 'yR'
        }},
        {{
          label: 'Recup. r̂ Sin u (%)',
          data: [SIM.rec_sin_u[0]],
          borderColor: '#a1a1aa',
          borderDash: [3, 3],
          borderWidth: 1.5,
          tension: 0.22,
          pointRadius: 0,
          yAxisID: 'yR'
        }}
      ]
    }},
    options: {{
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      interaction: {{ mode: 'index', intersect: false }},
      plugins: {{ legend: {{ position: 'top', labels: {{ boxWidth: 11, font: {{ size: 10.5 }} }} }} }},
      scales: {{
        x: {{ grid: {{ display: false }}, ticks: {{ maxTicksLimit: 12, font: {{ size: 10 }} }} }},
        yG: {{
          type: 'linear', position: 'left', min: 8.2, max: 10.4,
          title: {{ display: true, text: 'Ley Cu (%)', color: '#fbbf24', font: {{ size: 10.5 }} }}
        }},
        yR: {{
          type: 'linear', position: 'right', min: 85.5, max: 89.5,
          grid: {{ drawOnChartArea: false }},
          title: {{ display: true, text: 'Recuperación (%)', color: '#34d399', font: {{ size: 10.5 }} }}
        }}
      }}
    }}
  }});
}}

function renderStep(k) {{
  document.getElementById('time-hours').textContent = SIM.labels[k].replace('h', ' h');
  document.getElementById('step-count').textContent = SIM.muestra[k];

  const nivCon = SIM.nivel_con_u[k];
  const nivSin = SIM.nivel_sin_u[k];
  const accBase = SIM.accion_base_con_u[k];
  const accCon = SIM.accion_con_u[k];
  const uVal = SIM.incertidumbre_u[k];
  const sobreUmbral = SIM.umbral_superado[k];

  document.getElementById('kpi-level-con').textContent = nivCon.toFixed(0);
  document.getElementById('kpi-level-sin').textContent = nivSin.toFixed(0) + ' mm';

  const fmtSign = (v) => (v > 0 ? '+' + v : '' + v);
  const badge = document.getElementById('kpi-action-badge');
  if (accBase !== accCon) {{
    badge.textContent = `Base ${{fmtSign(accBase)}} → ${{fmtSign(accCon)}} mm`;
    badge.style.background = 'rgba(245,158,11,0.22)';
    badge.style.color = '#fcd34d';
  }} else {{
    badge.textContent = `ΔL: ${{fmtSign(accCon)}} mm`;
    badge.style.background = '#3f3f46';
    badge.style.color = '#e4e4e7';
  }}

  document.getElementById('kpi-u-val').textContent = uVal.toFixed(3);
  const uPct = Math.min(100, Math.round((uVal / SIM.u_max_eje) * 100));
  const uBar = document.getElementById('kpi-u-bar');
  const uLvl = document.getElementById('kpi-u-level');
  const uMsg = document.getElementById('kpi-u-msg');
  const uCard = document.getElementById('uncertainty-card');
  const modeBadge = document.getElementById('system-mode-badge');

  uBar.style.width = uPct + '%';
  if (sobreUmbral) {{
    uLvl.textContent = 'ALTA (> umbral)';
    uLvl.style.background = 'rgba(245,158,11,0.22)';
    uLvl.style.color = '#fcd34d';
    uBar.style.background = '#fbbf24';
    uMsg.innerHTML = '<strong style="color:#fcd34d;">u &gt; umbral:</strong> acción limitada a {{-10, 0, +10}} mm.';
    uCard.classList.add('cautious-glow');
    modeBadge.textContent = '⚠ Modo Conservador (u > umbral)';
    modeBadge.className = 'badge badge-amber';
  }} else {{
    uLvl.textContent = uVal > SIM.umbral_u * 0.72 ? 'MEDIA' : 'BAJA';
    uLvl.style.background = 'rgba(16,185,129,0.18)';
    uLvl.style.color = '#34d399';
    uBar.style.background = '#34d399';
    uMsg.textContent = 'Estado dentro del soporte nominal del GP.';
    uCard.classList.remove('cautious-glow');
    modeBadge.textContent = '● Modo Nominal';
    modeBadge.className = 'badge badge-emerald';
  }}

  const leyesCon = sliceUpTo(SIM.ley_con_u, k);
  const recsCon = sliceUpTo(SIM.rec_con_u, k);
  document.getElementById('kpi-grade-con').textContent = SIM.ley_con_u[k].toFixed(2) + '%';
  document.getElementById('kpi-grade-con-avg').textContent = avg(leyesCon).toFixed(2) + '%';
  document.getElementById('kpi-grade-sin').textContent = SIM.ley_sin_u[k].toFixed(2) + '%';

  document.getElementById('kpi-rec-con').textContent = SIM.rec_con_u[k].toFixed(2) + '%';
  document.getElementById('kpi-rec-con-avg').textContent = avg(recsCon).toFixed(2) + '%';
  document.getElementById('kpi-rec-sin').textContent = SIM.rec_sin_u[k].toFixed(2) + '%';

  if (chartLevel && chartQuality) {{
    const lbls = sliceUpTo(SIM.labels, k);
    chartLevel.data.labels = lbls;
    chartLevel.data.datasets[0].data = sliceUpTo(SIM.nivel_con_u, k);
    chartLevel.data.datasets[1].data = sliceUpTo(SIM.nivel_sin_u, k);
    chartLevel.data.datasets[2].data = sliceUpTo(SIM.incertidumbre_u, k);
    chartLevel.data.datasets[3].data = lbls.map(() => SIM.umbral_u);
    chartLevel.update();

    chartQuality.data.labels = lbls;
    chartQuality.data.datasets[0].data = leyesCon;
    chartQuality.data.datasets[1].data = sliceUpTo(SIM.ley_sin_u, k);
    chartQuality.data.datasets[2].data = recsCon;
    chartQuality.data.datasets[3].data = sliceUpTo(SIM.rec_sin_u, k);
    chartQuality.update();
  }}
}}

function stepForward() {{
  if (idx >= SIM.n_steps - 1) {{
    pauseSim();
    return;
  }}
  idx++;
  renderStep(idx);
}}

function startSim() {{
  if (idx >= SIM.n_steps - 1) {{
    idx = 0;
    renderStep(idx);
  }}
  isRunning = true;
  const btn = document.getElementById('btn-toggle');
  btn.textContent = '⏸ Pausar Turno';
  btn.className = 'btn-pause';
  clearInterval(timerId);
  timerId = setInterval(stepForward, stepIntervalMs);
}}

function pauseSim() {{
  isRunning = false;
  clearInterval(timerId);
  const btn = document.getElementById('btn-toggle');
  btn.textContent = idx >= SIM.n_steps - 1 ? '▶ Repetir Turno (12h)' : '▶ Reanudar Turno';
  btn.className = 'btn-play';
}}

document.getElementById('btn-toggle').addEventListener('click', () => {{
  if (isRunning) pauseSim();
  else startSim();
}});
document.getElementById('btn-step').addEventListener('click', () => {{
  pauseSim();
  stepForward();
}});
document.getElementById('btn-end').addEventListener('click', () => {{
  pauseSim();
  idx = SIM.n_steps - 1;
  renderStep(idx);
}});
document.getElementById('btn-reset').addEventListener('click', () => {{
  pauseSim();
  idx = 0;
  document.getElementById('btn-toggle').textContent = '▶ Iniciar Turno (12h)';
  renderStep(0);
}});

document.querySelectorAll('.speed-btn').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('.speed-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    stepIntervalMs = parseInt(btn.getAttribute('data-speed'), 10);
    if (isRunning) {{
      clearInterval(timerId);
      timerId = setInterval(stepForward, stepIntervalMs);
    }}
  }});
}});

// Animación de la celda Roughing II en Canvas
const canvas = document.getElementById('flotationCanvas');
const ctx = canvas.getContext('2d');
let bubbles = Array.from({{ length: 44 }}, () => ({{
  x: Math.random(), y: Math.random(),
  r: 2.3 + Math.random() * 3.8,
  speed: 0.0035 + Math.random() * 0.005,
  copper: Math.random() > 0.34
}}));

function resizeCanvas() {{
  const wrap = document.getElementById('canvas-wrapper');
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(wrap.clientWidth, 280);
  const h = 305;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  canvas.style.height = h + 'px';
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}}

function drawCell() {{
  const w = canvas.clientWidth || 360;
  const h = 305;
  ctx.clearRect(0, 0, w, h);

  const targetLevel = SIM.nivel_con_u[idx];
  visualLevelMm += (targetLevel - visualLevelMm) * 0.14;

  const tankX = w * 0.16;
  const tankW = w * 0.64;
  const tankTop = 46;
  const tankBottom = h - 28;
  const tankH = tankBottom - tankTop;

  const normLevel = Math.max(0, Math.min(1, (visualLevelMm - 330) / 50));
  const frothTopY = tankTop + 14;
  const pulpLineY = tankBottom - (tankH * (0.44 + normLevel * 0.32));

  // Tuberías
  ctx.fillStyle = '#52525b';
  ctx.fillRect(8, tankTop + tankH * 0.45, tankX - 8, 13);
  ctx.fillStyle = '#a1a1aa';
  ctx.font = '600 10px Segoe UI, sans-serif';
  ctx.fillText('Alimentación', 8, tankTop + tankH * 0.45 - 6);

  ctx.fillStyle = '#52525b';
  ctx.fillRect(tankX + tankW, tankBottom - 24, w - (tankX + tankW) - 8, 13);
  ctx.fillStyle = '#a1a1aa';
  ctx.fillText('Relave g_s2', tankX + tankW + 6, tankBottom - 30);

  // Canaleta concentrado
  ctx.fillStyle = '#d97706';
  ctx.beginPath();
  ctx.moveTo(tankX + tankW, frothTopY + 6);
  ctx.lineTo(w - 10, frothTopY + 18);
  ctx.lineTo(w - 10, frothTopY + 33);
  ctx.lineTo(tankX + tankW, frothTopY + 21);
  ctx.closePath();
  ctx.fill();
  ctx.fillStyle = '#fbbf24';
  ctx.font = '700 10px Segoe UI, sans-serif';
  ctx.fillText('Concentrado', tankX + tankW + 4, frothTopY);

  // Fase Pulpa
  const pulpGrad = ctx.createLinearGradient(0, pulpLineY, 0, tankBottom);
  pulpGrad.addColorStop(0, '#065f46');
  pulpGrad.addColorStop(1, '#022c22');
  ctx.fillStyle = pulpGrad;
  ctx.fillRect(tankX, pulpLineY, tankW, tankBottom - pulpLineY);

  // Fase Espuma
  const frothGrad = ctx.createLinearGradient(0, frothTopY, 0, pulpLineY);
  frothGrad.addColorStop(0, SIM.umbral_superado[idx] ? '#b45309' : '#d97706');
  frothGrad.addColorStop(1, SIM.umbral_superado[idx] ? '#fbbf24' : '#f59e0b');
  ctx.fillStyle = frothGrad;
  ctx.fillRect(tankX, frothTopY, tankW, pulpLineY - frothTopY);

  // Burbujas en espuma
  ctx.fillStyle = 'rgba(255,255,255,0.22)';
  for (let bx = tankX + 8; bx < tankX + tankW - 8; bx += 13) {{
    for (let by = frothTopY + 6; by < pulpLineY - 4; by += 9) {{
      ctx.beginPath();
      ctx.arc(bx + (by % 5), by, 3.6, 0, Math.PI * 2);
      ctx.fill();
    }}
  }}

  // Burbujas ascendiendo
  const speedMult = Math.abs(SIM.perturbacion[idx]) > 0.35 ? 1.55 : 1.0;
  bubbles.forEach(b => {{
    b.y -= b.speed * speedMult;
    if (b.y < 0) {{ b.y = 1; b.x = Math.random(); }}
    const px = tankX + 12 + b.x * (tankW - 24);
    const py = pulpLineY + b.y * (tankBottom - pulpLineY - 10);
    ctx.beginPath();
    ctx.arc(px, py, b.r, 0, Math.PI * 2);
    ctx.fillStyle = b.copper ? 'rgba(251,191,36,0.85)' : 'rgba(244,244,245,0.45)';
    ctx.fill();
  }});

  // Agitador
  const cx = tankX + tankW / 2;
  ctx.fillStyle = '#71717a';
  ctx.fillRect(cx - 16, 10, 32, 16);
  ctx.fillRect(cx - 3, 26, 6, tankBottom - 41);
  ctx.beginPath();
  ctx.moveTo(cx - 26, tankBottom - 14);
  ctx.lineTo(cx + 26, tankBottom - 14);
  ctx.lineTo(cx + 18, tankBottom - 23);
  ctx.lineTo(cx - 18, tankBottom - 23);
  ctx.closePath();
  ctx.fill();

  // Contorno del tanque
  ctx.strokeStyle = '#a1a1aa';
  ctx.lineWidth = 2;
  ctx.strokeRect(tankX, tankTop, tankW, tankH);

  // Línea de nivel actual (PoliticaConIncertidumbre)
  ctx.strokeStyle = '#fbbf24';
  ctx.lineWidth = 2;
  ctx.setLineDash([5, 3]);
  ctx.beginPath();
  ctx.moveTo(tankX - 6, pulpLineY);
  ctx.lineTo(tankX + tankW + 6, pulpLineY);
  ctx.stroke();
  ctx.setLineDash([]);

  // Indicador fantasma del nivel sin incertidumbre
  const normSin = Math.max(0, Math.min(1, (SIM.nivel_sin_u[idx] - 330) / 50));
  const pulpSinY = tankBottom - (tankH * (0.44 + normSin * 0.32));
  ctx.strokeStyle = 'rgba(251, 113, 133, 0.85)';
  ctx.lineWidth = 1.5;
  ctx.setLineDash([2, 3]);
  ctx.beginPath();
  ctx.moveTo(tankX, pulpSinY);
  ctx.lineTo(tankX + tankW, pulpSinY);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = '#fef3c7';
  ctx.font = '700 11px Segoe UI, sans-serif';
  ctx.fillText(`Nivel (Con u): ${{Math.round(visualLevelMm)}} mm`, tankX + 8, pulpLineY - 6);

  ctx.fillStyle = '#18181b';
  ctx.font = '700 10px Segoe UI, sans-serif';
  ctx.fillText('Fase Espuma', tankX + 8, frothTopY + 12);

  ctx.fillStyle = '#a7f3d0';
  ctx.fillText('Fase Pulpa', tankX + 8, tankBottom - 9);

  if (Math.abs(SIM.perturbacion[idx]) > 0.35) {{
    ctx.fillStyle = 'rgba(245, 158, 11, 0.92)';
    ctx.font = '700 10.5px Segoe UI, sans-serif';
    ctx.fillText('⚡ Perturbación oculta activa en mineral', tankX + 6, tankTop - 8);
  }}

  requestAnimationFrame(drawCell);
}}

window.addEventListener('resize', resizeCanvas);
resizeCanvas();
initCharts();
renderStep(0);
drawCell();
</script>
</body>
</html>"""


def main() -> None:
    _inicializar_estado()

    st.title("🧪 Simulación Didáctica Inspirada en FlotGAIL")
    st.warning(
        "**Aviso metodológico:** Simulación didáctica con datos sintéticos. "
        "No reproduce exactamente los datos ni los resultados experimentales de la planta descrita en el artículo."
    )
    st.caption(
        "Comparativa entre dos políticas simplificadas —**`PoliticaReferenciaSinIncertidumbre`** "
        "(inspirada en GAIL sin gestión de incertidumbre) y **`PoliticaConIncertidumbre`** "
        "(inspirada en FlotGAIL)— sobre 60 muestras sintéticas (12 min c/u) con una única variable "
        "ajustable: nivel de pulpa en **Roughing II (330–380 mm)** y estimación didáctica de "
        "incertidumbre mediante **`GaussianProcessRegressor` (`RBF + WhiteKernel`)**."
    )

    # ------------------------------------------------------------------
    # Barra lateral: controles interactivos + botones ejecutar/reiniciar
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Controles de Simulación")

        with st.form("form_parametros"):
            seed = st.number_input(
                "Semilla aleatoria",
                min_value=0,
                max_value=99999,
                value=int(st.session_state["seed"]),
                step=1,
                help="Controla la reproducibilidad de los datos sintéticos y del entrenamiento del GP.",
            )
            intensidad_perturb = st.slider(
                "Intensidad de perturbaciones ocultas (alimentación)",
                min_value=0.0,
                max_value=2.0,
                value=float(st.session_state["intensidad_perturbacion"]),
                step=0.1,
                help="Mayores perturbaciones desplazan espuma y leyes fuera del dominio nominal del GP, elevando u.",
            )
            factor_incertidumbre = st.slider(
                "Nivel / escala de incertidumbre del GP",
                min_value=0.4,
                max_value=2.0,
                value=float(st.session_state["factor_escala_incertidumbre"]),
                step=0.1,
                help="Factor multiplicativo didáctico sobre la desviación estándar predictiva del GP.",
            )
            umbral_u = st.slider(
                "Umbral de incertidumbre (u_th)",
                min_value=0.20,
                max_value=1.50,
                value=float(st.session_state["umbral_incertidumbre"]),
                step=0.02,
                help="Cuando u > u_th, PoliticaConIncertidumbre limita el ajuste a {-10, 0, +10} mm.",
            )
            umbral_cero = st.slider(
                "Umbral superior para mantener setpoint (0 mm)",
                min_value=float(umbral_u),
                max_value=2.00,
                value=max(float(st.session_state["umbral_mantener_cero"]), float(umbral_u)),
                step=0.02,
                help="Si u supera este umbral y la ley está sobre 9 %, se mantiene el nivel sin cambios (0 mm).",
            )
            ejecutar = st.form_submit_button("🔄 Ejecutar simulación", width="stretch")
            if ejecutar:
                st.session_state["seed"] = int(seed)
                st.session_state["intensidad_perturbacion"] = float(intensidad_perturb)
                st.session_state["factor_escala_incertidumbre"] = float(factor_incertidumbre)
                st.session_state["umbral_incertidumbre"] = float(umbral_u)
                st.session_state["umbral_mantener_cero"] = float(umbral_cero)

        if st.button("↩️ Reiniciar a valores por defecto", width="stretch"):
            _reiniciar_valores()
            st.rerun()

        st.divider()
        if st.button("💾 Guardar figuras PNG (300 DPI) en resultados/", width="stretch"):
            res_exp = correr_simulacion_cacheada(
                seed=int(st.session_state["seed"]),
                intensidad_perturbacion=float(st.session_state["intensidad_perturbacion"]),
                factor_escala_incertidumbre=float(st.session_state["factor_escala_incertidumbre"]),
                umbral_incertidumbre=float(st.session_state["umbral_incertidumbre"]),
                umbral_mantener_cero=float(st.session_state["umbral_mantener_cero"]),
            )
            _, rutas = generar_todos_los_graficos(res_exp, carpeta_salida="resultados")
            st.success(f"Figuras guardadas ({len(rutas)} archivos) en `resultados/`.")

    # Ejecutar simulación con el estado actual
    res = correr_simulacion_cacheada(
        seed=int(st.session_state["seed"]),
        intensidad_perturbacion=float(st.session_state["intensidad_perturbacion"]),
        factor_escala_incertidumbre=float(st.session_state["factor_escala_incertidumbre"]),
        umbral_incertidumbre=float(st.session_state["umbral_incertidumbre"]),
        umbral_mantener_cero=float(st.session_state["umbral_mantener_cero"]),
    )

    m = res.tabla_metricas_sinteticas.set_index("Política (Simulación Sintética)")
    fila_con = m.loc["PoliticaConIncertidumbre"]
    fila_sin = m.loc["PoliticaReferenciaSinIncertidumbre"]

    # ------------------------------------------------------------------
    # Resumen KPI (solo resultados sintéticos)
    # ------------------------------------------------------------------
    st.subheader("Resumen de la Simulación Sintética (PoliticaConIncertidumbre vs. Sin Incertidumbre)")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Recuperación media (sint.)",
        f"{fila_con['Recup. media (%)']:.2f} %",
        delta=f"{fila_con['Recup. media (%)'] - fila_sin['Recup. media (%)']:+.2f} % vs Sin u",
    )
    c2.metric(
        "Desv. est. recuperación (sint.)",
        f"{fila_con['Recup. std (%)']:.2f} %",
        delta=f"{fila_con['Recup. std (%)'] - fila_sin['Recup. std (%)']:+.2f} % vs Sin u",
        delta_color="inverse",
    )
    c3.metric(
        "RMSE acciones (sint.)",
        f"{fila_con['RMSE acciones (mm)']:.2f} mm",
        delta=f"{fila_con['RMSE acciones (mm)'] - fila_sin['RMSE acciones (mm)']:+.2f} mm vs Sin u",
        delta_color="inverse",
    )
    c4.metric(
        "Distancia JS d_JS (sint.)",
        f"{fila_con['d_JS (acciones)']:.4f}",
        delta=f"{fila_con['d_JS (acciones)'] - fila_sin['d_JS (acciones)']:+.4f} vs Sin u",
        delta_color="inverse",
    )
    c5.metric(
        "Pasos u > umbral / Acciones moderadas",
        f"{int(fila_con['Pasos u > umbral'])} / {int(fila_con['Acciones moderadas'])}",
        delta=f"Cumpl. Ley ≥ 9%: {fila_con['Cumpl. Ley ≥ 9% (%)']:.1f}%",
        delta_color="off",
    )

    st.divider()

    # ------------------------------------------------------------------
    # Pestañas claras y separadas
    # ------------------------------------------------------------------
    tab0, tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🎬 Simulador Animado (Turno 12 h)",
            "📈 Trayectorias, Acciones e Incertidumbre (Fig. 7)",
            "📊 Distribuciones de Ley y Recuperación (Figs. 8 y 9)",
            "📋 Métricas Sintéticas vs. Valores del Artículo",
            "🧠 Detalle del GP, Supuestos y Efecto del Umbral",
        ]
    )

    with tab0:
        st.caption(
            "Reproducción automática paso a paso del turno de 12 horas (60 muestras × 12 min) "
            "alimentada directamente por los resultados de `simulador_planta.py` y `modelos_control.py` "
            "(sin valores fijos inventados en JavaScript). Usa los botones del reproductor para iniciar, "
            "pausar o cambiar la velocidad (1x, 2x, 4x)."
        )
        html_reproductor = construir_reproductor_html_animado(res)
        if hasattr(st, "iframe"):
            st.iframe(html_reproductor, height=960, width="stretch")
        else:
            components.html(html_reproductor, height=960, scrolling=True)

    with tab1:
        st.plotly_chart(crear_figura_trayectorias_plotly(res), width="stretch")

        df_mod = res.df_con_incertidumbre[res.df_con_incertidumbre["umbral_superado"]]
        st.info(
            f"**Efecto del umbral ($u_{{th}} = {res.umbral_incertidumbre:.2f}$):** "
            f"La incertidumbre predictiva del GP superó el umbral en **{len(df_mod)} de {len(res.df_con_incertidumbre)} muestras**, "
            f"modificando explícitamente la acción propuesta en **{int(res.df_con_incertidumbre['accion_modificada_por_u'].sum())} pasos** "
            "para restringir los saltos a `{-10, 0, +10}` mm (diamantes amarillos en el panel inferior)."
        )

        # Tabla rápida de los pasos donde la incertidumbre cambió la acción elegida
        df_cambios = res.df_con_incertidumbre.loc[
            res.df_con_incertidumbre["accion_modificada_por_u"],
            ["muestra", "tiempo_min", "incertidumbre_u", "accion_base_mm", "accion_mm", "nivel_r2", "ley_concentrado", "recuperacion"],
        ].copy()
        if not df_cambios.empty:
            df_cambios.columns = [
                "Muestra",
                "Tiempo (min)",
                "Incertidumbre GP (u)",
                "Acción sin u (mm)",
                "Acción aplicada con u (mm)",
                "Nivel resultante (mm)",
                "Ley ĝ (%)",
                "Recuperación r̂ (%)",
            ]
            st.markdown("**Muestras donde `u > umbral` redujo la magnitud de la acción:**")
            st.dataframe(df_cambios.round(3), width="stretch", hide_index=True)

    with tab2:
        col8, col9 = st.columns(2)
        with col8:
            st.plotly_chart(
                crear_figura_distribucion_plotly(
                    res,
                    columna="ley_concentrado",
                    titulo="Inspirado en Fig. 8 (Datos Sintéticos) — Ley de Concentrado ĝ (%)",
                    etiqueta_x="Ley de concentrado ĝ (%)",
                    linea_objetivo=LEY_OBJETIVO_MIN,
                ),
                width="stretch",
            )
        with col9:
            st.plotly_chart(
                crear_figura_distribucion_plotly(
                    res,
                    columna="recuperacion",
                    titulo="Inspirado en Fig. 9 (Datos Sintéticos) — Recuperación Teórica r̂ (%)",
                    etiqueta_x="Recuperación teórica r̂ (%)",
                    linea_objetivo=None,
                ),
                width="stretch",
            )

    with tab3:
        st.subheader("1. Métricas Calculadas por la Simulación Sintética (Este Programa)")
        st.caption(
            "Valores obtenidos directamente sobre las 60 muestras sintéticas generadas con "
            f"`seed={res.seed}`, comparando ambas políticas frente a la trayectoria sintética de referencia."
        )
        st.dataframe(res.tabla_metricas_sinteticas, width="stretch", hide_index=True)

        with st.expander("Ver definiciones exactas de d_JS, RMSE y MAPE usadas aquí"):
            st.markdown(
                "- **`d_JS (acciones)`:** Distancia de Jensen-Shannon (base 2, rango `[0, 1]`) calculada con "
                "`scipy.spatial.distance.jensenshannon` sobre las distribuciones discretas de frecuencia de las "
                "9 acciones `{-40, -30, -20, -10, 0, +10, +20, +30, +40}` mm (con suavizado de Laplace `1e-9`).\n"
                "- **`RMSE acciones (mm)`:** Raíz del error cuadrático medio entre $\\Delta L_t$ de la política y $\\Delta L_t^{\\text{ref}}$.\n"
                "- **`RMSE nivel (mm)` y `MAPE nivel (%)`:** Calculados sobre el nivel resultante $L_t \\in [330, 380]$ mm "
                "(estrictamente positivo, evitando divisiones entre cero).\n"
                "- **`MAPE acc. ≠0 (%)`:** MAPE sobre $\\Delta L_t$ restringido a los pasos donde $\\Delta L_t^{\\text{ref}} \\neq 0$."
            )

        st.divider()
        st.subheader("2. Valores Publicados en el Artículo (Wang et al., Minerals Engineering 2022) — Referencia Externa")
        st.info(
            "Los siguientes valores fueron reportados por los autores usando **datos reales de planta industrial** "
            "con 4 variables ajustables y una red neuronal bayesiana (BNN). Se muestran únicamente como referencia "
            "contextual y **no deben compararse directamente** como equivalentes a los números sintéticos anteriores."
        )

        col_t4, col_t5, col_t6 = st.columns(3)
        with col_t4:
            st.markdown("**Tabla 4 — Imitación (artículo)**")
            st.dataframe(res.tablas_articulo["tabla_4"], width="stretch", hide_index=True)
        with col_t5:
            st.markdown("**Tabla 5 — Ley media (artículo)**")
            st.dataframe(res.tablas_articulo["tabla_5"], width="stretch", hide_index=True)
        with col_t6:
            st.markdown("**Tabla 6 — Recuperación (artículo)**")
            st.dataframe(res.tablas_articulo["tabla_6"], width="stretch", hide_index=True)

        st.divider()
        st.subheader("3. Inspector Muestra a Muestra (Datos Sintéticos)")
        solo_umbral = st.checkbox("Filtrar solo muestras donde u > umbral")
        df_detalle = pd.DataFrame(
            {
                "Muestra": res.df_con_incertidumbre["muestra"],
                "Tiempo (min)": res.df_con_incertidumbre["tiempo_min"],
                "g_rc (%)": res.df_con_incertidumbre["g_rc"].round(3),
                "Perturb. oculta": res.df_con_incertidumbre["perturbacion_oculta"].round(2),
                "u (GP std)": res.df_con_incertidumbre["incertidumbre_u"].round(3),
                "u > umbral": res.df_con_incertidumbre["umbral_superado"],
                "Nivel Sin u (mm)": res.df_sin_incertidumbre["nivel_r2"].round(1),
                "ΔL Sin u (mm)": res.df_sin_incertidumbre["accion_mm"].astype(int),
                "Nivel Con u (mm)": res.df_con_incertidumbre["nivel_r2"].round(1),
                "ΔL Base→Aplicada": [
                    f"{int(b):+d} → {int(a):+d}"
                    for b, a in zip(
                        res.df_con_incertidumbre["accion_base_mm"],
                        res.df_con_incertidumbre["accion_mm"],
                    )
                ],
                "Ley Sin u (%)": res.df_sin_incertidumbre["ley_concentrado"].round(2),
                "Ley Con u (%)": res.df_con_incertidumbre["ley_concentrado"].round(2),
                "Recup. Sin u (%)": res.df_sin_incertidumbre["recuperacion"].round(2),
                "Recup. Con u (%)": res.df_con_incertidumbre["recuperacion"].round(2),
            }
        )
        if solo_umbral:
            df_detalle = df_detalle[df_detalle["u > umbral"]]

        st.dataframe(df_detalle, width="stretch", hide_index=True)
        st.download_button(
            label="⬇️ Descargar simulación sintética (CSV)",
            data=df_detalle.to_csv(index=False).encode("utf-8"),
            file_name=f"simulacion_didactica_flotgail_seed{res.seed}.csv",
            mime="text/csv",
        )

    with tab4:
        c_left, c_right = st.columns(2)
        with c_left:
            st.subheader("Ecuaciones Metalúrgicas y Validaciones")
            st.markdown("**Ecuación 23 — Ley de concentrado estimada** (requisito reportado $\\geq 9\\%$):")
            st.latex(r"\hat{g} = \frac{\hat{g}_{r1} + \hat{g}_{r2}}{2}")
            st.markdown("**Ecuación 24 — Recuperación teórica (%):**")
            st.latex(
                r"\hat{r} = \frac{\hat{g}(g_{rc} - \hat{g}_{s2})}{g_{rc}(\hat{g} - \hat{g}_{s2})} \times 100"
            )
            st.markdown(
                "**Validaciones numéricas implementadas:** se verifica finitud (`np.isfinite`), "
                "alimentación estrictamente positiva (`g_rc > 1e-9`), denominador válido "
                "(`g_hat - g_s2_hat > 1e-9`) y consistencia física (`g_rc >= g_s2_hat >= 0`). "
                "Cualquier caso inválido se marca como `NaN` sin generar divisiones entre cero."
            )

        with c_right:
            st.subheader("Estimador Didáctico de Incertidumbre (GP)")
            st.code(
                f"GaussianProcessRegressor(kernel={res.estimador_gp.kernel_ajustado})\n"
                f"# Entrenado con {res.estimador_gp.n_muestras_entrenamiento} transiciones nominales reproducibles (seed={res.seed})",
                language="python",
            )
            st.markdown(
                "- **Aproximación didáctica:** la desviación estándar predictiva del GP aproxima la "
                "incertidumbre del modelo sustituto de transición; **no** reproduce la red neuronal "
                "bayesiana (BNN) del artículo original.\n"
                "- **Por qué sube `u` ante perturbaciones ocultas:** el GP se ajusta únicamente con "
                "datos nominales. Cuando una perturbación oculta en el mineral altera la espuma y las "
                "leyes, el punto de consulta se aleja del soporte de entrenamiento y la covarianza RBF "
                "disminuye, elevando orgánicamente la desviación estándar posterior.\n"
                "- **Simplificación del circuito:** el artículo original ajusta **4 variables**; esta "
                "simulación didáctica ajusta únicamente el nivel de pulpa en Roughing II en **[330, 380] mm**."
            )


if __name__ == "__main__":
    main()
