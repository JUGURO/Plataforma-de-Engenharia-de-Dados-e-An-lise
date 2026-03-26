"""
dashboards/dashboard.py
Generates a self-contained HTML analytics dashboard using Plotly.
No server required — outputs a single portable HTML file.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent.parent / "data" / "warehouse"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _require_plotly():
    try:
        import plotly.graph_objects as go
        import plotly.express as px
        from plotly.subplots import make_subplots
        return go, px, make_subplots
    except ImportError:
        raise ImportError("plotly is required: pip install plotly")


class DashboardBuilder:
    """
    Builds a multi-section HTML dashboard from analytics DataFrames.
    """

    COLORS = {
        "primary": "#6366F1",
        "success": "#10B981",
        "warning": "#F59E0B",
        "danger": "#EF4444",
        "neutral": "#64748B",
        "bg": "#0F172A",
        "card": "#1E293B",
        "text": "#F8FAFC",
        "palette": [
            "#6366F1", "#10B981", "#F59E0B", "#EF4444",
            "#8B5CF6", "#06B6D4", "#F97316", "#EC4899",
            "#84CC16", "#14B8A6",
        ],
    }

    def __init__(self, title: str = "Data Platform — Analytics Dashboard"):
        self.title = title
        self.figures: list = []
        go, px, make_subplots = _require_plotly()
        self._go = go
        self._px = px
        self._make_subplots = make_subplots

    def add_revenue_timeseries(self, df: pd.DataFrame) -> "DashboardBuilder":
        """Monthly revenue with MoM growth overlay."""
        go = self._go
        fig = self._make_subplots(specs=[[{"secondary_y": True}]])

        fig.add_trace(
            go.Bar(
                x=df["timestamp"] if "timestamp" in df.columns else df.index,
                y=df["revenue"],
                name="Revenue",
                marker_color=self.COLORS["primary"],
                opacity=0.85,
            ),
            secondary_y=False,
        )

        if "mom_growth_pct" in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df["timestamp"] if "timestamp" in df.columns else df.index,
                    y=df["mom_growth_pct"],
                    name="MoM Growth %",
                    mode="lines+markers",
                    line=dict(color=self.COLORS["success"], width=2),
                    marker=dict(size=6),
                ),
                secondary_y=True,
            )

        if "revenue_cumulative" in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df["timestamp"] if "timestamp" in df.columns else df.index,
                    y=df["revenue_cumulative"],
                    name="Cumulative Revenue",
                    mode="lines",
                    line=dict(color=self.COLORS["warning"], width=1.5, dash="dot"),
                ),
                secondary_y=False,
            )

        fig.update_layout(
            **self._base_layout("Monthly Revenue & Growth"),
            legend=dict(orientation="h", y=1.1),
        )
        fig.update_yaxes(title_text="Revenue (R$)", secondary_y=False)
        fig.update_yaxes(title_text="MoM Growth (%)", secondary_y=True)
        self.figures.append(("Revenue Over Time", fig))
        return self

    def add_category_chart(self, df: pd.DataFrame) -> "DashboardBuilder":
        go, px = self._go, self._px
        fig = self._make_subplots(
            rows=1, cols=2,
            subplot_titles=("Revenue by Category", "Revenue Share (%)"),
            specs=[[{"type": "bar"}, {"type": "pie"}]],
        )

        fig.add_trace(
            go.Bar(
                y=df["category"],
                x=df["revenue"],
                orientation="h",
                marker=dict(
                    color=self.COLORS["palette"][:len(df)],
                    line=dict(width=0),
                ),
                text=[f"R$ {v:,.0f}" for v in df["revenue"]],
                textposition="outside",
                name="Revenue",
            ),
            row=1, col=1,
        )

        fig.add_trace(
            go.Pie(
                labels=df["category"],
                values=df["revenue"],
                hole=0.45,
                marker=dict(colors=self.COLORS["palette"][:len(df)]),
                textinfo="label+percent",
                showlegend=False,
            ),
            row=1, col=2,
        )

        fig.update_layout(**self._base_layout("Category Performance"))
        self.figures.append(("Category Performance", fig))
        return self

    def add_region_map(self, df: pd.DataFrame) -> "DashboardBuilder":
        go = self._go
        fig = go.Figure(
            go.Bar(
                x=df["region"],
                y=df["revenue"],
                marker=dict(
                    color=df["revenue"],
                    colorscale="Viridis",
                    showscale=True,
                    colorbar=dict(title="Revenue"),
                ),
                text=[f"R$ {v:,.0f}" for v in df["revenue"]],
                textposition="outside",
            )
        )
        fig.update_layout(**self._base_layout("Revenue by Region"))
        self.figures.append(("Revenue by Region", fig))
        return self

    def add_heatmap(self, df: pd.DataFrame) -> "DashboardBuilder":
        go = self._go
        days = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]

        pivot = df.pivot(index="day_of_week", columns="hour_of_day", values="orders").fillna(0)
        pivot.index = [days[int(i)] for i in pivot.index]

        fig = go.Figure(
            go.Heatmap(
                z=pivot.values,
                x=[f"{h:02d}h" for h in pivot.columns],
                y=list(pivot.index),
                colorscale="Plasma",
                text=pivot.values.astype(int),
                texttemplate="%{text}",
                colorbar=dict(title="Orders"),
            )
        )
        fig.update_layout(**self._base_layout("Order Volume Heatmap (Day × Hour)"))
        self.figures.append(("Traffic Heatmap", fig))
        return self

    def add_payment_breakdown(self, df: pd.DataFrame) -> "DashboardBuilder":
        go = self._go
        fig = go.Figure(
            go.Bar(
                x=df["payment_method"],
                y=df["revenue"],
                marker=dict(color=self.COLORS["palette"][:len(df)]),
                text=[f"{v:.1f}%" for v in df.get("share_pct", [0] * len(df))],
                textposition="outside",
            )
        )
        fig.update_layout(**self._base_layout("Revenue by Payment Method"))
        self.figures.append(("Payment Methods", fig))
        return self

    def add_kpi_cards(self, kpis: dict) -> "DashboardBuilder":
        go = self._go
        labels = list(kpis.keys())
        values = list(kpis.values())

        fig = go.Figure()
        n = len(labels)
        cols = min(4, n)
        rows = (n + cols - 1) // cols

        for i, (label, value) in enumerate(zip(labels, values)):
            row = i // cols
            col = i % cols
            fig.add_annotation(
                x=col / cols + 0.5 / cols,
                y=1 - row / rows - 0.25 / rows,
                xref="paper", yref="paper",
                text=f"<b style='font-size:22px;color:#6366F1'>{value}</b>"
                     f"<br><span style='color:#94A3B8;font-size:12px'>{label}</span>",
                showarrow=False,
                align="center",
                bgcolor="#1E293B",
                borderpad=12,
                bordercolor="#334155",
                borderwidth=1,
            )

        fig.update_layout(
            **self._base_layout("Key Performance Indicators"),
            height=max(120 * rows, 200),
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
        )
        self.figures.append(("KPI Cards", fig))
        return self

    def _base_layout(self, title: str) -> dict:
        return dict(
            title=dict(text=title, font=dict(color=self.COLORS["text"], size=16)),
            paper_bgcolor=self.COLORS["bg"],
            plot_bgcolor=self.COLORS["card"],
            font=dict(color=self.COLORS["text"], family="Inter, system-ui, sans-serif"),
            margin=dict(t=60, b=40, l=60, r=40),
            height=420,
        )

    def export_html(self, output_path: str | Path | None = None) -> Path:
        import plotly.io as pio

        output_path = Path(output_path or OUTPUT_DIR / "dashboard.html")

        html_parts = [f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{self.title}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: #0F172A; font-family: 'Inter', system-ui, sans-serif; color: #F8FAFC; }}
  header {{ padding: 32px 40px 24px; border-bottom: 1px solid #1E293B; }}
  header h1 {{ font-size: 24px; font-weight: 700; letter-spacing: -0.5px; }}
  header p  {{ color: #64748B; font-size: 14px; margin-top: 4px; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; padding: 24px 40px; }}
  .full {{ grid-column: 1 / -1; }}
  .chart-card {{ background: #1E293B; border-radius: 12px; overflow: hidden;
                 border: 1px solid #334155; padding: 4px; }}
  footer {{ text-align: center; padding: 24px; color: #475569; font-size: 12px; border-top: 1px solid #1E293B; }}
  @media (max-width: 900px) {{ .grid {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<header>
  <h1>📊 {self.title}</h1>
  <p>Analytical dashboard — generated by the Data Platform ETL pipeline</p>
</header>
<div class="grid">
"""]

        full_width_charts = {"KPI Cards", "Revenue Over Time", "Traffic Heatmap"}
        for section_name, fig in self.figures:
            css_class = "chart-card full" if section_name in full_width_charts else "chart-card"
            chart_html = pio.to_html(fig, full_html=False, include_plotlyjs="cdn" if section_name == self.figures[0][0] else False)
            html_parts.append(f'<div class="{css_class}">{chart_html}</div>\n')

        html_parts.append("""</div>
<footer>Data Platform — Analytical Dashboard &nbsp;|&nbsp; Built with Python, Pandas & Plotly</footer>
</body></html>""")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("".join(html_parts), encoding="utf-8")
        logger.info(f"Dashboard exported to {output_path} ({output_path.stat().st_size / 1024:.1f} KB)")
        return output_path
