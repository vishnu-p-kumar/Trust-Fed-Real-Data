from __future__ import annotations

from pathlib import Path
import shutil

import pandas as pd

from utils.helpers import ensure_project_dirs

try:  # pragma: no cover - optional at runtime
    import folium
    from folium.plugins import HeatMap
except Exception:  # pragma: no cover - optional at runtime
    folium = None
    HeatMap = None


def build_theft_heatmap(
    dataframe: pd.DataFrame,
    output_path: str | Path | None = None,
    *,
    mirror_dashboard: bool = True,
) -> Path:
    paths = ensure_project_dirs()
    output_path = Path(output_path) if output_path else paths.map_path
    dashboard_output = paths.dashboard_dir / "theft_heatmap.html"
    if output_path.exists() and output_path.is_dir():
        output_path = output_path / "theft_heatmap.html"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dashboard_output.parent.mkdir(parents=True, exist_ok=True)

    meter_frame = dataframe.copy()
    if "timestamp" in meter_frame.columns and not meter_frame.empty and "meter_id" in meter_frame.columns:
        meter_frame["timestamp"] = pd.to_datetime(meter_frame["timestamp"], errors="coerce")
        meter_frame = (
            meter_frame.sort_values("timestamp")
            .dropna(subset=["timestamp"])
            .groupby("meter_id", as_index=False, sort=False)
            .tail(1)
        )

    for column in ("latitude", "longitude", "theft_probability", "risk_score", "voltage", "current", "power", "power_factor", "consumption_kwh"):
        if column not in meter_frame:
            meter_frame[column] = 0.0
        meter_frame[column] = pd.to_numeric(meter_frame[column], errors="coerce")
    meter_frame = meter_frame.dropna(subset=["latitude", "longitude"])
    if "status" not in meter_frame:
        if "is_theft" in meter_frame:
            meter_frame["status"] = meter_frame["is_theft"].eq(1).map({True: "Electricity Theft", False: "Normal"})
        else:
            meter_frame["status"] = meter_frame["theft_probability"].ge(0.75).map({True: "Electricity Theft", False: "Normal"})
    theft_frame = meter_frame.loc[meter_frame["status"] == "Electricity Theft"].copy()

    if folium is None or HeatMap is None:
        html = "<html><body><h2>Folium is not installed.</h2><p>Install dependencies and rerun the pipeline to generate the theft heatmap.</p></body></html>"
        output_path.write_text(
            html,
            encoding="utf-8",
        )
        if mirror_dashboard:
            dashboard_output.write_text(html, encoding="utf-8")
        return output_path

    # Use the same public OpenStreetMap tile source as the interactive dashboard.
    # This keeps the standalone Folium view usable without a provider API key.
    map_object = folium.Map(location=[12.9716, 77.5946], zoom_start=11, tiles="OpenStreetMap")
    if not theft_frame.empty:
        heat_data = theft_frame[["latitude", "longitude", "theft_probability"]].fillna(0.0).values.tolist()
        HeatMap(heat_data, radius=18, blur=14, max_zoom=13, name="Theft probability density").add_to(map_object)

    for _, row in meter_frame.iterrows():
        theft_detected = row.get("status") == "Electricity Theft"
        color = "red" if theft_detected else "#0f766e"
        meter_id = row.get("meter_id", "Unknown meter")
        details = (
            f"{meter_id} | {row.get('area', 'Unknown area')} | {row.get('status', 'Normal')}<br>"
            f"Consumption: {row.get('consumption_kwh', 0):.2f} kWh | Voltage: {row.get('voltage', 0):.1f} V<br>"
            f"Current: {row.get('current', 0):.2f} A | Power: {row.get('power', 0):.1f} W | "
            f"Power factor: {row.get('power_factor', 0):.2f}<br>"
            f"Theft probability: {row.get('theft_probability', 0):.1%} | Risk: {row.get('risk_score', 0):.1f}"
        )
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=7 if theft_detected else 4,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.9 if theft_detected else 0.65,
            popup=folium.Popup(details, max_width=340),
            tooltip=f"{meter_id} — {row.get('status', 'Normal')}",
        ).add_to(map_object)

    legend_html = """
    <div style="position:fixed;bottom:24px;left:24px;z-index:9999;background:#fff;padding:10px 14px;border:1px solid #777;border-radius:6px;color:#222;font:13px Arial">
      <span style="color:red">●</span> Theft detected &nbsp;&nbsp; <span style="color:#0f766e">●</span> Other meters
    </div>
    """
    map_object.get_root().html.add_child(folium.Element(legend_html))

    map_object.save(output_path)
    if mirror_dashboard:
        shutil.copyfile(output_path, dashboard_output)
    return output_path
