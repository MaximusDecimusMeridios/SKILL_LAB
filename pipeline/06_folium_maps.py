"""
06_folium_maps.py
-----------------
Interactive Folium maps:

  outputs/maps/overview.html          All sequences, coloured by split
  outputs/maps/sequences/seq_<id>.html Per-sequence forecast map (test split)
  outputs/maps/index.html             Index of every sequence map

Each sequence map shows:
  * mainshock (star)
  * first-day aftershocks (orange)
  * target-window aftershocks (blue)
  * KDE spatial forecast as translucent cells
  * power-law kernel as an optional layer
  * the hybrid count forecast and occurrence probability

Usage:
    python 06_folium_maps.py
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import branca.colormap as cm
import folium
import numpy as np
import pandas as pd
from branca.element import Element

SPLIT_COLORS = {
    "train": "#6c757d",
    "val": "#fd7e14",
    "test": "#0d6efd",
}


def legend_html(title: str, items: list[tuple[str, str]]) -> str:
    rows = "".join(
        f'<div style="display:flex;align-items:center;margin:2px 0;">'
        f'<span style="display:inline-block;width:12px;height:12px;'
        f'background:{color};border-radius:2px;margin-right:6px;"></span>'
        f'<span>{html.escape(label)}</span></div>'
        for label, color in items
    )
    return (
        '<div style="position:fixed;bottom:24px;left:24px;z-index:9999;'
        'background:rgba(255,255,255,0.92);padding:10px 12px;border:1px solid #ccc;'
        'border-radius:6px;font-size:12px;line-height:1.35;box-shadow:0 1px 4px rgba(0,0,0,.2);">'
        f'<b>{html.escape(title)}</b><br>{rows}</div>'
    )


def add_legend(map_obj, title: str, items: list[tuple[str, str]]):
    map_obj.get_root().html.add_child(Element(legend_html(title, items)))


def sequence_events(sequences: pd.DataFrame, seq_id) -> pd.DataFrame:
    grp = sequences[sequences["seq_id"] == seq_id].copy()
    if grp.empty:
        return grp
    grp["time"] = pd.to_datetime(grp["time"], utc=True, errors="coerce")
    return grp.sort_values("time")


def make_overview(summary: pd.DataFrame, out_path: Path, map_dir: Path):
    center = [37.0, -119.5]
    m = folium.Map(location=center, zoom_start=6, tiles="OpenStreetMap", control_scale=True)

    groups = {
        split: folium.FeatureGroup(name=f"{split.title()} sequences", show=(split == "test"))
        for split in ("train", "val", "test")
    }
    for split, group in groups.items():
        group.add_to(m)

    for _, row in summary.iterrows():
        split = row.get("split", "train")
        mag = float(row["main_mag"])
        color = SPLIT_COLORS.get(split, "#6c757d")
        radius = 4.0 + 2.4 * max(mag - 4.5, 0.0)
        seq_id = int(row["seq_id"])
        link = ""
        seq_map = map_dir / "sequences" / f"seq_{seq_id}.html"
        if seq_map.exists():
            link = (
                f'<br><a href="sequences/seq_{seq_id}.html" target="_blank">'
                "Open sequence map</a>"
            )
        popup = (
            f"<b>Sequence {seq_id}</b><br>"
            f"M{mag:.2f} on {pd.Timestamp(row['main_time']).strftime('%Y-%m-%d')}<br>"
            f"Split: {split}<br>"
            f"Events: {int(row['n_events_total'])}<br>"
            f"Target 7 d: {int(row.get('n_target_7d', 0))}"
            f"{link}"
        )
        folium.CircleMarker(
            location=[float(row["main_lat"]), float(row["main_lon"])],
            radius=radius,
            color=color,
            weight=1.0,
            fill=True,
            fill_color=color,
            fill_opacity=0.75,
            popup=folium.Popup(popup, max_width=260),
            tooltip=f"M{mag:.1f} | {split} | seq {seq_id}",
        ).add_to(groups.get(split, groups["train"]))

    folium.LayerControl(collapsed=False).add_to(m)
    add_legend(
        m,
        "Mainshock magnitude / split",
        [
            ("Training sequences", SPLIT_COLORS["train"]),
            ("Validation sequences", SPLIT_COLORS["val"]),
            ("Test sequences", SPLIT_COLORS["test"]),
            ("Marker size increases with M", "#adb5bd"),
        ],
    )
    bounds = summary[["main_lat", "main_lon"]].dropna()
    if not bounds.empty:
        m.fit_bounds(
            [
                [bounds["main_lat"].min() - 0.2, bounds["main_lon"].min() - 0.2],
                [bounds["main_lat"].max() + 0.2, bounds["main_lon"].max() + 0.2],
            ]
        )
    m.save(str(out_path))
    print(f"Saved {out_path}")


def forecast_cells(spatial: pd.DataFrame, seq_id, horizon: float, model: str):
    sub = spatial[
        (spatial["seq_id"] == seq_id)
        & np.isclose(spatial["horizon_days"].astype(float), float(horizon))
        & (spatial["spatial_model"] == model)
    ].copy()
    if sub.empty:
        return sub
    max_rate = float(sub["pred_rate"].max())
    if max_rate <= 0:
        return sub.iloc[0:0]
    sub["rel_rate"] = sub["pred_rate"] / max_rate
    return sub


def make_sequence_map(
    seq_id: int,
    events: pd.DataFrame,
    spatial: pd.DataFrame,
    predictions: pd.DataFrame,
    params: dict,
    out_path: Path,
    horizon: float = 7.0,
):
    ms = events[events["is_mainshock"]]
    if ms.empty:
        return False
    ms = ms.iloc[0]
    t0 = pd.Timestamp(ms["time"])
    dt = (events["time"] - t0).dt.total_seconds() / 86400.0
    early = events[(dt > 0.0) & (dt <= 1.0)]
    target = events[(dt > 1.0) & (dt <= horizon)]

    m = folium.Map(
        location=[float(ms["latitude"]), float(ms["longitude"])],
        zoom_start=10,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    # Forecast layers first so event markers sit on top.
    kde = forecast_cells(spatial, seq_id, horizon, "kde")
    if not kde.empty:
        kde_group = folium.FeatureGroup(name=f"KDE forecast ({horizon:.0f} d)", show=True)
        cmap = cm.LinearColormap(
            ["#fff7bc", "#fec44f", "#f03b20", "#7f0000"],
            vmin=0.0,
            vmax=1.0,
        )
        keep = kde[kde["rel_rate"] >= 0.05].sort_values("rel_rate", ascending=False).head(120)
        for _, cell in keep.iterrows():
            folium.Circle(
                location=[cell["lat_center"], cell["lon_center"]],
                radius=5200,
                stroke=False,
                fill=True,
                fill_color=cmap(float(cell["rel_rate"])),
                fill_opacity=0.06 + 0.55 * float(cell["rel_rate"]),
            ).add_to(kde_group)
        kde_group.add_to(m)

    power = forecast_cells(spatial, seq_id, horizon, "powerlaw")
    if not power.empty:
        power_group = folium.FeatureGroup(name="Power-law kernel", show=False)
        keep = power[power["rel_rate"] >= 0.05].sort_values("rel_rate", ascending=False).head(100)
        for _, cell in keep.iterrows():
            folium.Circle(
                location=[cell["lat_center"], cell["lon_center"]],
                radius=5200,
                stroke=False,
                fill=True,
                fill_color="#3182bd",
                fill_opacity=0.05 + 0.45 * float(cell["rel_rate"]),
            ).add_to(power_group)
        power_group.add_to(m)

    early_group = folium.FeatureGroup(name=f"Early aftershocks (0-1 d), n={len(early)}", show=True)
    for _, ev in early.iterrows():
        folium.CircleMarker(
            location=[float(ev["latitude"]), float(ev["longitude"])],
            radius=2.5 + 1.4 * max(float(ev["mag"]) - 2.0, 0.0),
            color="#b35c00",
            weight=0.6,
            fill=True,
            fill_color="#ff9f1c",
            fill_opacity=0.85,
            tooltip=f"M{float(ev['mag']):.1f} | {float(dt[ev.name]):.2f} d",
        ).add_to(early_group)
    early_group.add_to(m)

    target_group = folium.FeatureGroup(name=f"Target aftershocks (1-{horizon:.0f} d), n={len(target)}", show=True)
    for _, ev in target.iterrows():
        folium.CircleMarker(
            location=[float(ev["latitude"]), float(ev["longitude"])],
            radius=2.5 + 1.4 * max(float(ev["mag"]) - 2.0, 0.0),
            color="#08306b",
            weight=0.6,
            fill=True,
            fill_color="#2171b5",
            fill_opacity=0.85,
            tooltip=f"M{float(ev['mag']):.1f} | {float(dt[ev.name]):.2f} d",
        ).add_to(target_group)
    target_group.add_to(m)

    folium.Marker(
        location=[float(ms["latitude"]), float(ms["longitude"])],
        icon=folium.Icon(icon="star", prefix="fa", color="red"),
        tooltip=f"Mainshock M{float(ms['mag']):.2f}",
        popup=folium.Popup(
            f"<b>Mainshock M{float(ms['mag']):.2f}</b><br>"
            f"{t0.strftime('%Y-%m-%d %H:%M UTC')}<br>"
            f"Depth {float(ms['depth']):.1f} km",
            max_width=240,
        ),
    ).add_to(m)

    # Hybrid count forecast from the modelling table.
    pred_rows = predictions[
        (predictions["seq_id"] == seq_id)
        & np.isclose(predictions["horizon_days"].astype(float), horizon)
    ]
    if not pred_rows.empty:
        r = pred_rows.iloc[0]
        expected = float(r["pred_hybrid"])
        p_any = 1.0 - np.exp(-expected)
        observed = int(r["y_count"])
        info = (
            f"<b>Sequence {seq_id}</b><br>"
            f"M{float(ms['mag']):.2f}, {t0.strftime('%Y-%m-%d')}<br>"
            f"Split: {ms.get('split', 'test')}<br>"
            f"Early (0-1 d): {len(early)} events<br>"
            f"Hybrid forecast (1-{horizon:.0f} d): {expected:.1f} events<br>"
            f"P(>=1 event): {p_any:.2f}<br>"
            f"Observed (1-{horizon:.0f} d): {observed} events"
        )
        m.get_root().html.add_child(
            Element(
                '<div style="position:fixed;top:18px;right:18px;z-index:9999;'
                'background:rgba(255,255,255,0.94);padding:10px 12px;border:1px solid #ccc;'
                'border-radius:6px;font-size:12px;line-height:1.4;'
                'box-shadow:0 1px 4px rgba(0,0,0,.2);max-width:280px;">'
                f"{info}</div>"
            )
        )

    folium.LayerControl(collapsed=False).add_to(m)
    add_legend(
        m,
        "Map layers",
        [
            ("Mainshock", "#d62728"),
            ("Early aftershocks", "#ff9f1c"),
            ("Target aftershocks", "#2171b5"),
            ("KDE forecast cells", "#f03b20"),
        ],
    )
    m.save(str(out_path))
    return True


def make_index(summary: pd.DataFrame, out_path: Path, map_dir: Path, horizon: float):
    rows = []
    for _, row in summary.iterrows():
        seq_id = int(row["seq_id"])
        seq_map = map_dir / "sequences" / f"seq_{seq_id}.html"
        link = (
            f'<a href="sequences/seq_{seq_id}.html">{seq_id}</a>'
            if seq_map.exists()
            else str(seq_id)
        )
        rows.append(
            "<tr>"
            f"<td>{link}</td>"
            f"<td>{pd.Timestamp(row['main_time']).strftime('%Y-%m-%d')}</td>"
            f"<td>{float(row['main_mag']):.2f}</td>"
            f"<td>{row.get('split', '')}</td>"
            f"<td>{int(row.get('n_early_1d', 0))}</td>"
            f"<td>{int(row.get(f'n_target_{int(horizon)}d', 0)) if f'n_target_{int(horizon)}d' in row else ''}</td>"
            "</tr>"
        )
    body = "\n".join(rows)
    doc = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Aftershock sequence maps</title>
<style>
body {{ font-family: -apple-system, Segoe UI, Roboto, sans-serif; margin: 28px; color: #222; }}
table {{ border-collapse: collapse; width: 100%; max-width: 900px; }}
th, td {{ border-bottom: 1px solid #ddd; padding: 6px 10px; text-align: left; }}
th {{ background: #f5f5f5; }}
a {{ color: #0d6efd; }}
</style></head>
<body>
<h2>Aftershock sequence maps</h2>
<p><a href="overview.html">Open the California overview map</a></p>
<p>Each link opens a map with the mainshock, first-day aftershocks,
target-window aftershocks, and the KDE spatial forecast (1-{horizon:.0f} days).</p>
<table>
<thead><tr><th>Sequence</th><th>Mainshock date</th><th>M</th><th>Split</th>
<th>Early events</th><th>Target events</th></tr></thead>
<tbody>{body}</tbody></table>
</body></html>"""
    out_path.write_text(doc, encoding="utf-8")
    print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequences", type=str, default="data/sequences.csv")
    parser.add_argument("--summary", type=str, default="data/sequence_summary.csv")
    parser.add_argument("--spatial", type=str, default="data/spatial_predictions.csv")
    parser.add_argument("--predictions", type=str, default="data/model_predictions.csv")
    parser.add_argument("--params", type=str, default="data/model_params.json")
    parser.add_argument("--out-dir", type=str, default="outputs/maps")
    parser.add_argument("--horizon", type=float, default=7.0)
    parser.add_argument("--splits", type=str, default="test")
    parser.add_argument("--max-sequences", type=int, default=0, help="0 = all")
    args = parser.parse_args()

    sequences = pd.read_csv(args.sequences)
    sequences["time"] = pd.to_datetime(sequences["time"], utc=True, errors="coerce")
    summary = pd.read_csv(args.summary)
    summary["main_time"] = pd.to_datetime(summary["main_time"], utc=True, errors="coerce")
    spatial = (
        pd.read_csv(args.spatial) if Path(args.spatial).exists() else pd.DataFrame()
    )
    predictions = pd.read_csv(args.predictions)

    params = {}
    if Path(args.params).exists():
        with open(args.params, "r", encoding="utf-8") as f:
            params = json.load(f)

    out_dir = Path(args.out_dir)
    seq_dir = out_dir / "sequences"
    seq_dir.mkdir(parents=True, exist_ok=True)

    # Build the overview from every sequence so the map gives context.
    # (Generated after the per-sequence maps so popups can link to them.)

    splits = {s.strip() for s in args.splits.split(",") if s.strip()}
    map_summary = summary[summary["split"].isin(splits)].sort_values(
        "main_mag", ascending=False
    )
    if args.max_sequences > 0:
        map_summary = map_summary.head(args.max_sequences)

    made = 0
    for _, row in map_summary.iterrows():
        seq_id = int(row["seq_id"])
        events = sequence_events(sequences, seq_id)
        if events.empty:
            continue
        ok = make_sequence_map(
            seq_id,
            events,
            spatial,
            predictions,
            params,
            seq_dir / f"seq_{seq_id}.html",
            horizon=args.horizon,
        )
        made += int(ok)

    make_overview(summary, out_dir / "overview.html", out_dir)
    make_index(summary[summary["split"].isin(splits)], out_dir / "index.html", out_dir, args.horizon)
    print(f"Created {made} per-sequence maps in {seq_dir.resolve()}")


if __name__ == "__main__":
    main()
