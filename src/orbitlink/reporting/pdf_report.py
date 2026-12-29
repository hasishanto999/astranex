"""Pure-Python PDF engineering report generator using ReportLab."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import numpy as np

from orbitlink.models import (
    DishSizingResult,
    GroundStation,
    LinkConfig,
    OMMRecord,
    PassAnalysis,
    WeatherNowcast,
)
from orbitlink.rf.link_budget import noise_power_dbm


def _require_reportlab():
    try:
        from reportlab.graphics.charts.lineplots import LinePlot
        from reportlab.graphics.shapes import Drawing, Line, String
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import Image as RLImage
        from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except ImportError as exc:
        raise ImportError(
            "ReportLab is required for PDF export. Install with: pip install -e '.[dashboard]'"
        ) from exc
    return {
        "LinePlot": LinePlot,
        "Drawing": Drawing,
        "Line": Line,
        "String": String,
        "colors": colors,
        "A4": A4,
        "ParagraphStyle": ParagraphStyle,
        "getSampleStyleSheet": getSampleStyleSheet,
        "mm": mm,
        "RLImage": RLImage,
        "KeepTogether": KeepTogether,
        "Paragraph": Paragraph,
        "SimpleDocTemplate": SimpleDocTemplate,
        "Spacer": Spacer,
        "Table": Table,
        "TableStyle": TableStyle,
    }


def _build_snr_plot(analysis: PassAnalysis, required_snr_db: float, rl: dict):
    colors = rl["colors"]
    drawing = rl["Drawing"](460, 175)
    el = np.asarray(analysis.elevation_deg, dtype=float)
    snr = np.asarray(analysis.budget.snr_db, dtype=float)

    # Sort by elevation for a clean curve across the pass
    order = np.argsort(el)
    el_sorted = el[order]
    snr_sorted = snr[order]

    pts = [(float(x), float(y)) for x, y in zip(el_sorted, snr_sorted)]
    if not pts:
        return drawing

    req_pts = [(float(el_sorted[0]), float(required_snr_db)), (float(el_sorted[-1]), float(required_snr_db))]

    lp = rl["LinePlot"]()
    lp.x = 48
    lp.y = 38
    lp.width = 395
    lp.height = 114
    lp.data = [pts, req_pts]
    lp.joinedLines = 1
    lp.lines[0].strokeColor = colors.HexColor("#1d4ed8")
    lp.lines[0].strokeWidth = 2
    lp.lines[1].strokeColor = colors.HexColor("#dc2626")
    lp.lines[1].strokeWidth = 1.2
    lp.lines[1].strokeDashArray = [4, 3]

    y_min = min(float(np.min(snr_sorted)), required_snr_db) - 2.0
    y_max = max(float(np.max(snr_sorted)), required_snr_db) + 2.0
    lp.xValueAxis.valueMin = max(0.0, float(np.floor(el_sorted[0])))
    lp.xValueAxis.valueMax = float(np.ceil(el_sorted[-1]))
    lp.xValueAxis.valueStep = max(5.0, round((lp.xValueAxis.valueMax - lp.xValueAxis.valueMin) / 6.0 / 5.0) * 5.0)
    lp.yValueAxis.valueMin = float(np.floor(y_min))
    lp.yValueAxis.valueMax = float(np.ceil(y_max))

    drawing.add(lp)
    drawing.add(rl["String"](245, 8, "Elevation Angle (deg)", fontSize=8, textAnchor="middle"))
    drawing.add(
        rl["String"](
            245,
            160,
            "Selected Pass: Computed SNR (solid blue) vs. Required SNR (dashed red)",
            fontSize=9,
            textAnchor="middle",
        )
    )
    drawing.add(rl["String"](8, 92, "dB", fontSize=8))
    return drawing


def generate_pdf_report_bytes(
    *,
    satellite_name: str,
    norad_cat_id: int | str,
    station: GroundStation,
    link_config: LinkConfig,
    analyses: list[PassAnalysis],
    selected_pass_index: int = 0,
    omm_record: OMMRecord | None = None,
    reference_utc: datetime | None = None,
    atm_loss_source: str = "ITU-R P.618 (ITU-Rpy)",
    dish_sizing: DishSizingResult | None = None,
    weather: WeatherNowcast | None = None,
    weather_nowcast_loss_db: float | None = None,
) -> bytes:
    """Generate a complete OrbitLink engineering report PDF as bytes."""
    rl = _require_reportlab()
    colors = rl["colors"]
    Paragraph = rl["Paragraph"]
    Spacer = rl["Spacer"]
    Table = rl["Table"]
    TableStyle = rl["TableStyle"]
    mm = rl["mm"]

    now_utc = reference_utc or datetime.now(timezone.utc)
    styles = rl["getSampleStyleSheet"]()
    title_style = rl["ParagraphStyle"](
        "OrbitLinkTitle",
        parent=styles["Title"],
        fontSize=17,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=4,
    )
    h2_style = rl["ParagraphStyle"](
        "OrbitLinkH2",
        parent=styles["Heading2"],
        fontSize=11,
        textColor=colors.HexColor("#1e3a8a"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = rl["ParagraphStyle"](
        "OrbitLinkBody",
        parent=styles["BodyText"],
        fontSize=8.8,
        leading=12,
    )
    warn_style = rl["ParagraphStyle"](
        "OrbitLinkWarn",
        parent=body_style,
        textColor=colors.HexColor("#92400e"),
        backColor=colors.HexColor("#fef3c7"),
        borderPadding=5,
    )
    footer_style = rl["ParagraphStyle"](
        "OrbitLinkFooter",
        parent=body_style,
        fontSize=7.4,
        textColor=colors.HexColor("#475569"),
    )

    buffer = BytesIO()
    doc = rl["SimpleDocTemplate"](
        buffer,
        pagesize=rl["A4"],
        leftMargin=15 * mm,
        rightMargin=15 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title=f"AstraNex Report - {satellite_name}",
    )

    elements: list = []
    logo_path = Path(__file__).resolve().parents[3] / "assets" / "astranex_logo.png"
    if logo_path.exists():
        # Sleek dark header bar embedding the AstraNex logo lockup
        banner_img = rl["RLImage"](str(logo_path), width=82 * mm, height=24.8 * mm)
        banner_table = Table([[banner_img]], colWidths=[180 * mm])
        banner_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#03060E")),
                    ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        elements.append(banner_table)
        elements.append(Spacer(1, 6))
    elements.append(Paragraph("AstraNex Engineering Link-Budget Report", title_style))
    elements.append(
        Paragraph(
            f"<b>Target:</b> {satellite_name} (NORAD ID: {norad_cat_id}) &nbsp;|&nbsp; "
            f"<b>Station:</b> {station.name} ({station.latitude_deg:.4f}°, {station.longitude_deg:.4f}°, "
            f"{station.altitude_m:.0f} m) &nbsp;|&nbsp; "
            f"<b>Generated:</b> {now_utc.strftime('%Y-%m-%d %H:%M UTC')}",
            body_style,
        )
    )
    elements.append(Spacer(1, 6))

    # Orbital data age notice (SGP4 degrades ~1-3 km/day)
    if omm_record is not None:
        age_h = omm_record.age_hours(now_utc)
        age_note = (
            f"Orbital data source: {omm_record.source} | "
            f"Epoch: {omm_record.epoch_utc.strftime('%Y-%m-%d %H:%M UTC')} | "
            f"Data age: {age_h:.1f} h (~{age_h / 24.0:.2f} days; SGP4 error grows ~1–3 km/day)."
        )
        elements.append(Paragraph(age_note, warn_style if age_h > 48.0 else body_style))
        elements.append(Spacer(1, 4))

    # Gain/loss configuration & source ledger
    elements.append(Paragraph("1. RF Configuration & Source Attribution", h2_style))
    n_dbm = noise_power_dbm(link_config.bandwidth_hz, link_config.noise_figure_db)
    cfg_rows = [
        ["Parameter", "Value", "Source / Model"],
        ["Carrier Frequency", f"{link_config.frequency_hz / 1e9:.4f} GHz", "User input"],
        ["Transmit Power (Pt)", f"{link_config.tx_power_dbm:.2f} dBm", link_config.tx_source],
        ["Transmit Gain (Gt)", f"{link_config.tx_gain_dbi:.2f} dBi", link_config.tx_source],
        ["Receive Gain (Gr)", f"{link_config.rx_gain_dbi:.2f} dBi", link_config.rx_source],
        ["Free-Space Path Loss (Lfs)", "Time-varying per sample", "ITU-R P.525, Eq. (1)"],
        ["Atmospheric Loss (Latm)", "Time-varying per sample", atm_loss_source],
        ["Other Losses (Lother)", f"{link_config.other_loss_db:.2f} dB", link_config.other_loss_source],
        ["Bandwidth (B) / NF", f"{link_config.bandwidth_hz / 1e6:.3f} MHz / {link_config.noise_figure_db:.2f} dB", "User input"],
        ["Noise Floor (N)", f"{n_dbm:.2f} dBm", "Thermal noise k·T0·B·F (290 K), Eq. (3)"],
        ["Required SNR", f"{link_config.required_snr_db:.2f} dB", "User link requirement, Eq. (4)"],
    ]
    cfg_table = Table(cfg_rows, colWidths=[45 * mm, 42 * mm, 93 * mm])
    cfg_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    elements.append(cfg_table)

    # Automatic antenna sizing
    if dish_sizing is not None:
        elements.append(Paragraph("2. Automatic Receiving Antenna Sizing", h2_style))
        chosen_str = (
            f"{dish_sizing.chosen_diameter_m:.2f} m (HPBW ≈ {dish_sizing.hpbw_deg:.1f}°)"
            if dish_sizing.chosen_diameter_m is not None and dish_sizing.hpbw_deg is not None
            else "N/A (< 5λ aperture)"
        )
        ant_rows = [
            ["Design El.", "Req. Gain", "Min. Diameter", "Recommended Size", "Atm. Loss Used"],
            [
                f"{dish_sizing.design_elevation_deg:.1f}°",
                f"{dish_sizing.required_gain_dbi:.2f} dBi",
                f"{dish_sizing.min_diameter_m:.2f} m",
                chosen_str,
                f"{dish_sizing.atm_loss_db:.2f} dB",
            ],
        ]
        ant_table = Table(ant_rows, colWidths=[26 * mm, 28 * mm, 30 * mm, 64 * mm, 32 * mm])
        ant_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.0),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        elements.append(ant_table)
        elements.append(Spacer(1, 3))
        elements.append(Paragraph(f"Recommendation: <b>{dish_sizing.recommended_antenna}</b>.", body_style))

    # Live weather nowcast
    if weather is not None:
        elements.append(Paragraph("3. Live Weather Nowcast Check", h2_style))
        if weather.available:
            loss_txt = (
                f" | Est. slant-path loss (P.676 + P.838): <b>{weather_nowcast_loss_db:.2f} dB</b>"
                if weather_nowcast_loss_db is not None
                else ""
            )
            obs_txt = weather.observed_utc.strftime("%Y-%m-%d %H:%M UTC") if weather.observed_utc else "N/A"
            elements.append(
                Paragraph(
                    f"Slot: {obs_txt} | T: {weather.temperature_c:.1f} °C | RH: {weather.relative_humidity_pct:.0f}% | "
                    f"P: {weather.surface_pressure_hpa:.1f} hPa | Rain: {weather.precipitation_mm_h:.2f} mm/h | "
                    f"Freezing level: {weather.freezing_level_m:.0f} m{loss_txt}<br/>"
                    f"<i>{weather.message} Attribution: {weather.source}</i>",
                    body_style,
                )
            )
        else:
            elements.append(Paragraph(f"{weather.message} ({weather.source})", warn_style))

    # Pass summary table
    elements.append(Paragraph("4. Predicted Pass Summary", h2_style))
    if not analyses:
        elements.append(Paragraph("No passes exceeded the configured elevation mask during this window.", body_style))
    else:
        pass_rows = [["#", "AOS (UTC)", "LOS (UTC)", "Max El", "Vis. min", "Use. min", "Use. %", "Peak M", "Max |fD|"]]
        for idx, a in enumerate(analyses[:20], start=1):
            pw = a.pass_window
            margin = np.asarray(a.budget.margin_db, dtype=float)
            doppler = np.asarray(a.budget.doppler_hz, dtype=float)
            pass_rows.append(
                [
                    str(idx),
                    pw.aos_utc.strftime("%m-%d %H:%M:%S"),
                    pw.los_utc.strftime("%m-%d %H:%M:%S"),
                    f"{pw.max_elevation_deg:.1f}°",
                    f"{a.visible_duration_s / 60.0:.2f}",
                    f"{a.usable_duration_s / 60.0:.2f}",
                    f"{a.usable_fraction * 100.0:.0f}%",
                    f"{float(np.max(margin)):+.1f} dB",
                    f"{float(np.max(np.abs(doppler))) / 1000.0:.1f} kHz",
                ]
            )
        p_table = Table(
            pass_rows,
            colWidths=[8 * mm, 29 * mm, 29 * mm, 16 * mm, 16 * mm, 16 * mm, 15 * mm, 22 * mm, 29 * mm],
        )
        p_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.2),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
                    ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        elements.append(p_table)

        safe_idx = min(max(selected_pass_index, 0), len(analyses) - 1)
        sel = analyses[safe_idx]
        sel_margin = np.asarray(sel.budget.margin_db, dtype=float)
        sel_fspl = np.asarray(sel.budget.fspl_db, dtype=float)
        sel_atm = np.asarray(sel.budget.atm_loss_db, dtype=float)
        elements.append(Spacer(1, 8))
        elements.append(
            rl["KeepTogether"](
                [
                    Paragraph(
                        f"5. Selected Pass Detail (Pass #{safe_idx + 1}: "
                        f"{sel.pass_window.aos_utc.strftime('%Y-%m-%d %H:%M UTC')}, "
                        f"Max El {sel.pass_window.max_elevation_deg:.1f}°)",
                        h2_style,
                    ),
                    _build_snr_plot(sel, link_config.required_snr_db, rl),
                    Spacer(1, 4),
                    Paragraph(
                        f"Visible duration: <b>{sel.visible_duration_s / 60.0:.2f} min</b> | "
                        f"Usable duration (M ≥ 0 dB): <b>{sel.usable_duration_s / 60.0:.2f} min "
                        f"({sel.usable_fraction * 100.0:.1f}%)</b> | "
                        f"FSPL: {float(np.min(sel_fspl)):.1f}–{float(np.max(sel_fspl)):.1f} dB | "
                        f"Atm. loss: {float(np.min(sel_atm)):.2f}–{float(np.max(sel_atm)):.2f} dB | "
                        f"Margin: {float(np.min(sel_margin)):+.1f} to {float(np.max(sel_margin)):+.1f} dB.",
                        body_style,
                    ),
                ]
            )
        )

    elements.append(Spacer(1, 12))
    elements.append(
        Paragraph(
            "Live App: https://astranex-5amk3tgmyxr5xbahjgd93q.streamlit.app/  |  "
            "Source: https://github.com/hasishanto999/astranex<br/>"
            "Disclaimer: Generated by AstraNex (LEO Satellite Pass & Link Intelligence) for planning, teaching, and research purposes only—not for "
            "safety-critical satellite operations. Weather data by Open-Meteo.com (CC BY 4.0). "
            "Orbital element data from CelesTrak GP/OMM or user-supplied input.",
            footer_style,
        )
    )

    doc.build(elements)
    return buffer.getvalue()
