<p align="center">
  <img src="assets/astranex_banner.jpg" alt="AstraNex — LEO Satellite Pass & Link Intelligence" width="760" />
</p>

# AstraNex

**LEO Satellite Pass & Link Intelligence** — a low-cost planning tool for pass prediction, link-budget analysis, ITU-R atmospheric attenuation, automatic dish sizing, and live-weather margin checks.

<p align="center">
  <a href="https://astranex-5amk3tgmyxr5xbahjgd93q.streamlit.app/"><strong>🚀 Open Live Demo</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/hasishanto999/astranex"><strong>GitHub Repo</strong></a>
</p>

> *(Note: The internal Python package remains named `orbitlink` for backward compatibility. The product name was upgraded from the working title "OrbitLink" to **AstraNex** to avoid conflict with an existing ground-operations company noted in the proposal.)*

## Layout

```text
orbitlink/
├── .streamlit/config.toml      # AstraNex dual-mode aerospace theme
├── assets/                     # AstraNex banner, logo lockup, and app icon
├── pyproject.toml
├── src/orbitlink/
│   ├── models.py               # Strict-unit dataclasses
│   ├── orbit/
│   │   ├── ingest.py           # CelesTrak OMM JSON (primary) + cache + TLE fallback
│   │   └── engine.py           # Skyfield/SGP4 propagation, passes, Doppler, contact time
│   ├── rf/
│   │   ├── link_budget.py      # Eqs. (1)–(5): FSPL, Pr, N, SNR, margin, source ledger
│   │   ├── atmosphere.py       # ITU-R P.618 slant-path loss + P.676/P.838 nowcast
│   │   └── antenna.py          # Eqs. (6)–(7): automatic dish sizing & HPBW
│   ├── store/
│   │   └── db.py               # SQLite persistence for runs, passes, and link samples
│   ├── reporting/
│   │   ├── csv_export.py       # Pass summary & time-series CSV export
│   │   └── pdf_report.py       # ReportLab engineering PDF with source attribution
│   ├── weather/
│   │   └── open_meteo.py       # Open-Meteo live weather client with safe fallback
│   └── app.py                  # Streamlit dashboard (interactive plots, ground track, exports)
└── tests/
    ├── test_link_budget.py     # Proposal Table III, Fig. 2 (32.1°), Doppler, contact time
    ├── test_antenna.py         # Proposal Table V & patch/helix rule
    ├── test_orbit.py           # OMM ingestion, epoch age, pass prediction, Doppler sign
    ├── test_atmosphere_and_weather.py  # Proposal Table IV (ITU-Rpy) & fallback tests
    └── test_reporting_and_store.py     # SQLite store, CSV export, and PDF report checks
```

## Quick Start

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dashboard,dev]"
pytest
streamlit run src/orbitlink/app.py
```

## Unit Conventions

- Frequency: `Hz` (converted to `GHz` only inside `orbitlink.rf.atmosphere`)
- Distance / altitude / diameter: `m`
- Transmit power, received power, noise power: `dBm`
- Antenna gains, path loss, attenuation, SNR, margin: `dB` / `dBi`
- Bandwidth: `Hz`
- Timestamps: UTC-aware `datetime`

## Attribution & Licensing Notes

- Orbital data: CelesTrak GP/OMM (`https://celestrak.org/`), cached locally to respect provider usage policy.
- Weather nowcast: Open-Meteo (`https://open-meteo.com/`), **CC BY 4.0** (free tier is non-commercial).
- MATLAB is intentionally excluded from this package and reserved solely for independent academic cross-checking.
