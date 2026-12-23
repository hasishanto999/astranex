# AstraNex Validation Suite (MATLAB Cross-Check)

Independent academic verification of **AstraNex** against **MATLAB R2024b** for the proposal's **Table VIII** acceptance targets:

| Metric | Target |
| --- | --- |
| Link budget (FSPL, SNR, Margin) | ≤ 0.1 dB |
| Pass AOS / LOS start & end | ≤ 5.0 s |
| Elevation angle | ≤ 0.2° |
| 24 h prediction runtime | < 10.0 s |

> **Academic licensing note:** MATLAB is used solely for non-commercial academic verification in the university laboratory and is never imported or bundled by AstraNex.

## How to Run

1. **Generate AstraNex Python baseline CSVs:**
   ```powershell
   cd E:\orbitlink
   .venv\Scripts\python.exe validation\run_python_reference.py
   ```
2. **Run the MATLAB reference script in MATLAB R2024b:**
   ```matlab
   run('E:\orbitlink\validation\matlab_reference.m')
   ```
   This writes `matlab_passes.csv` and `matlab_samples.csv` (and prints the independent Table III RF check even if the Satellite Communications Toolbox is not installed).
3. **Compare both outputs against Table VIII:**
   ```powershell
   .venv\Scripts\python.exe validation\compare_matlab.py
   ```
