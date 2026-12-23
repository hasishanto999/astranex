% AstraNex Independent Academic Cross-Check (MATLAB R2024b)
% ---------------------------------------------------------
% Purpose: Verify AstraNex Python outputs against an independent MATLAB
%          reference for Table VIII acceptance targets:
%            - Link budget (FSPL, SNR, Margin): <= 0.1 dB
%            - Pass AOS / LOS times:            <= 5.0 s
%            - Elevation angle:                 <= 0.2 deg
%
% Licensing: Academic/non-commercial verification ONLY (see proposal).
%            Do not call or bundle MATLAB in the AstraNex product.
%
% Outputs:
%   validation/matlab_passes.csv
%   validation/matlab_samples.csv

clear; clc;

scriptDir = fileparts(mfilename('fullpath'));
cfgPath = fullfile(scriptDir, 'reference_case.json');
cfg = jsondecode(fileread(cfgPath));

tlePath = fullfile(scriptDir, cfg.tle_file);
cLight = 299792458.0;

% Parse UTC window
startTime = datetime(cfg.window.start_utc, 'InputFormat', "yyyy-MM-dd'T'HH:mm:ss'Z'", 'TimeZone', 'UTC');
stopTime  = startTime + hours(cfg.window.duration_hours);
stepSec   = cfg.window.sample_step_s;
maskDeg   = cfg.window.min_elevation_deg;

% Check if Satellite Communications Toolbox is available
hasSatCom = ~isempty(which('satelliteScenario'));

if hasSatCom
    fprintf('Running full orbit + RF cross-check using Satellite Communications Toolbox...\n');
    sc = satelliteScenario(startTime, stopTime, stepSec);
    sat = satellite(sc, tlePath, 'OrbitPropagator', 'sgp4');
    gs = groundStation(sc, ...
        'Name', cfg.station.name, ...
        'Latitude', cfg.station.latitude_deg, ...
        'Longitude', cfg.station.longitude_deg, ...
        'Altitude', cfg.station.altitude_m, ...
        'MinElevationAngle', maskDeg);

    ac = access(sat, gs);
    intv = accessIntervals(ac);

    nPasses = height(intv);
    fprintf('Found %d passes above %.1f deg.\n', nPasses, maskDeg);

    passRows = cell(nPasses, 4);
    sampleRows = {};

    N_dbm = -174.0 + 10.0 * log10(cfg.rf.bandwidth_hz) + cfg.rf.noise_figure_db;

    for p = 1:nPasses
        aos = intv.StartTime(p);
        los = intv.EndTime(p);
        aos.TimeZone = 'UTC';
        los.TimeZone = 'UTC';
        durSec = seconds(los - aos);

        passRows{p, 1} = p;
        passRows{p, 2} = char(aos, "yyyy-MM-dd'T'HH:mm:ss.SSS'Z'");
        passRows{p, 3} = char(los, "yyyy-MM-dd'T'HH:mm:ss.SSS'Z'");
        passRows{p, 4} = durSec;

        % Sample pass from AOS to LOS at fixed step
        tVec = aos:seconds(stepSec):los;
        if tVec(end) < los
            tVec = [tVec, los];
        end

        for k = 1:numel(tVec)
            [az_k, el_k, d_m] = aer(gs, sat, tVec(k));
            fspl = 20.0 * log10((4.0 * pi * d_m * cfg.rf.frequency_hz) / cLight);
            p_rx = cfg.rf.tx_power_dbm + cfg.rf.tx_gain_dbi + cfg.rf.rx_gain_dbi ...
                   - fspl - cfg.rf.atm_loss_db - cfg.rf.other_loss_db;
            snr = p_rx - N_dbm;
            margin = snr - cfg.rf.required_snr_db;

            sampleRows(end+1, :) = { ... %#ok<SAGROW>
                p, ...
                char(tVec(k), "yyyy-MM-dd'T'HH:mm:ss.SSS'Z'"), ...
                az_k, el_k, d_m, fspl, snr, margin ...
            };
        end
    end

    passesTable = cell2table(passRows, ...
        'VariableNames', {'pass_index', 'aos_utc', 'los_utc', 'duration_s'});
    samplesTable = cell2table(sampleRows, ...
        'VariableNames', {'pass_index', 'timestamp_utc', 'azimuth_deg', 'elevation_deg', ...
                          'slant_range_m', 'fspl_db', 'snr_db', 'margin_db'});

    writetable(passesTable, fullfile(scriptDir, 'matlab_passes.csv'));
    writetable(samplesTable, fullfile(scriptDir, 'matlab_samples.csv'));
    fprintf('Saved matlab_passes.csv and matlab_samples.csv\n');
else
    fprintf('WARNING: Satellite Communications Toolbox not found.\n');
    fprintf('Running RF-only Table III verification check instead...\n');
end

% Independent Table III RF check (always runs even without SatCom Toolbox)
Re = 6371000.0;
h = 550000.0;
elList = [10, 30, 60, 90];
N_dbm = -174.0 + 10.0 * log10(cfg.rf.bandwidth_hz) + cfg.rf.noise_figure_db;
fprintf('\n--- Table III Independent RF Check (N = %.2f dBm) ---\n', N_dbm);
fprintf('El(deg)  Range(km)  FSPL(dB)  SNR(dB)  Margin(dB)\n');
for el = elList
    s = sind(el);
    d_m = sqrt((Re*s)^2 + (Re+h)^2 - Re^2) - Re*s;
    fspl = 20.0 * log10((4.0 * pi * d_m * cfg.rf.frequency_hz) / cLight);
    p_rx = cfg.rf.tx_power_dbm + cfg.rf.tx_gain_dbi + cfg.rf.rx_gain_dbi - fspl - cfg.rf.other_loss_db;
    snr = p_rx - N_dbm;
    margin = snr - cfg.rf.required_snr_db;
    fprintf('%6.1f  %9.1f  %8.2f  %7.2f  %+10.2f\n', el, d_m/1000.0, fspl, snr, margin);
end
