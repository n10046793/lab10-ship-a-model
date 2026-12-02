# Model card: stationwatch v0002

## Intended use

Warn the Lakeshore Bike Share operations team, one hour ahead, that a station is likely to run out of bikes, so a van can be sent early. It is a warning tool for staff, not a promise to riders, and it must not be used to judge individual staff or riders.

## Model

Model type: forest (C=1.0, n_estimators=200, max_depth=8, threshold=0.5, seed=7). Saved 2026-12-02T14:57:24 with scikit-learn 1.9.1.

## Data

Invented station-hour records from bike_data.py (make_station_hours, default arguments), split once into training, validation and test rows (60/20/20, stratified). Training data fingerprint: 17f3e48011794645.

## Results

Validation (chosen on F1): F1 0.685, precision 0.751, recall 0.629, accuracy 0.854.
Most-common-label baseline on the same validation rows: F1 0.000, precision 0.000, recall 0.000, accuracy 0.748. The baseline finds no empty stations at all, which is why accuracy alone is not used.
The test rows were not scored for this version. They were scored once, for the shipped version only.

## Limits

The model was trained on invented station-hour records, not on real Lakeshore Bike Share data, so it has not seen real rider behaviour, real weather, holidays, station closures, broken docks, or bikes taken out of service. It has not been tested on stations with capacities outside the training values, and it knows nothing about why a station emptied. Treat its output as a prompt to check, not as a fact.
