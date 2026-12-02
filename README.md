# stationwatch: will this station run out of bikes?

Model card: registry/v0001/MODEL_CARD.md

Run: `$env:MODEL_ROOT = "registry"; $env:MODEL_VERSION = "v0001"; python -m stationwatch.serve`

## What it does

stationwatch estimates the chance that a Lakeshore Bike Share station
runs out of bikes in the next hour, so the operations team can send a
van early. It is trained on 6,000 invented station-hour records made by
`bike_data.py` (given, unchanged). The shipped model is version v0001,
a logistic regression. A Gradio app serves it on port 7860.

## How to run it

Create the environment and install the package (run every command from
the repository root):

```
conda env create -f environment.yml
conda activate lab10-ship-a-model
```

`environment.yml` installs the pinned packages from
`requirements-dev.txt`, including this package in editable mode
(`pip install -e .`).

Run the full sweep (baseline, six candidates, seed repeats, one test
score, two saved versions, and the files in `reports/`):

```
python -m stationwatch.cli sweep
```

Run one training run from a config file, and save it as a new version:

```
python -m stationwatch.cli train --config configs/forest.yaml --save
```

Start the app (see "Running the app" below):

```
$env:MODEL_ROOT = "registry"; $env:MODEL_VERSION = "v0001"; python -m stationwatch.serve
```

Check it. All three must pass with no errors:

```
python -m ruff format --check .
python -m ruff check .
python -m pytest
```

Reproducing a run: `python -m stationwatch.cli sweep` recreates
`reports/results.csv` and `reports/final.json` with the same numbers
quoted here and in REPORT.md, and appends every run to
`runs/runs.jsonl`. It also saves two fresh model versions; the
committed v0001 and v0002 stay untouched, because a save never
overwrites an earlier version.

Errors and exit codes: there are no custom exit codes beyond the usual
0 for success and 1 for failure. The app exits with code 1 and a clear
message if MODEL_VERSION names a version that does not exist. A
misspelled or invalid setting stops any command at startup with a
ValueError that names the setting.

## Configuration

Settings live in a frozen `Config` dataclass and are checked when it is
built. They are read in layers, weakest first, and the last layer wins:

1. Defaults in the code (`src/stationwatch/config.py`).
2. A YAML file (`configs/base.yaml`, `configs/forest.yaml`).
3. Environment variables starting with `STATIONWATCH_`, for example
   `STATIONWATCH_SEED=99`.
4. Command-line options, for example `--seed 5`.

`.env.example` names the settings without any secret values. Copy it
to `.env` for your own use; `.env` is git-ignored and never committed.
There are no secrets in this project.

## Data and split

`bike_data.py` makes 6,000 invented station-hours with eight features
(hour, weekday, temp_c, rain_mm, capacity, bikes_now, event_nearby,
minutes_since_restock) and the label `runs_empty`. About one row in
four is labelled 1. The data is split once, before anything is fitted,
into training, validation and test rows (60/20/20, stratified, seed 7).
Every run stores a fingerprint (a hash of the exact training rows) so a
result can be traced to the data that produced it. The test rows were
used once, for the chosen model only.

## Experiments

I chose models on validation F1. Accuracy alone would flatter a
useless model here: the most-common-label baseline scores 0.748
accuracy on the validation rows while finding no empty stations at all
(F1 0.000). F1 balances the two mistakes that matter, missed empty
stations and false alarms.

Six candidates were tried (full table in `reports/results.csv`, every
run logged in `runs/runs.jsonl`): logistic regression with C of 0.1,
1.0 and 10.0, and random forests of 50 trees, 200 trees, and 200 trees
with max depth 8. Validation F1 ranged from 0.657 to 0.685. The top
four candidates sit within 0.01 of each other, and repeating the chosen
settings on seeds 7, 8 and 9 gave F1 from 0.656 to 0.694 (mean 0.676),
so the top four are effectively tied. The tie was broken in favour of
the simpler model: logistic regression with C=0.1, the most regularized
of the tied candidates. Scored once on the test rows, it gave F1 0.706,
precision 0.760, recall 0.659 and accuracy 0.862.

## Versions

- `registry/v0001`: logistic regression, C=0.1. This is the shipped
  version.
- `registry/v0002`: random forest, 200 trees, max depth 8. Kept for
  comparison; not shipped.

Each version folder holds `model.joblib`, `metadata.json` (settings,
metrics, data fingerprint, library versions, and the hash of the model
file) and `MODEL_CARD.md`, generated from the metadata. Loading
recomputes the hash and refuses a file that does not match.

Warning: joblib model files are pickles, and loading a pickle can run
code contained in the file. This project only loads model files it
saved itself. Never load a model file from another person unless you
fully trust where it came from.

## Running the app

The app loads the version named by two environment variables:
`MODEL_ROOT` (the registry folder) and `MODEL_VERSION` (for example
`v0001`, or `latest`). It takes the eight station inputs and returns
the chance of running empty in the next hour. A missing or
out-of-range input gets a clear message, not a raw error.

The shipped version is v0001. The app serves the version MODEL_VERSION
names; saving a new version does not change what is served until
MODEL_VERSION changes. Evidence from running the app is in
`reports/app_check.txt`.

## Tests

Run `python -m pytest`. The tests cover: config precedence from file
to environment to override (parametrized); invalid and misspelled
settings stopping with a clear message; split sizes and no overlap
between the three parts; identical metrics and fingerprint for the
same settings, and a different fingerprint for a different seed; the
chosen model kind beating the most-common-label baseline on F1; the
run log recording runs and finding the best one; two saves giving two
versions without overwriting, loaded by name and as latest; a damaged
model file being refused on load; the model card carrying the required
headings and the baseline; and the app giving a probability for good
input and a clear message for missing or out-of-range input.

## Limitations

The model was trained on invented records, not real Lakeshore Bike
Share data. It has not seen real rider behaviour, real weather,
holidays, station closures, broken docks, or bikes taken out of
service. On the test rows it missed 103 of the 302 stations that ran
empty and raised 63 false alarms, so about one empty station in three
gets no warning at the current threshold. It was not tested on
stations with capacities outside the training values, and it cannot
say why a station emptied.
