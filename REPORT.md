# Hand-over note: stationwatch v0001

The shipped model is version v0001, a logistic regression (C=0.1,
threshold 0.5, seed 7) that estimates the chance a station runs out
of bikes in the next hour. Start the app with
`$env:MODEL_ROOT = "registry"; $env:MODEL_VERSION = "v0001"; python -m stationwatch.serve`
and open http://127.0.0.1:7860.

I chose the model on validation F1, because about one station-hour in
four runs empty and accuracy alone flatters a model that always says
no. The most-common-label baseline proves the point: 0.748 accuracy on
the validation rows and F1 of 0.000, since it finds no empty stations
at all. I tried six candidates, three logistic regressions and three
random forests. The top four finished within 0.01 F1 of each other, so
they are effectively tied; I broke the tie toward the simpler model,
the most regularized logistic regression.

Repeated on seeds 7, 8 and 9, the chosen settings scored validation
F1 from 0.656 to 0.694, mean 0.676, a spread wider than the gap
between the tied candidates. The test rows were scored once, for this
model only: F1 0.706, precision 0.760, recall 0.659. The figure
accuracy alone would hide is the miss count: of 302 test stations that
ran empty, the model missed 103 and raised 63 false alarms.

Everything needed to trace and repeat the work is recorded. Each
version folder holds metadata.json with the settings, the training
data fingerprint, and the library versions; every run is logged in
runs/runs.jsonl. Running `python -m stationwatch.cli sweep` recreates
the files in reports/ with the numbers above.

Where it fails: about one empty station in three gets no warning at
this threshold, so vans will still arrive late sometimes. It was
trained on invented records, not real Lakeshore data, and has not
seen holidays, closures, broken docks, or real weather. Lowering the
warning threshold would catch more empty stations at the cost of more
false alarms; that trade-off was not tested.
