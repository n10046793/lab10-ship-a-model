"""The Gradio app: load a saved version and answer one station at a time.

The app reads MODEL_ROOT and MODEL_VERSION from the environment, the
way a deployed service would. A missing or out-of-range input gets a
clear message, not a raw error. Asking for a version that does not
exist stops the app with a clear message naming the versions that do.
"""

import os
import sys

import gradio as gr
import pandas as pd

from bike_data import FEATURES
from stationwatch.registry import load_version

# The ranges the training data uses. Inputs outside them are refused.
RANGES = {
    "hour": (5, 22),
    "weekday": (0, 6),
    "temp_c": (-40, 50),
    "rain_mm": (0, 50),
    "capacity": (1, 100),
    "bikes_now": (0, 100),
    "event_nearby": (0, 1),
    "minutes_since_restock": (0, 720),
}


def check_inputs(values):
    """Return a clear error message for bad input, or None if it is fine."""
    for name in FEATURES:
        value = values.get(name)
        if value is None:
            return f"Missing input: {name}. Please fill in every box."
        low, high = RANGES[name]
        if not low <= value <= high:
            return f"{name} must be between {low} and {high}, got {value}."
    if values["bikes_now"] > values["capacity"]:
        return (
            "bikes_now cannot be more than capacity "
            f"({values['bikes_now']} bikes at a station with "
            f"{values['capacity']} docks)."
        )
    return None


def predict_one(model, values):
    """Return the chance (0 to 1) that the station runs empty next hour."""
    row = pd.DataFrame([{name: values[name] for name in FEATURES}])
    return float(model.predict_proba(row)[:, 1][0])


def load_serving_model(environ=None):
    """Load the version named by MODEL_ROOT and MODEL_VERSION."""
    if environ is None:
        environ = os.environ
    root = environ.get("MODEL_ROOT", "registry")
    version = environ.get("MODEL_VERSION", "latest")
    return load_version(root, version)


def build_app(model, metadata):
    threshold = metadata["config"]["threshold"]

    def predict(
        hour,
        weekday,
        temp_c,
        rain_mm,
        capacity,
        bikes_now,
        event_nearby,
        minutes_since_restock,
    ):
        values = {
            "hour": hour,
            "weekday": weekday,
            "temp_c": temp_c,
            "rain_mm": rain_mm,
            "capacity": capacity,
            "bikes_now": bikes_now,
            "event_nearby": event_nearby,
            "minutes_since_restock": minutes_since_restock,
        }
        problem = check_inputs(values)
        if problem:
            raise gr.Error(problem)
        chance = predict_one(model, values)
        warning = "Warning: send a van." if chance >= threshold else "No warning."
        return f"Chance of running empty in the next hour: {chance:.1%}. {warning}"

    with gr.Blocks(title="stationwatch") as app:
        gr.Markdown("# stationwatch: will this station run out of bikes?")
        gr.Markdown(
            f"Serving model version {metadata['version']}. "
            "Fill in the station right now and press Predict."
        )
        inputs = [
            gr.Number(label="Hour of day (5 to 22)", value=8),
            gr.Number(label="Weekday (0 Monday to 6 Sunday)", value=1),
            gr.Number(label="Temperature in C", value=22),
            gr.Number(label="Rain in mm", value=0),
            gr.Number(label="Station capacity (docks)", value=19),
            gr.Number(label="Bikes at the station now", value=2),
            gr.Number(label="Event nearby (0 or 1)", value=1),
            gr.Number(label="Minutes since last restock", value=500),
        ]
        output = gr.Textbox(label="Result")
        gr.Button("Predict").click(predict, inputs=inputs, outputs=output)
    return app


def main():
    try:
        model, metadata = load_serving_model()
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        print(
            "Set MODEL_VERSION to one of the versions listed above, "
            "or save a model version first.",
            file=sys.stderr,
        )
        sys.exit(1)
    root = os.environ.get("MODEL_ROOT", "registry")
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "7860"))
    print(
        f"stationwatch serving {metadata['version']} from {root} on port {port}",
        flush=True,
    )
    build_app(model, metadata).launch(server_name=host, server_port=port)


if __name__ == "__main__":
    main()
