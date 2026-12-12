from pathlib import Path
import traceback

import dill
import gradio as gr
import pandas as pd
import yaml

TARGET = "is_canceled"
ROOT = Path(__file__).resolve().parent.parent   # main project folder (one level above src/)

# Exact 10 categorical columns produced by transformers.py
categorical_columns = [
    "hotel",
    "arrival_date_month",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "agent",
    "customer_type",
]

NUMERIC_INPUTS = ["lead_time", "price_per_night", "required_car_parking_spaces"]
CATEGORICAL_INPUTS = {
    "deposit_type": ["No Deposit", "Non Refund", "Refundable"],
}


def load_resources(data_path: str, model_path: str) -> dict:
    """
    Load the (held-out) test data and the trained model.
    """
    df = pd.read_csv(ROOT / data_path)
    y = df[TARGET]
    x = df.drop(columns=[TARGET])

    # Ensure all categorical columns are clean strings for CatBoost
    for col in categorical_columns:
        if col in x.columns:  
            x[col] = x[col].fillna("Unknown").astype(str)

    with open(ROOT / model_path, "rb") as file:
        model = dill.load(file)

    defaults = x.mode().iloc[[0]].copy()
    numeric_columns = x.select_dtypes(include="number").columns
    defaults.loc[:, numeric_columns] = x[numeric_columns].median().values

    for col in categorical_columns:
        if col in defaults.columns:
            defaults[col] = defaults[col].fillna("Unknown").astype(str)

    return {"X": x, "y": y, "model": model, "defaults": defaults}


def build_app(config_path: str | Path) -> gr.Blocks:
    """
    A Gradio app showing the predicted cancellation risk of hotel bookings.
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)
    res = load_resources(**config)
    n_rows = len(res["X"])

    def verdict(proba: float) -> str:
        label = "Will likely CANCEL" if proba >= 0.3 else "Will likely NOT cancel"
        return f"{label} ({proba:.1%} cancellation probability)"

    def show_booking(index):
        """
        Prediction, real outcome and features for a booking of the test set.
        """
        if index is None:
            return "", "", None
        index = int(index) - 1
        row = res["X"].iloc[[index]].copy()

        for col in categorical_columns:
            if col in row.columns:
                row[col] = row[col].fillna("Unknown").astype(str)

        proba = res["model"].predict_proba(row)[0][1]
        real = "Canceled" if res["y"].iloc[index] == 1 else "Not canceled"

        features = pd.DataFrame(
            {"Feature": row.columns, "Value": row.iloc[0].astype(str).values}
        )
        return verdict(proba), real, features

    def predict_new(*values):
        """
        Prediction for a booking typed in by the user.
        """
        try:
            row = res["defaults"].copy()
            names = NUMERIC_INPUTS + list(CATEGORICAL_INPUTS)

            for name, value in zip(names, values):
                row[name] = value

            for col in categorical_columns:
                if col in row.columns:
                    row[col] = row[col].fillna("Unknown").astype(str)

            proba = res["model"].predict_proba(row)[0][1]
            return verdict(proba)

        except Exception as e:
            print("PREDICTION ERROR:")
            traceback.print_exc()
            return f"Error: {type(e).__name__}: {str(e)}"

    with gr.Blocks(title="Hotel cancellation predictor") as demo:
        gr.Markdown("# Hotel booking cancellation predictor")

        image_path = ROOT / "hotel_banner.jpg"
        
        gr.Image(
                value=str(image_path),
                show_label=False,
                interactive=False,
                height=250,
                container=False
            )

        with gr.Tab("Existing bookings"):
            index = gr.Number(
                label=f"Choose a booking number (1 to {n_rows})",
                minimum=1,
                maximum=n_rows,
                precision=0,
                value=None,
            )
            with gr.Row():
                pred = gr.Textbox(label="Model prediction", interactive=False)
                gold = gr.Textbox(label="Real outcome", interactive=False)
            gr.Markdown("## Booking features")
            table = gr.Dataframe(interactive=False)
            index.change(show_booking, index, [pred, gold, table])

        with gr.Tab("New booking"):
            inputs = [
                gr.Number(label=name, value=float(res["defaults"][name].iloc[0]))
                for name in NUMERIC_INPUTS
            ]
            inputs += [
                gr.Dropdown(choices=choices, value=choices[0], label=name)
                for name, choices in CATEGORICAL_INPUTS.items()
            ]
            button = gr.Button("Predict")
            output = gr.Textbox(label="Model prediction", interactive=False)
            button.click(predict_new, inputs, output)

    return demo


def run_app(config_path: str | Path):
    """
    Launch the hotel cancellation app.
    """
    build_app(config_path).launch(show_error=True, share=True)


if __name__ == "__main__":
    run_app(ROOT / "config.yaml")
 
        