import os
from pathlib import Path
import joblib
import pandas as pd
import gradio as gr

MODEL_PATH = Path(__file__).resolve().parent / "creditability_model.joblib"
bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
feat_cols = bundle["feature_names"]
defaults = bundle["defaults"]
pos_lbl = bundle["pos_label"]
pos_idx = list(model.classes_).index(pos_lbl)

key_candidates = [c for c in ["Age", "Credit Amount", "Duration of Credit (month)", "Credit History", "Purpose"] if c in feat_cols]
if not key_candidates:
    key_candidates = feat_cols[:min(4, len(feat_cols))]

def predict_creditability(*inputs_list):
    row = {col: float(defaults.get(col, 0.0)) for col in feat_cols}
    for col, val in zip(key_candidates, inputs_list):
        if val is not None:
            row[col] = float(val)
    X_input = pd.DataFrame([row], columns=feat_cols)
    pred = model.predict(X_input)[0]
    prob = float(model.predict_proba(X_input)[0][pos_idx])
    label = "Good Creditability" if pred == pos_lbl else "Bad Creditability"
    return label, f"{prob:.1%}"

with gr.Blocks(title="Creditability Prediction") as demo:
    gr.Markdown(f"# Creditability Prediction ({bundle.get('model_name', 'Model')})")
    inputs_ui = [gr.Number(label=col, value=float(defaults.get(col, 0.0))) for col in key_candidates]
    btn = gr.Button("Predict Creditability", variant="primary")
    out_label = gr.Textbox(label="Prediction")
    out_prob = gr.Textbox(label="Estimated Probability of Good Creditability")
    btn.click(predict_creditability, inputs=inputs_ui, outputs=[out_label, out_prob])

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port, share=False)
