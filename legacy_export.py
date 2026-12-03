"""Export trusted 2025 author pickles as JSON under the fitted estimators' original dependencies."""

import argparse
import json
from pathlib import Path
import pickle
import sys

import numpy as np


def load(path):
    with Path(path).open("rb") as stream:
        return pickle.load(stream)


def metric_map(value):
    """Preserve optional scalar diagnostics without relying on pandas' pickle format."""
    if not hasattr(value, "items"):
        return {}
    return {str(key): float(item) for key, item in value.items()
            if np.isscalar(item) and isinstance(item, (int, float, np.number)) and np.isfinite(item)}


def publish(metadata_path, model_path, output_path, upstream):
    sys.path.insert(0, upstream)
    metadata = load(metadata_path)
    models = load(model_path) if model_path is not None else None
    check = np.vstack([np.zeros(3), np.ones(3), np.random.default_rng(357).uniform(0, 1, (24, 3))])
    exported = {}
    for turbine in ("Turbine_A", "Turbine_B"):
        meta = metadata[turbine]
        scaler = meta["scaler"]
        row = {
            "splits_ns": {split: meta[split].index.asi8.tolist() for split in ("train", "val", "test")},
            "scale": scaler.scale_.tolist(), "offset": scaler.min_.tolist(),
        }
        if models is not None:
            ann = models[f"{turbine}_ANNsmall"][0]
            physics = models[f"{turbine}_PHYSbase"][0]
            if ann.activation != "logistic" or ann.out_activation_ != "identity":
                raise ValueError("Author ANNsmall did not have the expected sigmoid and linear layers")
            row.update({
                "weights": [weight.tolist() for weight in ann.coefs_],
                "intercepts": [intercept.tolist() for intercept in ann.intercepts_],
                "probe_x": check.tolist(), "probe_kw": ann.predict(check).tolist(),
                "author_ann_rmse": metric_map(getattr(ann, "df_rmse", None)),
                "author_phys_rmse": metric_map(getattr(physics, "df_rmse", None)),
                "author_phys_alignment": metric_map(getattr(ann, "df_corr_exp", None)),
            })
        exported[turbine] = row
    Path(output_path).write_text(json.dumps(exported, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--models")
    parser.add_argument("--output", required=True)
    parser.add_argument("--upstream", required=True)
    args = parser.parse_args()
    publish(args.metadata, args.models, args.output, args.upstream)
