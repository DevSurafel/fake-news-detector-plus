import argparse
import json

import numpy as np
import pandas as pd


def read_args():
    parser = argparse.ArgumentParser(description="Compute histogram bin edges for the speaker credit-history counts.")
    parser.add_argument("--train-data-path", type=str, required=True)
    parser.add_argument("--output-path", type=str, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = read_args()
    train_df = pd.read_json(args.train_data_path, orient="records")
    optimal_credit_bins = {}
    for credit_name in ["barely_true_count",
                        "false_count",
                        "half_true_count",
                        "mostly_true_count",
                        "pants_fire_count"]:
        # Ignore rows with a missing credit history so the bin edges stay finite
        values = pd.to_numeric(train_df[credit_name], errors="coerce").dropna()
        optimal_credit_bins[credit_name] = [float(edge) for edge in np.histogram_bin_edges(values, bins=10)]
    with open(args.output_path, "w") as f:
        print(optimal_credit_bins)
        json.dump(optimal_credit_bins, f)
