import os
import sys
import pandas as pd
from collections import defaultdict

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import load_config


def is_image_file(filename):
    return filename.lower().endswith((".jpg", ".jpeg", ".png"))


def analyze_class_distribution(data_dir):
    class_counts = defaultdict(int)

    for root, dirs, files in os.walk(data_dir):
        image_files = [f for f in files if is_image_file(f)]

        if image_files:
            class_name = os.path.basename(root)
            class_counts[class_name] += len(image_files)

    return class_counts


def report_distribution(class_counts):
    df = pd.DataFrame(list(class_counts.items()), columns=["Class", "Count"])
    df = df.sort_values(by="Count", ascending=False)

    total = df["Count"].sum()
    df["Percentage"] = (df["Count"] / total) * 100

    print("\n=== CLASS DISTRIBUTION ===\n")
    print(df.to_string(index=False))

    print("\n=== SUMMARY ===")
    print(f"Total Classes: {len(df)}")
    print(f"Total Images: {total}")
    print(f"Max Samples: {df['Count'].max()}")
    print(f"Min Samples: {df['Count'].min()}")

    imbalance_ratio = df["Count"].max() / df["Count"].min()
    print(f"Imbalance Ratio (max/min): {imbalance_ratio:.2f}")

    # Flag severe imbalance
    if imbalance_ratio > 3:
        print("\n⚠️ WARNING: Significant class imbalance detected!")
    else:
        print("\n✅ Class distribution is reasonably balanced.")


def main():
    config = load_config("config/config.yaml")

    raw_data_path = os.path.join(config["paths"]["raw_data"])

    if not os.path.exists(raw_data_path):
        raise Exception(f"Dataset not found at {raw_data_path}")

    class_counts = analyze_class_distribution(raw_data_path)
    report_distribution(class_counts)


if __name__ == "__main__":
    main()