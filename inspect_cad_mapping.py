
import cv2
import json
import numpy as np

from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "datasets" / "AI_Sample_CAD"

JSON_PATH = DATASET_DIR / "0000.json"

MASK_PATH = DATASET_DIR / "Mask_00_00.bmp"


# ==========================================
# 1. LOAD JSON
# ==========================================

with open(JSON_PATH, "r") as file:
    data = json.load(file)

print("\n========== JSON STRUCTURE ==========")

print("Data type:", type(data).__name__)

if isinstance(data, dict):

    print("JSON keys:", list(data.keys()))

elif isinstance(data, list):

    print("Total JSON entries:", len(data))


print("\n========== JSON PREVIEW ==========")

print(json.dumps(data, indent=4)[:5000])


# ==========================================
# 2. LOAD CAD MASK
# ==========================================

mask = cv2.imread(
    str(MASK_PATH),
    cv2.IMREAD_UNCHANGED
)

if mask is None:
    raise FileNotFoundError("CAD mask not found.")

print("\n========== MASK INFORMATION ==========")

print("Mask shape:", mask.shape)
print("Mask datatype:", mask.dtype)


# ==========================================
# 3. IDENTIFY UNIQUE PIXEL VALUES
# ==========================================

if mask.ndim == 2:

    unique_values, counts = np.unique(
        mask,
        return_counts=True
    )

    print("\nUnique grayscale pixel values:")

    for value, count in zip(unique_values, counts):

        print(
            f"Pixel: {value} | Count: {count}"
        )

else:

    pixels = mask.reshape(-1, mask.shape[2])

    unique_values, counts = np.unique(
        pixels,
        axis=0,
        return_counts=True
    )

    print("\nUnique color values:")

    for value, count in zip(
        unique_values,
        counts
    ):

        print(
            f"Color: {value.tolist()} | Count: {count}"
        )


print("\nTotal unique pixel values:", len(unique_values))

print("\nCAD mapping inspection completed.")
