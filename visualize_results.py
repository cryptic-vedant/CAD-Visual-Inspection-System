
import cv2
import json
import numpy as np

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "datasets" / "AI_Sample_CAD"

OUTPUT_DIR = BASE_DIR / "outputs" / "component_detection"

# Load component coordinates
with open(OUTPUT_DIR / "component_positions.json") as f:
    rois = json.load(f)

reference = cv2.imread(
    str(DATASET_DIR / "BG_00.png")
)

if reference is None:
    raise FileNotFoundError("Reference image missing")

# Resize reference
width = 1200
height = int(reference.shape[0] * width / reference.shape[1])

reference = cv2.resize(reference, (width, height))

test_images = [
    "BG_00_TestImage.png",
    "BG_00_TestImage2.png",
    "BG_00_TestImage3.png"
]

orb = cv2.ORB_create(nfeatures=5000)

ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)

ref_kp, ref_desc = orb.detectAndCompute(ref_gray, None)

matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

for filename in test_images:

    test = cv2.imread(str(DATASET_DIR / filename))

    if test is None:
        continue

    test = cv2.resize(test, (width, height))

    test_gray = cv2.cvtColor(test, cv2.COLOR_BGR2GRAY)

    test_kp, test_desc = orb.detectAndCompute(test_gray, None)

    if test_desc is None:
        continue

    matches = matcher.knnMatch(test_desc, ref_desc, k=2)

    good = [
        m for pair in matches
        if len(pair) == 2
        for m, n in [pair]
        if m.distance < 0.75 * n.distance
    ]

    if len(good) < 10:
        continue

    src = np.float32([
        test_kp[m.queryIdx].pt for m in good
    ]).reshape(-1, 1, 2)

    dst = np.float32([
        ref_kp[m.trainIdx].pt for m in good
    ]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(
        src, dst, cv2.RANSAC, 5.0
    )

    if H is None:
        continue

    aligned = cv2.warpPerspective(
        test, H, (width, height)
    )

    # Create a side-by-side comparison for each component
    panels = []

    for name, (x, y, w, h) in rois.items():

        ref_crop = reference[y:y+h, x:x+w]
        test_crop = aligned[y:y+h, x:x+w]

        if ref_crop.size == 0 or test_crop.size == 0:
            continue

        ref_crop = cv2.resize(ref_crop, (180, 150))
        test_crop = cv2.resize(test_crop, (180, 150))

        combined = np.hstack((ref_crop, test_crop))

        combined = cv2.copyMakeBorder(
            combined,
            30, 0, 0, 0,
            cv2.BORDER_CONSTANT,
            value=(255, 255, 255)
        )

        cv2.putText(
            combined,
            name,
            (5, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            1
        )

        panels.append(combined)

    if not panels:
        continue

    result = np.vstack(panels)

    output_path = OUTPUT_DIR / (
        Path(filename).stem + "_comparison.png"
    )

    cv2.imwrite(str(output_path), result)

    print("Saved:", output_path)

print("\nVisual comparison completed.")
