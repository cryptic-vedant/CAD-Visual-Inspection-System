
import cv2
import numpy as np
import json
import csv
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "datasets" / "AI_Sample_CAD"

OUTPUT_DIR = BASE_DIR / "outputs" / "component_presence"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CAD_PATH = OUTPUT_DIR.parent / "alignment" / "aligned_cad.png"
REAL_PATH = OUTPUT_DIR.parent / "alignment" / "real_image.png"
MASK_PATH = OUTPUT_DIR.parent / "alignment" / "aligned_mask.png"

JSON_PATH = DATASET_DIR / "0000.json"

# ==========================================
# 2. LOAD FILES
# ==========================================

real = cv2.imread(str(REAL_PATH))
cad = cv2.imread(str(CAD_PATH))
mask = cv2.imread(str(MASK_PATH), cv2.IMREAD_UNCHANGED)

if real is None:
    raise FileNotFoundError(f"Real image not found: {REAL_PATH}")

if cad is None:
    raise FileNotFoundError(f"CAD image not found: {CAD_PATH}")

if mask is None:
    raise FileNotFoundError(f"Mask not found: {MASK_PATH}")

with open(JSON_PATH, "r") as f:
    data = json.load(f)

# Get component information
components = data["Mask_00_00.bmp"]

# ==========================================
# 3. PREPARE MASK
# ==========================================

# Previous inspection showed stencil values
# stored in the third OpenCV channel.

if len(mask.shape) == 3:
    stencil_mask = mask[:, :, 2]
else:
    stencil_mask = mask

# Ensure all images have matching dimensions
height, width = real.shape[:2]

if stencil_mask.shape != (height, width):
    raise ValueError(
        "Aligned mask and real image dimensions do not match."
    )

gray = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY)

# Detect edges in the real image
edges = cv2.Canny(gray, 50, 150)

# Output visualization
highlighted = real.copy()
overlay = real.copy()

results = []

# ==========================================
# 4. COMPONENT INSPECTION
# ==========================================

print("\n========== COMPONENT PRESENCE INSPECTION ==========\n")

for component in components:

    name = component["Name"]
    stencil = component["StencilValue"]

    # Extract pixels belonging to this component
    component_mask = (stencil_mask == stencil)

    pixel_count = np.count_nonzero(component_mask)

    # --------------------------------------
    # Components with zero mask pixels
    # --------------------------------------

    if pixel_count == 0:

        status = "NOT_REPRESENTED_IN_MASK"
        edge_ratio = 0
        contrast = 0
        bbox = None

    else:

        # Find component bounding box
        ys, xs = np.where(component_mask)

        x1 = int(xs.min())
        y1 = int(ys.min())
        x2 = int(xs.max())
        y2 = int(ys.max())

        bbox = [x1, y1, x2, y2]

        # Extract corresponding real image region
        roi = gray[y1:y2+1, x1:x2+1]

        roi_edges = edges[y1:y2+1, x1:x2+1]

        roi_mask = component_mask[y1:y2+1, x1:x2+1]

        # Calculate image edge density
        component_edges = roi_edges[roi_mask]

        if len(component_edges) > 0:

            edge_ratio = float(
                np.mean(component_edges > 0)
            )

        else:
            edge_ratio = 0

        # Calculate grayscale contrast
        component_pixels = roi[roi_mask]

        contrast = float(
            np.std(component_pixels)
        )

        # ----------------------------------
        # Preliminary classification
        # ----------------------------------

        if pixel_count < 80:

            status = "NEEDS_REVIEW"

        elif name.lower() == "box":

            status = "STRUCTURAL_COMPONENT"

        elif edge_ratio >= 0.015 and contrast >= 8:

            status = "LIKELY_PRESENT"

        else:

            status = "POTENTIALLY_ABSENT"

        # ----------------------------------
        # Draw component highlighting
        # ----------------------------------

        if status == "LIKELY_PRESENT":
            color = (0, 255, 0)       # Green

        elif status == "POTENTIALLY_ABSENT":
            color = (0, 0, 255)       # Red

        else:
            color = (0, 165, 255)     # Orange

        # Highlight component mask
        overlay[component_mask] = color

        # Draw bounding rectangle
        cv2.rectangle(
            highlighted,
            (x1, y1),
            (x2, y2),
            color,
            3
        )

        # Add component name
        cv2.putText(
            highlighted,
            name[:22],
            (x1, max(25, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

    # --------------------------------------
    # Store inspection results
    # --------------------------------------

    results.append({
        "Component": name,
        "StencilValue": stencil,
        "MaskPixels": int(pixel_count),
        "EdgeRatio": round(edge_ratio, 4),
        "Contrast": round(contrast, 2),
        "BoundingBox": bbox,
        "Status": status
    })

    print(
        f"{name[:35]:35} | "
        f"Edges: {edge_ratio:.3f} | "
        f"Status: {status}"
    )

# ==========================================
# 5. CREATE TRANSPARENT OVERLAY
# ==========================================

highlighted_overlay = cv2.addWeighted(
    overlay,
    0.35,
    real,
    0.65,
    0
)

# ==========================================
# 6. SAVE OUTPUT IMAGES
# ==========================================

cv2.imwrite(
    str(OUTPUT_DIR / "component_highlights.png"),
    highlighted_overlay
)

cv2.imwrite(
    str(OUTPUT_DIR / "component_bounding_boxes.png"),
    highlighted
)

# ==========================================
# 7. SAVE JSON REPORT
# ==========================================

with open(
    OUTPUT_DIR / "presence_report.json",
    "w"
) as f:

    json.dump(results, f, indent=4)

# ==========================================
# 8. SAVE CSV REPORT
# ==========================================

with open(
    OUTPUT_DIR / "presence_report.csv",
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

# ==========================================
# 9. FINAL SUMMARY
# ==========================================

present = sum(
    r["Status"] == "LIKELY_PRESENT"
    for r in results
)

absent = sum(
    r["Status"] == "POTENTIALLY_ABSENT"
    for r in results
)

review = sum(
    r["Status"] in [
        "NEEDS_REVIEW",
        "NOT_REPRESENTED_IN_MASK",
        "STRUCTURAL_COMPONENT"
    ]
    for r in results
)

print("\n======================================")
print("COMPONENT INSPECTION COMPLETED")
print("======================================")

print("Total components:", len(results))
print("Likely present:", present)
print("Potentially absent:", absent)
print("Needs review / special status:", review)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")
print("1. component_highlights.png")
print("2. component_bounding_boxes.png")
print("3. presence_report.json")
print("4. presence_report.csv")
