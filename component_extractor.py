
import cv2
import json
import numpy as np
import csv

from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "datasets" / "AI_Sample_CAD"

JSON_PATH = DATASET_DIR / "0000.json"

MASK_PATH = DATASET_DIR / "Mask_00_00.bmp"

OUTPUT_DIR = BASE_DIR / "outputs" / "cad_components"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD JSON MAPPING
# ==========================================

with open(JSON_PATH, "r") as f:
    data = json.load(f)

components = data["Mask_00_00.bmp"]


# ==========================================
# 3. LOAD MASK
# ==========================================

mask = cv2.imread(
    str(MASK_PATH),
    cv2.IMREAD_UNCHANGED
)

if mask is None:
    raise FileNotFoundError("Mask image not found")

# IMPORTANT:
# Mask values are stored in BGR format.
# StencilValue is in channel index 2.

stencil_channel = mask[:, :, 2]

print("Mask dimensions:", mask.shape)
print("Total components:", len(components))


# ==========================================
# 4. EXTRACT EACH COMPONENT
# ==========================================

report = []

overlay = np.zeros(
    (mask.shape[0], mask.shape[1], 3),
    dtype=np.uint8
)

for component in components:

    name = component["Name"]

    stencil = component["StencilValue"]

    # Extract component pixels

    component_mask = (
        stencil_channel == stencil
    ).astype(np.uint8) * 255

    pixel_count = int(
        np.count_nonzero(component_mask)
    )

    if pixel_count > 0:

        # Find bounding rectangle

        x, y, w, h = cv2.boundingRect(
            component_mask
        )

        # Find component center

        M = cv2.moments(component_mask)

        if M["m00"] > 0:

            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])

        else:

            cx, cy = x, y

        status = "PRESENT IN CAD MASK"

        # Generate component visualization

        color = (
            int((stencil * 67) % 255),
            int((stencil * 127) % 255),
            int((stencil * 197) % 255)
        )

        overlay[component_mask > 0] = color

        # Save individual component mask

        output_name = f"component_{stencil:02d}.png"

        cv2.imwrite(
            str(OUTPUT_DIR / output_name),
            component_mask
        )

    else:

        x, y, w, h = 0, 0, 0, 0

        cx, cy = 0, 0

        status = "NO PIXELS IN CAD MASK"

    report.append({
        "ID": stencil,
        "Component": name,
        "Pixels": pixel_count,
        "X": x,
        "Y": y,
        "Width": w,
        "Height": h,
        "Center_X": cx,
        "Center_Y": cy,
        "Status": status
    })

    print(
        f"ID: {stencil:2d} | "
        f"{name:45s} | "
        f"Pixels: {pixel_count:8d} | "
        f"{status}"
    )


# ==========================================
# 5. SAVE COLORED CAD MASK
# ==========================================

cv2.imwrite(
    str(OUTPUT_DIR / "all_components_colored.png"),
    overlay
)


# ==========================================
# 6. SAVE COMPONENT REPORT
# ==========================================

csv_path = OUTPUT_DIR / "cad_component_report.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=report[0].keys()
    )

    writer.writeheader()

    writer.writerows(report)


# ==========================================
# 7. SAVE JSON REPORT
# ==========================================

with open(
    OUTPUT_DIR / "cad_component_report.json",
    "w"
) as f:

    json.dump(report, f, indent=4)


# ==========================================
# 8. FINAL SUMMARY
# ==========================================

valid_components = sum(
    item["Pixels"] > 0 for item in report
)

zero_components = len(report) - valid_components

print("\n========== FINAL SUMMARY ==========")

print("Total components:", len(report))

print("Components with mask pixels:", valid_components)

print("Components with zero mask pixels:", zero_components)

print("\nOutput directory:", OUTPUT_DIR)

print("\nCAD component extraction completed!")
