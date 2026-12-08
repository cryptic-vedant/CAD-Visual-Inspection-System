
import cv2
import json
import numpy as np

import matplotlib.pyplot as plt

from pathlib import Path


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "datasets" / "AI_Sample_CAD"

OUTPUT_DIR = BASE_DIR / "outputs"

COMPONENT_DIR = OUTPUT_DIR / "individual_components"

OUTPUT_DIR.mkdir(exist_ok=True)
COMPONENT_DIR.mkdir(exist_ok=True)


# ==========================================
# 2. LOAD CAD IMAGE AND MASK
# ==========================================

cad_path = DATASET_DIR / "FG_00.png"
mask_path = DATASET_DIR / "Mask_00_00.bmp"
json_path = DATASET_DIR / "0000.json"

cad_image = cv2.imread(
    str(cad_path),
    cv2.IMREAD_UNCHANGED
)

mask_image = cv2.imread(
    str(mask_path),
    cv2.IMREAD_UNCHANGED
)

if cad_image is None or mask_image is None:
    raise FileNotFoundError("CAD image or mask not found.")

# Convert CAD image to BGR
if cad_image.shape[2] == 4:
    cad_image = cv2.cvtColor(
        cad_image,
        cv2.COLOR_BGRA2BGR
    )

# Extract component IDs from red channel
component_mask = mask_image[:, :, 2]


# ==========================================
# 3. LOAD COMPONENT NAMES
# ==========================================

with open(json_path, "r", encoding="utf-8") as file:
    json_data = json.load(file)

mask_filename = next(iter(json_data))

components = json_data[mask_filename]


# ==========================================
# 4. CREATE COLORED SEGMENTATION MASK
# ==========================================

height, width = component_mask.shape

colored_mask = np.zeros(
    (height, width, 3),
    dtype=np.uint8
)

rng = np.random.default_rng(42)

component_colors = {}

print("\nCOMPONENT VISUALIZATION")
print("-" * 60)

for component in components:

    name = component["Name"]
    stencil = component["StencilValue"]

    # Extract pixels belonging to this component
    binary_mask = (
        component_mask == stencil
    ).astype(np.uint8)

    pixel_count = int(np.count_nonzero(binary_mask))

    if pixel_count == 0:

        print(f"{stencil:2} | {name} | No mask pixels")
        continue

    # Generate a distinct color
    color = rng.integers(
        50, 256, size=3
    ).tolist()

    component_colors[stencil] = color

    # Apply color to the component region
    colored_mask[binary_mask == 1] = color

    # Save individual binary mask
    output_path = (
        COMPONENT_DIR /
        f"part_{stencil:02d}_{name[:30].replace(' ', '_')}.png"
    )

    cv2.imwrite(
        str(output_path),
        binary_mask * 255
    )

    print(
        f"{stencil:2} | {name} | "
        f"Pixels: {pixel_count}"
    )


# ==========================================
# 5. CREATE OVERLAY ON CAD IMAGE
# ==========================================

overlay = cv2.addWeighted(
    cad_image,
    0.65,
    colored_mask,
    0.35,
    0
)

# Draw component boundaries
for stencil in component_colors:

    binary_mask = (
        component_mask == stencil
    ).astype(np.uint8)

    contours, _ = cv2.findContours(
        binary_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cv2.drawContours(
        overlay,
        contours,
        -1,
        (255, 255, 255),
        3
    )


# ==========================================
# 6. SAVE OUTPUT IMAGES
# ==========================================

cv2.imwrite(
    str(OUTPUT_DIR / "colored_component_mask.png"),
    colored_mask
)

cv2.imwrite(
    str(OUTPUT_DIR / "cad_component_overlay.png"),
    overlay
)


# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

def resize_image(image, max_width=1400):

    h, w = image.shape[:2]

    scale = min(1.0, max_width / w)

    return cv2.resize(
        image,
        (int(w * scale), int(h * scale))
    )


cad_display = cv2.cvtColor(
    resize_image(cad_image),
    cv2.COLOR_BGR2RGB
)

mask_display = cv2.cvtColor(
    resize_image(colored_mask),
    cv2.COLOR_BGR2RGB
)

overlay_display = cv2.cvtColor(
    resize_image(overlay),
    cv2.COLOR_BGR2RGB
)

plt.figure(figsize=(18, 8))

plt.subplot(1, 3, 1)
plt.imshow(cad_display)
plt.title("Original CAD Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(mask_display)
plt.title("Colored Component Mask")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(overlay_display)
plt.title("CAD Component Overlay")
plt.axis("off")

plt.tight_layout()

plt.show()


print("\nVisualization completed successfully!")
print("Colored mask saved in outputs/")
print("CAD overlay saved in outputs/")
print("Individual masks saved in outputs/individual_components/")
