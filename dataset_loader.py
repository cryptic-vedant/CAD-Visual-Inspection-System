
import cv2
import json
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path


# -----------------------------------------
# 1. DEFINE DATASET PATH
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "datasets" / "AI_Sample_CAD"

REAL_IMAGE_PATH = DATASET_DIR / "BG_00.png"
CAD_IMAGE_PATH = DATASET_DIR / "FG_00.png"
MASK_IMAGE_PATH = DATASET_DIR / "Mask_00_00.bmp"
JSON_PATH = DATASET_DIR / "0000.json"


# -----------------------------------------
# 2. LOAD IMAGES
# -----------------------------------------

def load_image(path):

    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if image is None:
        raise FileNotFoundError(f"Cannot load image: {path}")

    return image


real_image = load_image(REAL_IMAGE_PATH)
cad_image = load_image(CAD_IMAGE_PATH)
mask_image = load_image(MASK_IMAGE_PATH)


# -----------------------------------------
# 3. LOAD JSON COMPONENT MAPPING
# -----------------------------------------

with open(JSON_PATH, "r", encoding="utf-8") as file:

    json_data = json.load(file)

# Get the component list from JSON
mask_filename = next(iter(json_data))
components = json_data[mask_filename]


# -----------------------------------------
# 4. EXTRACT MASK PIXEL VALUES
# -----------------------------------------

# OpenCV stores channels in BGR order.
# The component IDs are stored in the red channel.

if mask_image.ndim == 3:
    component_mask = mask_image[:, :, 2]
else:
    component_mask = mask_image


# -----------------------------------------
# 5. DISPLAY DATASET INFORMATION
# -----------------------------------------

print("\n========== DATASET INFORMATION ==========")

print("Real Image Shape:", real_image.shape)
print("CAD Image Shape:", cad_image.shape)
print("Mask Image Shape:", mask_image.shape)

print("\nTotal components in JSON:", len(components))

print("\n========== COMPONENT DETAILS ==========")

for component in components:

    name = component["Name"]
    stencil = component["StencilValue"]

    pixel_count = np.count_nonzero(
        component_mask == stencil
    )

    if pixel_count > 0:
        status = "LABEL FOUND IN MASK"
    else:
        status = "NO PIXELS IN MASK"

    print(
        f"ID: {stencil:2} | "
        f"Name: {name:45} | "
        f"Pixels: {pixel_count:8} | "
        f"{status}"
    )


# -----------------------------------------
# 6. DISPLAY ALL THREE IMAGES
# -----------------------------------------

def to_rgb(image):

    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)

    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    return image


plt.figure(figsize=(18, 7))

plt.subplot(1, 3, 1)
plt.imshow(to_rgb(real_image))
plt.title("Real Physical Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(to_rgb(cad_image))
plt.title("CAD Reference Image")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(
    component_mask,
    cmap="nipy_spectral",
    vmin=0,
    vmax=32
)
plt.title("Component Segmentation Mask")
plt.axis("off")

plt.tight_layout()
plt.show()
