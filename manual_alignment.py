
import cv2
import json
import numpy as np
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "datasets" / "AI_Sample_CAD"

JSON_PATH = DATASET_DIR / "0000.json"

CAD_PATH = DATASET_DIR / "FG_00.png"

REAL_PATH = DATASET_DIR / "BG_00_TestImage.png"

MASK_PATH = DATASET_DIR / "Mask_00_00.bmp"

OUTPUT_DIR = BASE_DIR / "outputs" / "alignment"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD COMPONENT JSON
# ==========================================

with open(JSON_PATH, "r") as f:
    data = json.load(f)

components = data["Mask_00_00.bmp"]

print("Total CAD components:", len(components))


# ==========================================
# 3. LOAD IMAGES
# ==========================================

cad = cv2.imread(str(CAD_PATH))

real = cv2.imread(str(REAL_PATH))

mask = cv2.imread(
    str(MASK_PATH),
    cv2.IMREAD_UNCHANGED
)

if cad is None:
    raise FileNotFoundError(f"CAD image not found: {CAD_PATH}")

if real is None:
    raise FileNotFoundError(f"Real image not found: {REAL_PATH}")

if mask is None:
    raise FileNotFoundError(f"Mask image not found: {MASK_PATH}")

print("CAD shape:", cad.shape)
print("Real shape:", real.shape)
print("Mask shape:", mask.shape)


# ==========================================
# 4. RESIZE MASK TO CAD DIMENSIONS
# ==========================================

mask = cv2.resize(
    mask,
    (cad.shape[1], cad.shape[0]),
    interpolation=cv2.INTER_NEAREST
)

print("Mask resized to CAD dimensions:", mask.shape)


# ==========================================
# 5. RESIZE IMAGES FOR POINT SELECTION
# ==========================================

def resize_image(image, width=900):

    h, w = image.shape[:2]

    scale = width / w

    return cv2.resize(
        image,
        (width, int(h * scale))
    )


cad_display = resize_image(cad)

real_display = resize_image(real)

cad_points = []

real_points = []


# ==========================================
# 6. MOUSE CALLBACK
# ==========================================

def select_points(event, x, y, flags, param):

    points = param["points"]

    if event == cv2.EVENT_LBUTTONDOWN:

        if len(points) < 4:

            points.append((x, y))

            print(
                f"Point {len(points)} selected: {(x, y)}"
            )


# ==========================================
# 7. SELECT FOUR CAD CORNERS
# ==========================================

print("\n========== CAD POINT SELECTION ==========")

print("Select four corners of the FRONT FACE.")

print("Order:")
print("1. Top-left")
print("2. Top-right")
print("3. Bottom-right")
print("4. Bottom-left")

print("Press ENTER after selecting all four points.")

cv2.namedWindow("CAD Image")

cv2.setMouseCallback(
    "CAD Image",
    select_points,
    {"points": cad_points}
)

while True:

    display = cad_display.copy()

    for i, point in enumerate(cad_points):

        cv2.circle(
            display,
            point,
            7,
            (0, 255, 0),
            -1
        )

        cv2.putText(
            display,
            str(i + 1),
            point,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    cv2.imshow("CAD Image", display)

    key = cv2.waitKey(20) & 0xFF

    if key == 13 and len(cad_points) == 4:
        break

    if key == 27:
        raise RuntimeError("CAD selection cancelled")

cv2.destroyAllWindows()


# ==========================================
# 8. SELECT FOUR REAL IMAGE CORNERS
# ==========================================

print("\n========== REAL IMAGE POINT SELECTION ==========")

print("Select the SAME four front-face corners.")

cv2.namedWindow("Real Image")

cv2.setMouseCallback(
    "Real Image",
    select_points,
    {"points": real_points}
)

while True:

    display = real_display.copy()

    for i, point in enumerate(real_points):

        cv2.circle(
            display,
            point,
            7,
            (0, 255, 0),
            -1
        )

        cv2.putText(
            display,
            str(i + 1),
            point,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    cv2.imshow("Real Image", display)

    key = cv2.waitKey(20) & 0xFF

    if key == 13 and len(real_points) == 4:
        break

    if key == 27:
        raise RuntimeError("Real image selection cancelled")

cv2.destroyAllWindows()


# ==========================================
# 9. CONVERT POINTS TO ORIGINAL COORDINATES
# ==========================================

cad_scale_x = cad.shape[1] / cad_display.shape[1]

cad_scale_y = cad.shape[0] / cad_display.shape[0]

real_scale_x = real.shape[1] / real_display.shape[1]

real_scale_y = real.shape[0] / real_display.shape[0]


src = np.float32([
    [x * cad_scale_x, y * cad_scale_y]
    for x, y in cad_points
])

dst = np.float32([
    [x * real_scale_x, y * real_scale_y]
    for x, y in real_points
])


# ==========================================
# 10. CALCULATE PERSPECTIVE TRANSFORMATION
# ==========================================

H = cv2.getPerspectiveTransform(src, dst)

print("\nPerspective transformation calculated.")


# ==========================================
# 11. ALIGN CAD IMAGE
# ==========================================

aligned_cad = cv2.warpPerspective(
    cad,
    H,
    (real.shape[1], real.shape[0])
)


# ==========================================
# 12. ALIGN CAD MASK
# ==========================================

aligned_mask = cv2.warpPerspective(
    mask,
    H,
    (real.shape[1], real.shape[0]),
    flags=cv2.INTER_NEAREST
)


# ==========================================
# 13. SAVE ALIGNED IMAGES
# ==========================================

cv2.imwrite(
    str(OUTPUT_DIR / "aligned_cad.png"),
    aligned_cad
)

cv2.imwrite(
    str(OUTPUT_DIR / "aligned_mask.png"),
    aligned_mask
)


# ==========================================
# 14. CREATE COLORED ALIGNED MASK
# ==========================================

# Stencil values are stored in channel 2 (BGR)

aligned_channel = aligned_mask[:, :, 2]

colored_mask = np.zeros(
    (
        aligned_mask.shape[0],
        aligned_mask.shape[1],
        3
    ),
    dtype=np.uint8
)

for component in components:

    stencil = component["StencilValue"]

    color = (
        int((stencil * 67) % 255),
        int((stencil * 127) % 255),
        int((stencil * 197) % 255)
    )

    colored_mask[aligned_channel == stencil] = color


cv2.imwrite(
    str(OUTPUT_DIR / "aligned_mask_colored.png"),
    colored_mask
)


# ==========================================
# 15. CREATE OVERLAY
# ==========================================

overlay = cv2.addWeighted(
    real,
    0.6,
    aligned_cad,
    0.4,
    0
)

cv2.imwrite(
    str(OUTPUT_DIR / "alignment_overlay.png"),
    overlay
)


# ==========================================
# 16. SAVE ORIGINAL REAL IMAGE
# ==========================================

cv2.imwrite(
    str(OUTPUT_DIR / "real_image.png"),
    real
)


# ==========================================
# 17. FINAL SUMMARY
# ==========================================

print("\n====================================")

print("IMAGE ALIGNMENT COMPLETED")

print("====================================")

print("CAD image:", "aligned_cad.png")

print("Aligned mask:", "aligned_mask.png")

print("Colored mask:", "aligned_mask_colored.png")

print("Overlay:", "alignment_overlay.png")

print("\nOutput directory:")

print(OUTPUT_DIR)
