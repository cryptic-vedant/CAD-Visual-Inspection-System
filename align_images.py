
import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path


# ==========================================
# 1. DEFINE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "datasets" / "AI_Sample_CAD"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)


# ==========================================
# 2. LOAD IMAGES
# ==========================================

real_image = cv2.imread(
    str(DATASET_DIR / "BG_00.png"),
    cv2.IMREAD_COLOR
)

cad_image = cv2.imread(
    str(DATASET_DIR / "FG_00.png"),
    cv2.IMREAD_COLOR
)

mask_image = cv2.imread(
    str(DATASET_DIR / "Mask_00_00.bmp"),
    cv2.IMREAD_UNCHANGED
)

if real_image is None or cad_image is None or mask_image is None:
    raise FileNotFoundError("Could not load input images.")


# Extract component IDs from red channel
component_mask = mask_image[:, :, 2]


# ==========================================
# 3. RESIZE IMAGES FOR PROCESSING
# ==========================================

MAX_WIDTH = 1200

scale = MAX_WIDTH / real_image.shape[1]

new_width = int(real_image.shape[1] * scale)
new_height = int(real_image.shape[0] * scale)

real_small = cv2.resize(
    real_image,
    (new_width, new_height)
)

cad_small = cv2.resize(
    cad_image,
    (new_width, new_height)
)

mask_small = cv2.resize(
    component_mask,
    (new_width, new_height),
    interpolation=cv2.INTER_NEAREST
)


# ==========================================
# 4. CONVERT TO GRAYSCALE
# ==========================================

real_gray = cv2.cvtColor(
    real_small,
    cv2.COLOR_BGR2GRAY
)

cad_gray = cv2.cvtColor(
    cad_small,
    cv2.COLOR_BGR2GRAY
)


# ==========================================
# 5. DETECT ORB FEATURES
# ==========================================

orb = cv2.ORB_create(
    nfeatures=5000,
    scaleFactor=1.2,
    nlevels=8
)

cad_keypoints, cad_descriptors = orb.detectAndCompute(
    cad_gray,
    None
)

real_keypoints, real_descriptors = orb.detectAndCompute(
    real_gray,
    None
)

print("CAD keypoints:", len(cad_keypoints))
print("Real keypoints:", len(real_keypoints))


# ==========================================
# 6. MATCH FEATURES
# ==========================================

if cad_descriptors is None or real_descriptors is None:
    raise RuntimeError("Could not detect sufficient image features.")

matcher = cv2.BFMatcher(
    cv2.NORM_HAMMING,
    crossCheck=False
)

matches = matcher.knnMatch(
    cad_descriptors,
    real_descriptors,
    k=2
)

good_matches = []

for pair in matches:

    if len(pair) < 2:
        continue

    first, second = pair

    if first.distance < 0.75 * second.distance:
        good_matches.append(first)

print("Good feature matches:", len(good_matches))


# ==========================================
# 7. ESTIMATE HOMOGRAPHY
# ==========================================

if len(good_matches) < 10:
    raise RuntimeError(
        "Not enough feature matches. "
        "Try another alignment technique."
    )

cad_points = np.float32([
    cad_keypoints[m.queryIdx].pt
    for m in good_matches
]).reshape(-1, 1, 2)

real_points = np.float32([
    real_keypoints[m.trainIdx].pt
    for m in good_matches
]).reshape(-1, 1, 2)


homography, inlier_mask = cv2.findHomography(
    cad_points,
    real_points,
    cv2.RANSAC,
    5.0
)

if homography is None:
    raise RuntimeError("Homography estimation failed.")

inliers = int(inlier_mask.sum())

print("RANSAC inliers:", inliers)
print("Total good matches:", len(good_matches))

print("\nHomography matrix:")
print(homography)


# ==========================================
# 8. DISPLAY FEATURE MATCHES
# ==========================================

match_visualization = cv2.drawMatches(
    cad_small,
    cad_keypoints,
    real_small,
    real_keypoints,
    good_matches[:80],
    None,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

cv2.imwrite(
    str(OUTPUT_DIR / "feature_matches.png"),
    match_visualization
)


# ==========================================
# 9. WARP CAD IMAGE TO REAL IMAGE
# ==========================================

aligned_cad = cv2.warpPerspective(
    cad_small,
    homography,
    (new_width, new_height)
)

aligned_mask = cv2.warpPerspective(
    mask_small,
    homography,
    (new_width, new_height),
    flags=cv2.INTER_NEAREST
)


# ==========================================
# 10. CREATE MASK OVERLAY
# ==========================================

rng = np.random.default_rng(42)

colored_mask = np.zeros_like(real_small)

for component_id in np.unique(aligned_mask):

    if component_id == 0:
        continue

    color = rng.integers(
        50, 256, size=3
    ).tolist()

    colored_mask[aligned_mask == component_id] = color


overlay = cv2.addWeighted(
    real_small,
    0.70,
    colored_mask,
    0.30,
    0
)


# ==========================================
# 11. SAVE RESULTS
# ==========================================

cv2.imwrite(
    str(OUTPUT_DIR / "aligned_cad.png"),
    aligned_cad
)

cv2.imwrite(
    str(OUTPUT_DIR / "aligned_component_mask.png"),
    aligned_mask
)

cv2.imwrite(
    str(OUTPUT_DIR / "aligned_overlay.png"),
    overlay
)


# ==========================================
# 12. DISPLAY RESULTS
# ==========================================

images = [
    ("Real Image", real_small),
    ("CAD Warped to Real", aligned_cad),
    ("Aligned Component Overlay", overlay)
]

plt.figure(figsize=(18, 7))

for i, (title, image) in enumerate(images):

    plt.subplot(1, 3, i + 1)

    plt.imshow(
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    )

    plt.title(title)
    plt.axis("off")

plt.tight_layout()
plt.show()


print("\nImage alignment completed.")
print("Check the outputs folder for results.")
