
import cv2
import numpy as np

from pathlib import Path


# ==========================================
# 1. DEFINE PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "datasets" / "AI_Sample_CAD"

OUTPUT_DIR = BASE_DIR / "outputs" / "image_comparison"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD REFERENCE IMAGE
# ==========================================

reference = cv2.imread(
    str(DATASET_DIR / "BG_00.png"),
    cv2.IMREAD_COLOR
)

if reference is None:
    raise FileNotFoundError("Reference image not found.")


# Resize for faster processing
MAX_WIDTH = 1200

scale = MAX_WIDTH / reference.shape[1]

width = int(reference.shape[1] * scale)
height = int(reference.shape[0] * scale)

reference = cv2.resize(
    reference,
    (width, height)
)

reference_gray = cv2.cvtColor(
    reference,
    cv2.COLOR_BGR2GRAY
)


# ==========================================
# 3. INITIALIZE ORB
# ==========================================

orb = cv2.ORB_create(
    nfeatures=5000
)

ref_keypoints, ref_descriptors = orb.detectAndCompute(
    reference_gray,
    None
)

matcher = cv2.BFMatcher(
    cv2.NORM_HAMMING,
    crossCheck=False
)


# ==========================================
# 4. PROCESS TEST IMAGES
# ==========================================

test_images = [
    "BG_00_TestImage.png",
    "BG_00_TestImage2.png",
    "BG_00_TestImage3.png"
]

for filename in test_images:

    print("\nProcessing:", filename)

    test_path = DATASET_DIR / filename

    test_image = cv2.imread(
        str(test_path),
        cv2.IMREAD_COLOR
    )

    if test_image is None:
        print("Could not load:", filename)
        continue

    test_image = cv2.resize(
        test_image,
        (width, height)
    )

    test_gray = cv2.cvtColor(
        test_image,
        cv2.COLOR_BGR2GRAY
    )


    # ======================================
    # 5. FEATURE DETECTION
    # ======================================

    test_keypoints, test_descriptors = orb.detectAndCompute(
        test_gray,
        None
    )

    if test_descriptors is None:
        print("No features detected.")
        continue

    matches = matcher.knnMatch(
        ref_descriptors,
        test_descriptors,
        k=2
    )

    good_matches = []

    for pair in matches:

        if len(pair) < 2:
            continue

        first, second = pair

        if first.distance < 0.75 * second.distance:
            good_matches.append(first)

    print("Good matches:", len(good_matches))


    # ======================================
    # 6. ESTIMATE HOMOGRAPHY
    # ======================================

    if len(good_matches) < 10:
        print("Insufficient matches. Skipping image.")
        continue

    ref_points = np.float32([
        ref_keypoints[m.queryIdx].pt
        for m in good_matches
    ]).reshape(-1, 1, 2)

    test_points = np.float32([
        test_keypoints[m.trainIdx].pt
        for m in good_matches
    ]).reshape(-1, 1, 2)

    homography, inliers = cv2.findHomography(
        test_points,
        ref_points,
        cv2.RANSAC,
        5.0
    )

    if homography is None:
        print("Alignment failed.")
        continue

    print("RANSAC inliers:", int(inliers.sum()))


    # ======================================
    # 7. ALIGN TEST IMAGE
    # ======================================

    aligned_test = cv2.warpPerspective(
        test_image,
        homography,
        (width, height)
    )


    # ======================================
    # 8. CALCULATE IMAGE DIFFERENCE
    # ======================================

    reference_gray = cv2.cvtColor(
        reference,
        cv2.COLOR_BGR2GRAY
    )

    aligned_gray = cv2.cvtColor(
        aligned_test,
        cv2.COLOR_BGR2GRAY
    )

    difference = cv2.absdiff(
        reference_gray,
        aligned_gray
    )

    # Reduce small pixel-level noise
    blurred = cv2.GaussianBlur(
        difference,
        (5, 5),
        0
    )

    # Threshold the difference
    _, difference_mask = cv2.threshold(
        blurred,
        25,
        255,
        cv2.THRESH_BINARY
    )


    # ======================================
    # 9. REMOVE SMALL NOISE
    # ======================================

    kernel = np.ones(
        (5, 5),
        np.uint8
    )

    difference_mask = cv2.morphologyEx(
        difference_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    difference_mask = cv2.morphologyEx(
        difference_mask,
        cv2.MORPH_CLOSE,
        kernel
    )


    # ======================================
    # 10. HIGHLIGHT CHANGED REGIONS
    # ======================================

    highlighted = reference.copy()

    contours, _ = cv2.findContours(
        difference_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    detected_regions = 0

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < 100:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        cv2.rectangle(
            highlighted,
            (x, y),
            (x + w, y + h),
            (0, 0, 255),
            2
        )

        detected_regions += 1

    print("Changed regions detected:", detected_regions)


    # ======================================
    # 11. SAVE RESULTS
    # ======================================

    image_name = Path(filename).stem

    cv2.imwrite(
        str(OUTPUT_DIR / f"{image_name}_aligned.png"),
        aligned_test
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{image_name}_difference.png"),
        difference_mask
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{image_name}_highlighted.png"),
        highlighted
    )

    print("Results saved successfully.")


print("\nAll test images processed.")
print("Check outputs/image_comparison/")
