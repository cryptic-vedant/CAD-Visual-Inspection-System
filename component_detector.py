
import cv2
import numpy as np
import json

from pathlib import Path


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "datasets" / "AI_Sample_CAD"

OUTPUT_DIR = BASE_DIR / "outputs" / "component_detection"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD REFERENCE IMAGE
# ==========================================

reference = cv2.imread(
    str(DATASET_DIR / "BG_00.png")
)

if reference is None:
    raise FileNotFoundError("Reference image not found.")

MAX_WIDTH = 1200

scale = MAX_WIDTH / reference.shape[1]

width = int(reference.shape[1] * scale)
height = int(reference.shape[0] * scale)

reference = cv2.resize(reference, (width, height))


# ==========================================
# 3. SELECT COMPONENT REGIONS
# ==========================================

component_names = [
    "Upper_Left_Fastener",
    "Upper_Right_Fastener",
    "Center_Fastener",
    "Lower_Left_Fastener",
    "Lower_Right_Fastener"
]

rois = {}

print("\nSELECT THE FIVE FRONT FASTENERS")
print("Drag a rectangle around each fastener.")
print("Press ENTER or SPACE to confirm each selection.")
print("Press ESC to cancel a selection.")

for name in component_names:

    print("\nSelect:", name)

    roi = cv2.selectROI(
        "Select Component Regions",
        reference,
        showCrosshair=True,
        fromCenter=False
    )

    x, y, w, h = map(int, roi)

    if w == 0 or h == 0:
        raise RuntimeError(
            f"Selection cancelled for {name}"
        )

    rois[name] = [x, y, w, h]

cv2.destroyAllWindows()


# Save selected coordinates

with open(
    OUTPUT_DIR / "component_positions.json",
    "w"
) as file:

    json.dump(rois, file, indent=4)


# ==========================================
# 4. PREPARE REFERENCE COMPONENTS
# ==========================================

def preprocess(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    return clahe.apply(gray)


reference_gray = preprocess(reference)


# ==========================================
# 5. INITIALIZE FEATURE MATCHING
# ==========================================

orb = cv2.ORB_create(nfeatures=5000)

ref_keypoints, ref_descriptors = orb.detectAndCompute(
    reference_gray,
    None
)

matcher = cv2.BFMatcher(
    cv2.NORM_HAMMING
)


# ==========================================
# 6. PROCESS TEST IMAGES
# ==========================================

test_images = [
    "BG_00_TestImage.png",
    "BG_00_TestImage2.png",
    "BG_00_TestImage3.png"
]

report = []

for filename in test_images:

    print("\nProcessing:", filename)

    test = cv2.imread(
        str(DATASET_DIR / filename)
    )

    if test is None:
        print("Image not found:", filename)
        continue

    test = cv2.resize(test, (width, height))

    test_gray = preprocess(test)

    test_keypoints, test_descriptors = orb.detectAndCompute(
        test_gray,
        None
    )

    if test_descriptors is None:
        print("Feature detection failed.")
        continue

    matches = matcher.knnMatch(
        test_descriptors,
        ref_descriptors,
        k=2
    )

    good_matches = []

    for pair in matches:

        if len(pair) < 2:
            continue

        first, second = pair

        if first.distance < 0.75 * second.distance:
            good_matches.append(first)

    if len(good_matches) < 10:
        print("Insufficient matches. Skipping.")
        continue

    test_points = np.float32([
        test_keypoints[m.queryIdx].pt
        for m in good_matches
    ]).reshape(-1, 1, 2)

    ref_points = np.float32([
        ref_keypoints[m.trainIdx].pt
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

    inlier_count = int(inliers.sum())

    print("Good matches:", len(good_matches))
    print("RANSAC inliers:", inlier_count)

    # Align test image to reference

    aligned = cv2.warpPerspective(
        test,
        homography,
        (width, height)
    )

    aligned_gray = preprocess(aligned)

    annotated = aligned.copy()


    # ======================================
    # 7. COMPARE INDIVIDUAL COMPONENTS
    # ======================================

    for name, roi in rois.items():

        x, y, w, h = roi

        ref_crop = reference_gray[
            y:y+h, x:x+w
        ]

        test_crop = aligned_gray[
            y:y+h, x:x+w
        ]

        if ref_crop.size == 0 or test_crop.size == 0:
            continue

        # Calculate normalized correlation

        score = cv2.matchTemplate(
            ref_crop,
            test_crop,
            cv2.TM_CCOEFF_NORMED
        )[0][0]

        score = float(score)

        # Preliminary classification only

        if score >= 0.65:
            status = "SIMILAR"
            color = (0, 255, 0)

        else:
            status = "CHANGED - REVIEW"
            color = (0, 165, 255)

        cv2.rectangle(
            annotated,
            (x, y),
            (x+w, y+h),
            color,
            3
        )

        cv2.putText(
            annotated,
            name,
            (x, max(20, y-8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            2
        )

        report.append({
            "Test Image": filename,
            "Component": name,
            "Similarity Score": round(score, 3),
            "Status": status
        })

        print(
            f"{name}: {score:.3f} | {status}"
        )


    # ======================================
    # 8. SAVE ANNOTATED IMAGE
    # ======================================

    output_path = (
        OUTPUT_DIR /
        f"{Path(filename).stem}_inspection.png"
    )

    cv2.imwrite(
        str(output_path),
        annotated
    )


# ==========================================
# 9. SAVE INSPECTION REPORT
# ==========================================

report_path = OUTPUT_DIR / "inspection_report.json"

with open(report_path, "w") as file:

    json.dump(report, file, indent=4)


print("\n================================")
print("COMPONENT INSPECTION COMPLETED")
print("================================")

print("Report:", report_path)
print("Annotated images:", OUTPUT_DIR)
