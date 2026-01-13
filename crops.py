import cv2
import numpy as np
import os

import cv2
import numpy as np
import os

def crop_floor_plans(image_path, output_folder="cropped_plans", show_preview=True):
    """
    Detect and crop individual floor plans from a composite image.
    Works with 6 plans arranged loosely in 2 rows and 3 columns.
    """

    # Load image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load: {image_path}")

    H, W = img.shape[:2]
    print(f"Loaded image: {W} x {H}")

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Detect strong edges (floor plan border lines)
    edges = cv2.Canny(gray, 50, 150)

    # Close gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    # Find contours
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)

        area = w * h
        area_percent = area / (W * H) * 100

        # Filter: each floor plan is ~10–20% of the full image
        if 5 < area_percent < 30:
            candidates.append((x, y, w, h))

    if len(candidates) < 6:
        print("⚠️ Detected fewer than 6 regions — using fallback grid mode.")
        return crop_floor_plans_grid_based(image_path, output_folder)

    # Sort into 2 rows and 3 columns
    candidates = sorted(candidates, key=lambda b: (b[1], b[0]))

    # Create output folder
    os.makedirs(output_folder, exist_ok=True)

    cropped_paths = []
    preview = img.copy()

    for i, (x, y, w, h) in enumerate(candidates[:6]):
        # Add padding
        pad = 20
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(W, x + w + pad)
        y2 = min(H, y + h + pad)

        crop = img[y1:y2, x1:x2]

        out_path = os.path.join(output_folder, f"plan_{i+1}.jpg")
        cv2.imwrite(out_path, crop)
        cropped_paths.append(out_path)

        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(preview, f"{i+1}", (x1 + 10, y1 + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0), 3)

        print(f"✓ Saved: {out_path} ({crop.shape[1]}x{crop.shape[0]})")

    # Save preview
    preview_path = os.path.join(output_folder, "preview.jpg")
    cv2.imwrite(preview_path, preview)
    print(f"Preview saved: {preview_path}")

    if show_preview:
        try:
            cv2.imshow("Detected", preview)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except:
            pass  # headless environment

    return cropped_paths


def crop_floor_plans_grid_based(image_path, output_folder="cropped_grid", rows=2, cols=3):
    """
    Grid fallback method: Works when detection fails.
    """

    img = cv2.imread(image_path)
    H, W = img.shape[:2]

    crop_w = W // cols
    crop_h = H // rows

    os.makedirs(output_folder, exist_ok=True)

    paths = []
    index = 1

    for r in range(rows):
        for c in range(cols):
            x1 = c * crop_w
            y1 = r * crop_h
            x2 = x1 + crop_w
            y2 = y1 + crop_h

            crop = img[y1:y2, x1:x2]
            out_path = os.path.join(output_folder, f"plan_{index}.jpg")
            cv2.imwrite(out_path, crop)
            paths.append(out_path)

            print(f"✓ Grid Saved: {out_path}")
            index += 1

    return paths
def crop_floor_plans_by_inner_borders(image_path, output_folder="cropped_plans"):
    """
    Detect the 6 inner floor plan rectangles by finding rectangular contours,
    ignoring the big outer border.
    """

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Could not load image.")

    H, W = img.shape[:2]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ---- FIXED: ADAPTIVE THRESHOLD (works for faint borders!) ----
    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        41, 7
    )

    # Close small breaks in lines
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Find contours
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    rectangles = []

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h

        # Reject tiny noise
        if area < (W * H * 0.005):
            continue

        # Reject extremely large (outer border)
        if area > (W * H * 0.7):
            continue

        # ---- KEY: verify contour is rectangular using approxPolyDP ----
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

        if len(approx) == 4:       # it's a rectangle
            rectangles.append((x, y, w, h))

    # Expect 6 rectangles
    if len(rectangles) < 6:
        raise ValueError(f"Detected only {len(rectangles)} rectangles — border too faint or image different.")

    # Sort top-bottom, then left-right
    rectangles = sorted(rectangles, key=lambda b: (b[1], b[0]))

    os.makedirs(output_folder, exist_ok=True)
    cropped_paths = []
    preview = img.copy()

    for i, (x, y, w, h) in enumerate(rectangles[:6]):
        pad = 15
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(W, x + w + pad)
        y2 = min(H, y + h + pad)

        crop = img[y1:y2, x1:x2]
        out_path = os.path.join(output_folder, f"plan_{i+1}.jpg")
        cv2.imwrite(out_path, crop)
        cropped_paths.append(out_path)

        # Preview rectangle
        cv2.rectangle(preview, (x1, y1), (x2, y2), (0,255,0), 3)
        cv2.putText(preview, str(i+1), (x1+10, y1+30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    # Save preview
    cv2.imwrite(os.path.join(output_folder, "preview.jpg"), preview)

    return cropped_paths



# Example usage
if __name__ == "__main__":
    input_image = "images/300_dpi.jpg"
    
    print("=" * 60)
    print("FLOOR PLAN CROPPING TOOL")
    print("=" * 60)
    cropped_files = crop_floor_plans_by_inner_borders(input_image, output_folder="cropped_palns")
    # Try automatic detection first
    # try:
    #     print("\n--- Method 1: Automatic Detection ---")
    #     cropped_files = crop_floor_plans_by_inner_borders(input_image, output_folder="cropped_palns")
    #     print(f"\n✓ Successfully cropped {len(cropped_files)} floor plans!")
        
    # except Exception as e:
    #     print(f"Automatic detection failed: {e}")
    #     print("\nTrying grid-based method...")
        
    #     # Fallback to grid-based method
    #     try:
    #         print("\n--- Method 2: Grid-Based (2x3) ---")
    #         cropped_files = crop_floor_plans_grid_based(input_image, output_folder="cropped_grid")
    #         print(f"\n✓ Successfully cropped {len(cropped_files)} floor plans!")
            
    #     except Exception as e:
    #         print(f"Grid-based cropping failed: {e}")
    #         import traceback
    #         traceback.print_exc()