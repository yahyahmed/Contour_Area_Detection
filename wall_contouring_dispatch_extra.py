import cv2
import numpy as np

def calculate_boundary_polygon_area(image_path, show_visualization=True):
    """
    Calculate the area inside the cyan boundary polygon.
    Uses flood fill from the center to select only the main enclosed region.
    
    Parameters:
    - image_path: Path to the input image
    - show_visualization: Whether to display the detected boundary
    
    Returns:
    - area_pixels: Area in square pixels
    - perimeter: Perimeter in pixels
    """
    
    # Load the image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image from {image_path}")
    
    img_height, img_width = img.shape[:2]
    
    # Create a copy for visualization
    result_img = img.copy()
    
    # Convert to HSV color space
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # # Define range for cyan/turquoise blue color
    # lower_cyan = np.array([80, 100, 100])
    # upper_cyan = np.array([100, 255, 255])
    lower_yellow = np.array([20, 100, 100])
    upper_yellow = np.array([35, 255, 255])
    
    # Create mask for cyan color
    cyan_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
    
    # Find contours to identify the OUTER boundary only
    contours_initial, _ = cv2.findContours(cyan_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours_initial:
        print("No cyan boundary found!")
        return None, None
    
    # Get the largest contour (outer boundary)
    outer_boundary = max(contours_initial, key=cv2.contourArea)
    
    # Create a mask with ONLY the outer boundary (ignore interior walls)
    outer_boundary_mask = np.zeros_like(cyan_mask)
    cv2.drawContours(outer_boundary_mask, [outer_boundary], -1, 255, thickness=cv2.FILLED)
    
    # Now close and dilate only the outer boundary
    kernel = np.ones((3, 3), np.uint8)
    outer_boundary_mask = cv2.morphologyEx(outer_boundary_mask, cv2.MORPH_CLOSE, kernel, iterations=5)
    
    # Get the outline of this filled shape (this is our barrier)
    contours_outer, _ = cv2.findContours(outer_boundary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours_outer:
        outer_contour = max(contours_outer, key=cv2.contourArea)
        
        # Create barrier mask - draw only the outer boundary as a thick line
        barrier_mask = np.zeros_like(cyan_mask)
        cv2.drawContours(barrier_mask, [outer_contour], -1, 255, thickness=10)
    else:
        barrier_mask = outer_boundary_mask
    
    print(f"Using outer boundary only (ignoring interior walls)")
    
    # Invert: white background, black barrier (outer boundary only)
    inverted = cv2.bitwise_not(barrier_mask)
    
    # Strategy: Fill from OUTSIDE (image corners), then invert to get the inside
    # This is more reliable than finding a seed point inside
    
    filled_from_outside = inverted.copy()
    mask = np.zeros((img_height + 2, img_width + 2), dtype=np.uint8)
    
    # Flood fill from all four corners (fills the outside area)
    corners = [(0, 0), (img_width-1, 0), (0, img_height-1), (img_width-1, img_height-1)]
    for corner_x, corner_y in corners:
        if filled_from_outside[corner_y, corner_x] == 255:  # If it's white (fillable)
            cv2.floodFill(filled_from_outside, mask, (corner_x, corner_y), 128)
    
    # Now create the inside region by inverting
    # White (255) = inside the boundary
    # Gray (128) = outside the boundary (filled from corners)
    # Black (0) = cyan boundary lines
    
    filled_region = np.zeros_like(cyan_mask)
    filled_region[filled_from_outside == 255] = 255  # Only the unfilled white areas = inside
    
    print(f"Filled region from outside approach")
    
    # Clean up the filled region - remove small extra bits
    kernel_clean = np.ones((7, 7), np.uint8)
    filled_region = cv2.morphologyEx(filled_region, cv2.MORPH_OPEN, kernel_clean, iterations=3)
    filled_region = cv2.morphologyEx(filled_region, cv2.MORPH_CLOSE, kernel_clean, iterations=5)
    
    # Find contour of the filled region
    contours, _ = cv2.findContours(filled_region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        print("No contours found after flood fill!")
        return None, None
    
    # Get the largest contour (should be the main boundary)
    boundary_contour = max(contours, key=cv2.contourArea)
    
    # Calculate the area
    area_pixels = cv2.contourArea(boundary_contour)
    perimeter = cv2.arcLength(boundary_contour, True)
    
    print(f"Main boundary area: {area_pixels:.2f} px²")
    
    x, y, w, h = cv2.boundingRect(boundary_contour)
    
    if show_visualization:
        # Draw the boundary contour
        cv2.drawContours(result_img, [boundary_contour], -1, (0, 255, 0), 3)
        
        # Draw bounding rectangle
        cv2.rectangle(result_img, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        # Show filled area overlay
        overlay = img.copy()
        cv2.drawContours(overlay, [boundary_contour], -1, (0, 255, 0), -1)
        result_img = cv2.addWeighted(result_img, 0.7, overlay, 0.3, 0)
        
        # Add measurements
        cv2.putText(result_img, f"Area: {area_pixels:.0f} px^2", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        cv2.putText(result_img, f"Perimeter: {perimeter:.0f} px", 
                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        cv2.putText(result_img, f"Bounding Box: {w} x {h} px", 
                    (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        
        # Resize if needed
        max_height = 800
        if result_img.shape[0] > max_height:
            scale = max_height / result_img.shape[0]
            new_width = int(result_img.shape[1] * scale)
            result_img_display = cv2.resize(result_img, (new_width, max_height))
            filled_region_display = cv2.resize(filled_region, (new_width, max_height))
            cyan_mask_display = cv2.resize(cyan_mask, (new_width, max_height))
            img_display = cv2.resize(img, (new_width, max_height))
        else:
            result_img_display = result_img
            filled_region_display = filled_region
            cyan_mask_display = cyan_mask
            img_display = img
        
        # cv2.imshow('Original', img_display)
        # cv2.imshow('Cyan Boundary Lines', cyan_mask_display)
        cv2.imshow('Flood Filled Region', filled_region_display)
        cv2.imshow('Result (Green=Main Boundary)', result_img_display)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        cv2.imwrite('boundary_area_detected.jpg', result_img_display)
        cv2.imwrite('filled_area_mask.jpg', filled_region_display)
        print("\nResults saved!")
    
    return area_pixels, perimeter


def calculate_real_world_area(area_pixels, pixels_per_meter=18.8624):
    """
    Convert pixel area to real-world area (square meters).
    """
    area_sqm = area_pixels / (pixels_per_meter ** 2)
    return area_sqm


if __name__ == "__main__":
    image_path = "floor_plan_6.png"
    
    try:
        print("Analyzing floor plan boundary using flood fill...\n")
        area_px, perimeter_px = calculate_boundary_polygon_area(
            image_path, 
            show_visualization=True
        )
        
        if area_px:
            print(f"\n{'='*50}")
            print(f"PIXEL MEASUREMENTS")
            print(f"{'='*50}")
            print(f"Area: {area_px:.2f} px²")
            print(f"Perimeter: {perimeter_px:.2f} px")
            pixels_per_meter = 52.789

            area_sqm = calculate_real_world_area(area_px, pixels_per_meter)
            perimeter_m = perimeter_px / pixels_per_meter
            
            print(f"\n{'='*50}")
            print(f"REAL-WORLD MEASUREMENTS")
            print(f"{'='*50}")
            print(f"Scale: {pixels_per_meter} pixels = 1 meter")
            print(f"Area: {area_sqm:.2f} m²")
            print(f"Perimeter: {perimeter_m:.2f} meters")
            
            # Compare with documentation
            documented_area = 85.0
            difference = abs(area_sqm - documented_area)
            percentage_diff = (difference / documented_area) * 100
            
            
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()