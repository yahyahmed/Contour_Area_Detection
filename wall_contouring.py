import cv2
import numpy as np

def calculate_boundary_polygon_area(image_path, show_visualization=True):
    """
    Calculate the area inside the cyan boundary polygon.
    The cyan line forms a single polygon, and we calculate the area enclosed by it.
    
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
    
    # Create a copy for visualization
    result_img = img.copy()
    
    # Convert to HSV color space (better for color detection)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Define range for cyan/turquoise blue color
    lower_cyan = np.array([80, 100, 100])
    upper_cyan = np.array([100, 255, 255])
    
    # Create mask for cyan color
    cyan_mask = cv2.inRange(hsv, lower_cyan, upper_cyan)
    
    # Apply morphological operations to connect the boundary
    kernel = np.ones((5, 5), np.uint8)
    cyan_mask = cv2.morphologyEx(cyan_mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    
    # Find contours of the cyan boundary
    contours, _ = cv2.findContours(cyan_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        print("No cyan boundary found! Try adjusting color thresholds.")
        return None, None
    
    # Find the largest contour (the main boundary polygon)
    boundary_contour = max(contours, key=cv2.contourArea)
    
    # Create a filled mask of the area inside the boundary
    filled_mask = np.zeros(img.shape[:2], dtype=np.uint8)
    cv2.drawContours(filled_mask, [boundary_contour], -1, 255, -1)
    
    # Calculate the area inside the boundary polygon
    area_pixels = cv2.countNonZero(filled_mask)
    
    # Alternative: use contour area (should be similar)
    contour_area = cv2.contourArea(boundary_contour)
    
    # Calculate perimeter
    perimeter = cv2.arcLength(boundary_contour, True)
    
    # Get bounding rectangle
    x, y, w, h = cv2.boundingRect(boundary_contour)
    
    if show_visualization:
        # Draw the boundary contour
        cv2.drawContours(result_img, [boundary_contour], -1, (0, 255, 0), 3)
        
        # Draw bounding rectangle
        cv2.rectangle(result_img, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        # Show the filled area in semi-transparent overlay
        overlay = img.copy()
        cv2.drawContours(overlay, [boundary_contour], -1, (0, 255, 0), -1)
        result_img = cv2.addWeighted(result_img, 0.7, overlay, 0.3, 0)
        
        # Add text with measurements
        cv2.putText(result_img, f"Area: {area_pixels:.0f} px^2", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(result_img, f"Perimeter: {perimeter:.0f} px", 
                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(result_img, f"Bounding Box: {w} x {h} px", 
                    (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        # Resize for better viewing if image is too large
        max_height = 800
        if result_img.shape[0] > max_height:
            scale = max_height / result_img.shape[0]
            new_width = int(result_img.shape[1] * scale)
            result_img_display = cv2.resize(result_img, (new_width, max_height))
            filled_mask_display = cv2.resize(filled_mask, (new_width, max_height))
            cyan_mask_display = cv2.resize(cyan_mask, (new_width, max_height))
            img_display = cv2.resize(img, (new_width, max_height))
        else:
            result_img_display = result_img
            filled_mask_display = filled_mask
            cyan_mask_display = cyan_mask
            img_display = img
        
        # Display results
        cv2.imshow('Original', img_display)
        cv2.imshow('Cyan Boundary Detection', cyan_mask_display)
        cv2.imshow('Filled Area Inside Boundary', filled_mask_display)
        cv2.imshow('Result with Boundary', result_img_display)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        # Save results
        cv2.imwrite('boundary_area_detected.jpg', result_img)
        cv2.imwrite('filled_area_mask.jpg', filled_mask)
        print("Results saved as 'boundary_area_detected.jpg' and 'filled_area_mask.jpg'")
    
    print(f"Area using filled mask: {area_pixels:.2f} px²")
    print(f"Area using contour method: {contour_area:.2f} px²")
    
    return area_pixels, perimeter


def calculate_real_world_area(area_pixels, pixels_per_meter=100):
    """
    Convert pixel area to real-world area (square meters).
    
    Parameters:
    - area_pixels: Area in square pixels
    - pixels_per_meter: Scale factor (default: 100 pixels = 1 meter)
    
    Returns:
    - area_sqm: Area in square meters
    """
    area_sqm = area_pixels / (pixels_per_meter ** 2)
    return area_sqm


# Example usage
if __name__ == "__main__":
    # Replace with your image path
    image_path = "300_dpi_test2.png"
    
    try:
        # Calculate area inside the cyan boundary polygon
        print("Calculating area inside the cyan boundary polygon...")
        area_px, perimeter_px = calculate_boundary_polygon_area(
            image_path, 
            show_visualization=True
        )
        
        if area_px:
            print(f"\n=== Pixel Measurements ===")
            print(f"Area inside boundary: {area_px:.2f} square pixels")
            print(f"Perimeter: {perimeter_px:.2f} pixels")
            
            # Fixed scale: 100 pixels = 1 meter
            pixels_per_meter = 3780.5 #scale factor for 300 dpi
            # pixels_per_meter = 18.036825 # scale factor for 600 dpi

            area_sqm = calculate_real_world_area(area_px, pixels_per_meter)
            perimeter_m = perimeter_px / pixels_per_meter
            
            print(f"\n=== Scale ===")
            print(f"Fixed scale: {pixels_per_meter} pixels = 1 meter")
            
            print(f"\n=== Real-World Measurements ===")
            print(f"Area inside boundary: {area_sqm:.2f} m²")
            print(f"Perimeter: {perimeter_m:.2f} meters")
            
    except Exception as e:
        print(f"Error: {e}")