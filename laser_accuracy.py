#Import CV and numpy
import cv2
import numpy as np

# ===============================================
# CONFIGURATION SECTION - Adjust these values
# ===============================================

# Contour filtering
MIN_CONTOUR_AREA = 150                    # Minimum area for contour detection (increased to reduce noise)
MIN_SATURATION = 50                       # Minimum saturation threshold (0-255)
MERGE_DISTANCE = 100                      # Distance for merging nearby contours
MIN_MERGE_CIRCULARITY = 0.5               # Minimum circularity for merged contours
CIRCULARITY_CHECK_THRESHOLD = 100          # Size above which circularity check is required for merging

# Red color detection ranges (HSV) - reference MIN_SATURATION for consistency
LOWER_RED1 = np.array([0, MIN_SATURATION, MIN_SATURATION])     # Lower range for red hue
UPPER_RED1 = np.array([10, 255, 255])     # Reasonable hue range
LOWER_RED2 = np.array([170, MIN_SATURATION, MIN_SATURATION])   # Upper range for red hue
UPPER_RED2 = np.array([180, 255, 255])   # Reasonable hue range at upper end

# Gaussian blur settings
BLUR_KERNEL_SIZE = (5, 5)                 # Blur kernel size (must be odd numbers)
BLUR_SIGMA = 0                            # Let OpenCV choose sigma automatically

# Morphological operations
OPEN_KERNEL_SIZE = (5, 5)                 # Opening kernel size (noise removal)
CLOSE_KERNEL_SIZE = (7, 7)                # Closing kernel size (gap filling)
DILATE_KERNEL_SIZE = (5, 5)               # Dilation kernel size (enhance dots)
DILATE_ITERATIONS = 2                     # Number of dilation iterations

# Display settings
RECTANGLE_COLOR = (255, 0, 0)             # Color for bounding rectangles (BGR)
RECTANGLE_THICKNESS = 2                   # Thickness of rectangle lines
TEXT_COLOR = (0, 255, 0)                  # Color for text (BGR)
TEXT_SCALE = 0.4                          # Text size scale
TEXT_THICKNESS = 1                        # Text thickness
CENTROID_COLOR = (0, 255, 255)            # Color for centroid dot (Cyan - contrasts well with red)
CENTROID_RADIUS = 5                       # Radius of centroid dot
CENTROID_THICKNESS = -1                   # Thickness (-1 = filled circle)

# ===============================================
# PRE-CREATE KERNELS (Performance Optimization)
# ===============================================
KERNEL_OPEN = np.ones(OPEN_KERNEL_SIZE, np.uint8)     # Created ONCE at startup
KERNEL_CLOSE = np.ones(CLOSE_KERNEL_SIZE, np.uint8)   # Created ONCE at startup
KERNEL_DILATE = np.ones(DILATE_KERNEL_SIZE, np.uint8) # Created ONCE at startup

# ===============================================
# HELPER FUNCTIONS
# ===============================================

def get_contour_centroid(contour):
    """Calculate centroid (center point) of a contour
    Returns (cx, cy) coordinates or None if invalid contour"""
    M = cv2.moments(contour)
    if M["m00"] == 0:  # Avoid division by zero
        return None
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    return (cx, cy)

# ===============================================

def merge_nearby_contours(contours, min_distance, min_circularity=0.6, circularity_check_threshold=50):
    """Merge contours that are close to each other
    Small contours (below threshold) can merge freely
    Large contours (above threshold) can only merge if they maintain circularity"""
    if len(contours) <= 1:
        return contours
    
    def calculate_circularity(contour):
        """Calculate circularity of a contour"""
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if perimeter > 0:
            return 4 * np.pi * area / (perimeter * perimeter)
        return 0
    
    merged = []
    used = [False] * len(contours)  # Track which contours we've already processed
    
    for i, contour1 in enumerate(contours):
        if used[i]:  # Skip if already merged into another group
            continue
            
        # Get centroid of current contour using helper function
        centroid1 = get_contour_centroid(contour1)
        if centroid1 is None:  # Skip invalid contours
            continue
        cx1, cy1 = centroid1
        
        # Check if contour1 is large enough to require circularity check
        area1 = cv2.contourArea(contour1)
        contour1_is_large = area1 > circularity_check_threshold
        
        # Start a new group with this contour
        group = [contour1]
        used[i] = True
        
        # Look for nearby contours to add to this group
        for j, contour2 in enumerate(contours):
            if used[j] or i == j:  # Skip if already used or same contour
                continue
                
            # Get centroid of comparison contour using helper function
            centroid2 = get_contour_centroid(contour2)
            if centroid2 is None:
                continue
            cx2, cy2 = centroid2
            
            # Check if contour2 is large enough to require circularity check
            area2 = cv2.contourArea(contour2)
            contour2_is_large = area2 > circularity_check_threshold
            
            # Calculate distance between centroids
            distance = np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)
            
            # If close enough, determine if circularity check is needed
            if distance < min_distance:
                # If either contour is large, check circularity before merging
                if contour1_is_large or contour2_is_large:
                    # Test merge: create temporary combined contour
                    temp_combined = np.vstack([contour1, contour2])
                    temp_circularity = calculate_circularity(temp_combined)
                    
                    # Only merge if the result maintains good circularity
                    if temp_circularity >= min_circularity:
                        group.append(contour2)
                        used[j] = True
                else:
                    # Both contours are small, merge without circularity check
                    group.append(contour2)
                    used[j] = True
        
        # Merge all contours in the group into one
        if len(group) > 1:
            # Stack all points from all contours together
            combined = np.vstack(group)
            merged.append(combined)
        else:
            merged.append(group[0])  # Single contour, no merging needed
    
    return merged

#Begins video capture
cap = cv2.VideoCapture(0);
#Check to make sure camera is open
if not cap.isOpened():
    print("Cannot open camera")
    exit()

#Loop to run the camera
while True:
    #Capture frame-by-frame
    ret, frame = cap.read()

    # if frame is read correctly ret is True
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break
    
    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(frame, BLUR_KERNEL_SIZE, BLUR_SIGMA)
    
    #Convert to grayscale
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)

    #Convert to HSV color space
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    #Create masks for the red colors using configuration values
    mask1 = cv2.inRange(hsv, LOWER_RED1, UPPER_RED1)
    mask2 = cv2.inRange(hsv, LOWER_RED2, UPPER_RED2)

    #Combine the masks
    red = cv2.bitwise_or(mask1, mask2)
    
    # Apply morphological operations to clean up the mask
    # Remove noise with opening (erosion followed by dilation)
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, KERNEL_OPEN)
    
    # Fill gaps with closing (dilation followed by erosion)
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, KERNEL_CLOSE)
    
    # Optional: Additional dilation to enhance small laser dots
    red = cv2.dilate(red, KERNEL_DILATE, iterations=DILATE_ITERATIONS)

    #Find contours of the red "blobs"
    contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Merge nearby contours to prevent one blob from being detected as multiple
    # Small contours merge freely, large contours only merge if circular enough
    contours = merge_nearby_contours(contours, min_distance=MERGE_DISTANCE, 
                                   min_circularity=MIN_MERGE_CIRCULARITY,
                                   circularity_check_threshold=CIRCULARITY_CHECK_THRESHOLD)

    #Overlay the red positions on the black and white video and draw rectangles
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > MIN_CONTOUR_AREA:  # Filter small contours using config value
            # Additional saturation filter - check the saturation of pixels in this contour
            mask_contour = np.zeros(frame.shape[:2], dtype=np.uint8)
            cv2.drawContours(mask_contour, [contour], 0, 255, -1)
            
            # Extract HSV values for pixels in this contour
            hsv_pixels = hsv[mask_contour > 0]
            
            if len(hsv_pixels) > 0:
                # Calculate average saturation of the contour
                avg_saturation = np.mean(hsv_pixels[:, 1])  # S channel is index 1
                
                # Only proceed if saturation is above threshold (bright/vivid colors)
                if avg_saturation > MIN_SATURATION:  # Use config value
                    # Get centroid using helper function
                    centroid = get_contour_centroid(contour)
                    if centroid is not None:
                        cx, cy = centroid
                        
                        # Create a mask for this contour
                        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
                        cv2.drawContours(mask, [contour], 0, 255, -1)
                        
                        if len(gray.shape) == 2:
                            gray_3channel = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                        else:
                            gray_3channel = gray.copy()
                        
                        # Get the red part from the original frame
                        red_part = cv2.bitwise_and(frame, frame, mask=mask)
                        
                        # Overlay red part onto the 3-channel grayscale image
                        gray_3channel[mask > 0] = red_part[mask > 0]

                        # Draw rectangle for reference using config values
                        x, y, w, h = cv2.boundingRect(contour)
                        cv2.rectangle(gray_3channel, (x, y), (x + w, y + h), RECTANGLE_COLOR, RECTANGLE_THICKNESS)
                        
                        # Draw centroid dot using helper function result
                        cv2.circle(gray_3channel, (cx, cy), CENTROID_RADIUS, CENTROID_COLOR, CENTROID_THICKNESS)
                        
                        # Add text showing saturation value using config values
                        cv2.putText(gray_3channel, f"S: {avg_saturation:.0f}", 
                                   (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, TEXT_SCALE, TEXT_COLOR, TEXT_THICKNESS)
                        
                        # Update gray to be the 3-channel version
                        gray = gray_3channel

    cv2.imshow('frame', gray)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
