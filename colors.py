import cv2
import numpy as np

# --- 1. Define HSV Range for Olive Green (Focusing on the Green tones) ---
# This range is derived from your RGB boundaries but adjusted to exclude the brown/dark yellow.
# Lower Hue is increased to 35 to move away from brown.
# Lower Saturation is increased to 120 to filter out very dull, desaturated tones.
lower_hsv_range = np.array([35, 120, 100])
upper_hsv_range = np.array([53, 163, 134])

# --- 2. Initialize Camera Capture ---
cap = cv2.VideoCapture(0)

# Set the resolution for performance (640x480 is a good balance)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("Error: Could not open video stream. Check camera index or connection.")
    exit()

# Create windows for output and mask
cv2.namedWindow('1. Live Object Tracker (Final Result)')
cv2.namedWindow('2. Binary Mask (For Debugging)')

# Set the minimum area threshold for drawing a box
MIN_AREA_THRESHOLD = 100 

print(f"Streaming started. Looking for Olive Green > {MIN_AREA_THRESHOLD} pixels. Press 'q' to exit.")

# --- 3. Main Video Processing Loop ---
while True:
    ret, frame = cap.read()
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break

    # Convert the frame from BGR to HSV
    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Create a binary mask of only the target pixels
    green_mask = cv2.inRange(hsv_frame, lower_hsv_range, upper_hsv_range)
    
    # Clean up mask (morphological operations) to join broken segments and remove noise
    kernel = np.ones((5, 5), "uint8")
    green_mask = cv2.dilate(green_mask, kernel, iterations=1)
    green_mask = cv2.erode(green_mask, kernel, iterations=1)

    # Find contours (outlines of detected objects)
    contours, _ = cv2.findContours(green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # --- PROCESSING: Draw Bounding Box and Text for ALL valid objects ---
    
    # Iterate through ALL detected contours
    for contour in contours:
        area = cv2.contourArea(contour)

        # Check if the area of the current contour is greater than the minimum threshold
        if area > MIN_AREA_THRESHOLD:
            # Get bounding rectangle coordinates (x, y, width, height)
            x, y, w, h = cv2.boundingRect(contour)
            
            # Draw the green rectangle on the original frame
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Put the text label above the rectangle
            cv2.putText(frame, "Olive Green", (x, y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # --- 4. Display Results ---
    cv2.imshow('1. Live Object Tracker (Final Result)', frame)
    cv2.imshow('2. Binary Mask (For Debugging)', green_mask)

    # Exit on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- 5. Cleanup ---
cap.release()
cv2.destroyAllWindows()