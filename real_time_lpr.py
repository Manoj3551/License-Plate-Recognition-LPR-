import cv2
import imutils
import numpy as np
import pytesseract
import re
import shutil
import os

# =========================================================================
# Tesseract configuration (Windows)
# The code below will try to locate the Tesseract executable automatically:
# 1) check if 'tesseract' is on PATH (shutil.which),
# 2) fall back to the common default installer path on Windows,
# 3) otherwise print a clear message and exit so the user can install or
#    update the path.
# =========================================================================
_DEFAULT_TESSERACT = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Prefer an existing tesseract on PATH (works if user added it to PATH)
_tess_path = shutil.which('tesseract')
if _tess_path:
    pytesseract.pytesseract.tesseract_cmd = _tess_path
elif os.path.isfile(_DEFAULT_TESSERACT):
    pytesseract.pytesseract.tesseract_cmd = _DEFAULT_TESSERACT
else:
    print('\nERROR: Tesseract executable not found.')
    print('Please install Tesseract OCR (for Windows use the UB Mannheim build or the official installer)')
    print('Then either add it to your PATH or set the path in this script.')
    print(f'Checked default path: {_DEFAULT_TESSERACT}')
    print("Download/installer info: https://github.com/UB-Mannheim/tesseract/wiki")
    # Exit early to avoid the long traceback from pytesseract
    exit(1)

# --- Detection and Processing Constants ---
IMG_WIDTH = 640
MIN_AREA_THRESHOLD = 500

def process_frame(frame):
    """Detects and recognizes the license plate in a single frame."""
    # --- STAGE 1: Plate Detection (Localization) ---
    
    # 1. Preprocessing (Grayscale, Blur, Edge Detection)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    bfilter = cv2.bilateralFilter(gray, 11, 17, 17) # Noise reduction
    edged = cv2.Canny(bfilter, 30, 200) # Edge detection
    
    # 2. Find Contours
    keypoints = cv2.findContours(edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = imutils.grab_contours(keypoints)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

    location = None
    cropped_plate = None
    
    for contour in contours:
        # Approximate the contour to a polygon (a rectangle)
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)

        # Check if the shape has 4 points (a rectangle) and is large enough
        if len(approx) == 4 and cv2.contourArea(contour) > MIN_AREA_THRESHOLD:
            location = approx
            
            # Create a mask and isolate the plate region
            mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.drawContours(mask, [location], 0, 255, -1)
            
            # Crop the plate image
            (x,y) = np.where(mask == 255)
            (x1, y1) = (np.min(x), np.min(y))
            (x2, y2) = (np.max(x), np.max(y))
            cropped_plate = gray[x1:x2+1, y1:y2+1]
            break
            
    # --- STAGE 2: Character Recognition (OCR) ---
    plate_number = "DETECTING..."
    
    if cropped_plate is not None:
        # Apply thresholding for better OCR result
        _, binary_plate = cv2.threshold(cropped_plate, 150, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        
        # Use Tesseract to read the text (psm 7: treat image as single text line)
        text = pytesseract.image_to_string(binary_plate, config='--psm 7')
        
        # Clean up and format the recognized text
        # Filter for alphanumeric characters and convert to uppercase
        clean_text = ''.join(re.findall(r'[A-Za-z0-9]', text)).upper()
        
        if len(clean_text) > 4: # Only display if the result is reasonably long
            plate_number = clean_text

    # --- STAGE 3: Visualization ---
    if location is not None:
        # Draw the green boundary box around the detected plate
        cv2.drawContours(frame, [location], 0, (0, 255, 0), 3) 
        
        # Determine where to place the text label (above the plate)
        text_x, text_y = location[0][0][0], location[0][0][1] 
        if text_y < 30: # If too close to the top, put it lower
             text_y = location[2][0][1] + 30 
             
        cv2.putText(frame, plate_number, (text_x, text_y - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
    return frame, plate_number


# =========================================================================
# --- Main Execution Block (Real-Time Webcam) ---
# =========================================================================
if __name__ == '__main__':
    
    # 0 is the default index for the built-in webcam
    cap = cv2.VideoCapture(0) 
    
    if not cap.isOpened():
        print("❌ Error: Could not open video stream (webcam).")
        exit()

    print("✅ Real-Time LPR System Running. Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("Failed to grab frame.")
            break
        
        # Resize frame for faster processing and display consistency
        frame = cv2.resize(frame, (IMG_WIDTH, int(IMG_WIDTH * frame.shape[0] / frame.shape[1])))
        
        # Process the frame for detection and recognition
        processed_frame, plate_result = process_frame(frame)
        
        # Display the output window
        cv2.imshow('Real-Time License Plate Recognition', processed_frame)
        
        # Exit condition (press 'q')
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()