import cv2
import pytesseract
import numpy as np
from PIL import Image
import os

class OCREngine:
    def __init__(self):
        # Set tesseract path if needed (Windows)
        # pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
        pass
    
    def preprocess_image(self, image_path):
        """Preprocess image for better OCR results"""
        # Read image
        img = cv2.imread(image_path)
        
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Apply noise reduction
        denoised = cv2.medianBlur(gray, 3)
        
        # Apply thresholding
        thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        
        # Deskew if needed
        coords = np.column_stack(np.where(thresh > 0))
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        
        # Rotate image
        (h, w) = thresh.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(thresh, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        
        return rotated
    
    def detect_text_regions(self, image_path):
        """Detect text regions in the image"""
        img = cv2.imread(image_path)
        
        # Get bounding boxes
        boxes = pytesseract.image_to_boxes(img)
        regions = []
        
        for box in boxes.splitlines():
            box = box.split()
            if len(box) >= 5:
                regions.append({
                    'char': box[0],
                    'x1': int(box[1]),
                    'y1': int(box[2]),
                    'x2': int(box[3]),
                    'y2': int(box[4])
                })
        
        return regions
    
    def extract_text(self, image_path, preprocess=True):
        """Extract text from image"""
        try:
            if preprocess:
                processed_img = self.preprocess_image(image_path)
                # Save preprocessed image temporarily
                temp_path = 'temp_processed.png'
                cv2.imwrite(temp_path, processed_img)
                
                # Extract text from preprocessed image
                text = pytesseract.image_to_string(processed_img)
                
                # Clean up temp file
                if os.path.exists(temp_path):
                    os.remove(temp_path)
            else:
                text = pytesseract.image_to_string(Image.open(image_path))
            
            return text.strip()
        
        except Exception as e:
            return f"Error processing image: {str(e)}"
    
    def get_text_confidence(self, image_path):
        """Get confidence scores for extracted text"""
        try:
            img = Image.open(image_path)
            data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
            
            confidences = []
            for i in range(len(data['text'])):
                if int(data['conf'][i]) > 0:
                    confidences.append(int(data['conf'][i]))
            
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0
            return avg_confidence, confidences
        
        except Exception as e:
            return 0, []