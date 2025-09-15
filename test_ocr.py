import os
import glob
from utils.ocr_engine import OCREngine
import time

def test_ocr_accuracy():
    """Test OCR on dataset images"""
    ocr = OCREngine()
    
    # Get all images from dataset
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    test_images = []
    
    for ext in image_extensions:
        test_images.extend(glob.glob(f'dataset/images/{ext}'))
    
    results = []
    
    print(f"Testing OCR on {len(test_images)} images...")
    print("-" * 50)
    
    for img_path in test_images:
        print(f"Processing: {os.path.basename(img_path)}")
        
        start_time = time.time()
        text = ocr.extract_text(img_path)
        process_time = time.time() - start_time
        
        confidence, _ = ocr.get_text_confidence(img_path)
        regions = ocr.detect_text_regions(img_path)
        
        result = {
            'image': os.path.basename(img_path),
            'text_length': len(text),
            'confidence': confidence,
            'regions': len(regions),
            'process_time': round(process_time, 2),
            'extracted_text': text[:100] + "..." if len(text) > 100 else text
        }
        
        results.append(result)
        
        print(f"  Confidence: {confidence:.2f}%")
        print(f"  Text regions: {len(regions)}")
        print(f"  Process time: {process_time:.2f}s")
        print(f"  Preview: {result['extracted_text']}")
        print()
    
    # Summary
    avg_confidence = sum(r['confidence'] for r in results) / len(results)
    avg_time = sum(r['process_time'] for r in results) / len(results)
    
    print("=" * 50)
    print("SUMMARY:")
    print(f"Average Confidence: {avg_confidence:.2f}%")
    print(f"Average Processing Time: {avg_time:.2f}s")
    print(f"Total Images Processed: {len(results)}")
    
    return results

if __name__ == "__main__":
    test_ocr_accuracy()