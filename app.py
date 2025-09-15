from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
import os
from werkzeug.utils import secure_filename
from utils.ocr_engine import OCREngine
import time

import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"C:\Users\radhi\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff', 'pdf'}

ocr_engine = OCREngine()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        flash('No file selected')
        return redirect(request.url)
    
    file = request.files['file']
    
    if file.filename == '':
        flash('No file selected')
        return redirect(request.url)
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        timestamp = str(int(time.time()))
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Process the image
        extracted_text = ocr_engine.extract_text(filepath)
        confidence, _ = ocr_engine.get_text_confidence(filepath)
        regions = ocr_engine.detect_text_regions(filepath)
        
        return render_template('result.html', 
                             text=extracted_text,
                             confidence=round(confidence, 2),
                             filename=filename,
                             regions_count=len(regions))
    
    flash('Invalid file type')
    return redirect(url_for('index'))

@app.route('/api/extract', methods=['POST'])
def api_extract():
    """API endpoint for text extraction"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        timestamp = str(int(time.time()))
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        extracted_text = ocr_engine.extract_text(filepath)
        confidence, _ = ocr_engine.get_text_confidence(filepath)
        
        # Clean up uploaded file
        os.remove(filepath)
        
        return jsonify({
            'text': extracted_text,
            'confidence': round(confidence, 2)
        })
    
    return jsonify({'error': 'Invalid file type'}), 400

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)