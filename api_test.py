# api_test.py - Test the API endpoint
import requests

def test_api():
    url = 'http://localhost:5000/api/extract'
    
    # Test with an image file
    with open('dataset/images/sample.jpg', 'rb') as f:
        files = {'file': f}
        response = requests.post(url, files=files)
        
        if response.status_code == 200:
            result = response.json()
            print(f"Extracted Text: {result['text']}")
            print(f"Confidence: {result['confidence']}%")
        else:
            print(f"Error: {response.json()}")

if __name__ == "__main__":
    test_api()