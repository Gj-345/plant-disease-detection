import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'ml'))

from flask import Flask, request, jsonify
from flask_cors import CORS
import tempfile
import traceback

app = Flask(__name__)
CORS(app)

# Load the model at startup
print("Loading model...")
try:
    from predict import predict
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    traceback.print_exc()

@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'service': 'plant-disease-api'})

@app.route('/predict', methods=['POST'])
def predict_disease():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    # Check file type
    allowed = {'png', 'jpg', 'jpeg', 'webp'}
    ext = file.filename.rsplit('.', 1)[-1].lower()
    if ext not in allowed:
        return jsonify({'error': 'Only image files allowed'}), 400

    try:
        # save temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=f'.{ext}') as tmp:
            file.save(tmp.name)
            tmp_path = tmp.name

        results = predict(tmp_path)
        os.unlink(tmp_path)

        return jsonify({
            'predictions': results,
            'top_result': results[0]['class'],
            'confidence': results[0]['confidence'],
            'is_healthy': 'healthy' in results[0]['class'].lower()
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Starting Flask server on port 5002...")
    app.run(port=5002, debug=True)