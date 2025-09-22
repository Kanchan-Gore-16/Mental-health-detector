# app.py
from flask import Flask, request, jsonify
import pickle
import re
import numpy as np
from nltk.corpus import stopwords
import nltk

# Download stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

app = Flask(__name__)

# Load your saved model and vectorizer
with open('best_ml_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('tfidf_vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

# Text cleaning function
def clean_text(text):
    if not text or str(text).strip() == '':
        return ""
    text = re.sub(r"http\S+|www\S+|https\S+", '', str(text))
    text = re.sub(r"@\w+|#", "", text)
    text = re.sub(r"[^A-Za-z\s]", "", text)
    tokens = text.lower().split()
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)

# Simple HTML page directly in the code
HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>Mental Health Detection App</title>
    <style>
        body { font-family: Arial, sans-serif; max-width: 800px; margin: 0 auto; padding: 20px; }
        .container { background: #f5f5f5; padding: 20px; border-radius: 10px; }
        textarea { width: 100%; height: 100px; margin: 10px 0; }
        button { background: #007bff; color: white; padding: 10px 20px; border: none; border-radius: 5px; }
        .result { margin-top: 20px; padding: 15px; border-radius: 5px; }
        .depression { background: #fff3cd; }
        .normal { background: #d4edda; }
        .suicide { background: #f8d7da; }
    </style>
</head>
<body>
    <div class="container">
        <h1>🧠 Mental Health Text Analysis</h1>
        <p>Enter text to analyze for mental health indicators</p>
        
        <textarea id="textInput" placeholder="Enter text here..."></textarea>
        <br>
        <button onclick="analyzeText()">Analyze Text</button>
        
        <div id="result" class="result" style="display: none;">
            <h3>Analysis Result:</h3>
            <p id="prediction"></p>
            <p id="confidence"></p>
            <div id="probabilities"></div>
            <p id="warning" style="color: red; font-weight: bold;"></p>
            <div id="resources"></div>
        </div>
    </div>

    <script>
        function analyzeText() {
            const text = document.getElementById('textInput').value;
            if (!text.trim()) {
                alert('Please enter some text to analyze.');
                return;
            }
            
            fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text: text })
            })
            .then(response => response.json())
            .then(data => {
                if (data.error) {
                    alert('Error: ' + data.error);
                    return;
                }
                
                const resultDiv = document.getElementById('result');
                resultDiv.style.display = 'block';
                resultDiv.className = 'result ' + data.prediction;
                
                document.getElementById('prediction').innerHTML = 
                    '<strong>Prediction:</strong> ' + data.prediction;
                document.getElementById('confidence').innerHTML = 
                    '<strong>Confidence:</strong> ' + (data.confidence * 100).toFixed(1) + '%';
                
                // Show probabilities
                let probsHtml = '<strong>Probabilities:</strong><br>';
                for (const [label, prob] of Object.entries(data.probabilities)) {
                    probsHtml += label + ': ' + (prob * 100).toFixed(1) + '%<br>';
                }
                document.getElementById('probabilities').innerHTML = probsHtml;
                
                document.getElementById('warning').textContent = data.warning;
                
                // Show crisis resources for suicide predictions
                let resourcesHtml = '';
                if (data.prediction === 'suicide') {
                    resourcesHtml = '<strong>Crisis Resources:</strong><ul>';
                    data.crisis_resources.forEach(resource => {
                        resourcesHtml += '<li>' + resource + '</li>';
                    });
                    resourcesHtml += '</ul>';
                }
                document.getElementById('resources').innerHTML = resourcesHtml;
            })
            .catch(error => {
                console.error('Error:', error);
                alert('Error analyzing text. Please try again.');
            });
        }
    </script>
</body>
</html>
"""

@app.route('/')
def home():
    return HTML_PAGE

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data or 'text' not in data:
            return jsonify({'error': 'No text provided'})
        
        text = data['text']
        
        # Clean the text
        cleaned_text = clean_text(text)
        
        if not cleaned_text.strip():
            return jsonify({'error': 'Text is empty after cleaning'})
        
        # Vectorize
        features = vectorizer.transform([cleaned_text])
        
        # Predict
        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        
        # Get confidence score
        confidence = probabilities.max()
        
        # Create response
        response = {
            'prediction': prediction,
            'confidence': float(confidence),
            'probabilities': {
                'depression': float(probabilities[0]),
                'normal': float(probabilities[1]),
                'suicide': float(probabilities[2])
            },
            'warning': 'This is not a clinical diagnosis. Please seek professional help if needed.',
            'crisis_resources': [
                'National Suicide Prevention Lifeline: 1-800-273-8255',
                'Crisis Text Line: Text HOME to 741741',
                'International Association for Suicide Prevention: https://www.iasp.info/resources/Crisis_Centres/'
            ]
        }
        
        return jsonify(response)
    
    except Exception as e:
        print(f"Error: {str(e)}")
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True, port=5000)