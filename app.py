from flask import Flask, render_template, request, jsonify
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_iris
import joblib
import os
import json

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Store model and scaler globally
model = None
scaler = None
model_trained = False

# Load or train Iris model on startup
def load_iris_model():
    global model, scaler, model_trained
    
    # Check if model files exist
    if os.path.exists('svm_model.pkl') and os.path.exists('scaler.pkl'):
        try:
            model = joblib.load('svm_model.pkl')
            scaler = joblib.load('scaler.pkl')
            model_trained = True
            print("✅ Iris model loaded from saved files")
            return
        except Exception as e:
            print(f"⚠️  Error loading saved model: {e}")
    
    # Train model from Iris dataset
    print("🌸 Training Iris flower classifier...")
    iris = load_iris()
    X = iris.data
    y = iris.target
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True)
    model.fit(X_scaled, y)
    model_trained = True
    
    # Save the model
    joblib.dump(model, 'svm_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    
    accuracy = model.score(X_scaled, y)
    print(f"✅ Model trained! Accuracy: {accuracy * 100:.2f}%")

def train_svm(X, y, kernel='rbf', C=1.0, gamma='scale'):
    """Train an SVM model"""
    global model, scaler, model_trained
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = SVC(kernel=kernel, C=C, gamma=gamma, probability=True)
    model.fit(X_scaled, y)
    model_trained = True
    return model

def predict_svm(X):
    """Make predictions using the trained SVM model"""
    if model is None or scaler is None:
        return None
    X_scaled = scaler.transform(X)
    prediction = model.predict(X_scaled)
    probabilities = model.predict_proba(X_scaled)
    return prediction, probabilities

@app.route('/')
def home():
    return render_template('index.html', model_trained=model_trained)

@app.route('/api/train', methods=['POST'])
def train():
    try:
        data = request.json
        training_data = data.get('data')
        labels = data.get('labels')
        kernel = data.get('kernel', 'rbf')
        C = float(data.get('C', 1.0))
        
        # Parse data
        X = np.array(training_data)
        y = np.array(labels)
        
        # Validate data
        if len(X) == 0 or len(y) == 0:
            return jsonify({'error': 'Invalid data format'}), 400
        
        if len(X) != len(y):
            return jsonify({'error': 'Data and labels length mismatch'}), 400
        
        # Train the model
        train_svm(X, y, kernel=kernel, C=C)
        
        # Calculate accuracy
        accuracy = model.score(scaler.transform(X), y)
        
        return jsonify({
            'success': True,
            'message': 'Model trained successfully!',
            'accuracy': float(accuracy),
            'accuracy_percent': round(accuracy * 100, 2)
        })
    except Exception as e:
        return jsonify({'error': f'Training error: {str(e)}'}), 400

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        if not model_trained:
            return jsonify({'error': 'Model not trained yet. Please train a model first.'}), 400
        
        data = request.json
        features = data.get('features')
        
        # Parse features
        X_pred = np.array([features])
        
        # Make prediction
        prediction, probabilities = predict_svm(X_pred)
        
        return jsonify({
            'success': True,
            'prediction': int(prediction[0]),
            'probabilities': probabilities[0].tolist(),
            'confidence': float(max(probabilities[0]) * 100)
        })
    except Exception as e:
        return jsonify({'error': f'Prediction error: {str(e)}'}), 400

@app.route('/api/save_model', methods=['POST'])
def save_model():
    try:
        if model is None or scaler is None:
            return jsonify({'error': 'No model to save'}), 400
        
        # Save model and scaler
        joblib.dump(model, 'svm_model.pkl')
        joblib.dump(scaler, 'scaler.pkl')
        
        return jsonify({
            'success': True,
            'message': 'Model saved successfully!'
        })
    except Exception as e:
        return jsonify({'error': f'Save error: {str(e)}'}), 400

@app.route('/api/load_model', methods=['POST'])
def load_model():
    try:
        global model, scaler, model_trained
        if os.path.exists('svm_model.pkl') and os.path.exists('scaler.pkl'):
            model = joblib.load('svm_model.pkl')
            scaler = joblib.load('scaler.pkl')
            model_trained = True
            return jsonify({
                'success': True,
                'message': 'Model loaded successfully!'
            })
        else:
            return jsonify({'error': 'Model files not found'}), 400
    except Exception as e:
        return jsonify({'error': f'Load error: {str(e)}'}), 400

@app.route('/api/status', methods=['GET'])
def status():
    return jsonify({
        'model_trained': model_trained,
        'model_saved': os.path.exists('svm_model.pkl') and os.path.exists('scaler.pkl')
    })

if __name__ == '__main__':
    load_iris_model()
    app.run(debug=True, host='0.0.0.0', port=5001)

