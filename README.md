# SVM Flask Application

A modern, interactive Flask application for training and using Support Vector Machine (SVM) models.

## Features

✨ **Interactive Web Interface**
- Train SVM models with custom parameters
- Make real-time predictions
- Visualize prediction probabilities
- Save and load trained models
- Real-time model status updates

🎯 **Machine Learning**
- Multiple kernel types: RBF, Linear, Polynomial, Sigmoid
- Adjustable regularization parameter (C)
- Automatic data scaling and normalization
- Model persistence with joblib

🎨 **Modern UI/UX**
- Responsive design (desktop, tablet, mobile)
- Beautiful gradient styling
- Real-time alerts and notifications
- Loading animations
- Smooth transitions and hover effects

## Installation

### 1. Clone/Navigate to the Project
```bash
cd /Users/bhavishyacherakula/Desktop/ds/Streamlit/SVC
```

### 2. Create Virtual Environment (Optional but Recommended)
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

## Usage

### 1. Start the Flask Server
```bash
python app.py
```

The app will start on `http://localhost:5000`

### 2. Access the Web Interface
Open your browser and navigate to `http://localhost:5000`

### 3. Train a Model
1. Enter training data (comma-separated values, one sample per line)
2. Enter corresponding labels (comma-separated integers)
3. Select kernel type and regularization value
4. Click "Train Model"

**Example Data:**
```
Training Data:
2.1, 3.5, 1.2
1.5, 2.8, 0.9
3.2, 4.1, 2.3
4.1, 4.5, 2.8

Labels: 0, 1, 1, 0
```

### 4. Make Predictions
1. Enter feature values (comma-separated)
2. Click "Make Prediction"
3. View predicted class and probability distribution

### 5. Save/Load Models
- **Save Model**: Saves trained model and scaler to `svm_model.pkl` and `scaler.pkl`
- **Load Model**: Loads previously saved models from disk

## Project Structure

```
.
├── app.py                  # Flask application with API routes
├── requirements.txt        # Python dependencies
├── templates/
│   └── index.html         # Web interface
├── static/
│   └── style.css          # Styling
├── uploads/               # Upload folder
└── svm_model.pkl          # Saved model (generated)
└── scaler.pkl             # Saved scaler (generated)
```

## API Endpoints

### Training
**POST** `/api/train`
```json
{
  "data": [[2.1, 3.5, 1.2], [1.5, 2.8, 0.9]],
  "labels": [0, 1],
  "kernel": "rbf",
  "C": 1.0
}
```

### Prediction
**POST** `/api/predict`
```json
{
  "features": [2.5, 3.2, 1.5]
}
```

### Save Model
**POST** `/api/save_model`

### Load Model
**POST** `/api/load_model`

### Status
**GET** `/api/status`

## Kernel Types

| Kernel | Best For | Use Case |
|--------|----------|----------|
| **RBF** | Non-linear data | Most general-purpose problems |
| **Linear** | Linearly separable data | Simple, fast classification |
| **Polynomial** | Polynomial patterns | Complex curved boundaries |
| **Sigmoid** | Neural network-like patterns | Specific domain patterns |

## Parameters

- **Kernel**: Algorithm type for SVM
- **C (Regularization)**: Controls overfitting
  - Smaller C: More regularization, simpler model
  - Larger C: Less regularization, more complex model
  - Recommended range: 0.01 - 10.0

## Browser Compatibility

- Chrome/Chromium ✓
- Firefox ✓
- Safari ✓
- Edge ✓

## Troubleshooting

### Port Already in Use
If port 5000 is already in use, modify `app.py`:
```python
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)  # Change port here
```

### Module Not Found
Ensure all dependencies are installed:
```bash
pip install -r requirements.txt
```

### Model Not Training
Check that:
- Data and labels have matching lengths
- All values are numeric
- At least 2 samples are provided

## License

This project is provided as-is for educational and research purposes.

## Built With

- **Flask** - Web framework
- **Scikit-learn** - Machine learning library
- **NumPy** - Numerical computing
- **Bootstrap CSS** - Styling framework

---

**Happy Machine Learning! 🚀**
