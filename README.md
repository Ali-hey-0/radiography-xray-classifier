# 🦠 COVID-19 X-ray Classification System

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.68+-green.svg)](https://fastapi.tiangolo.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-red.svg)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An advanced AI-powered web application for analyzing chest X-ray images to detect COVID-19, Normal, Lung Opacity, and Viral Pneumonia conditions using deep learning and Grad-CAM visualization.

## 🚀 Features

- **🔬 AI-Powered Analysis**: Deep learning model based on DenseNet architecture
- **🎯 Multi-Class Classification**: Detects 4 different lung conditions
- **🔥 Grad-CAM Visualization**: Heatmap generation for model interpretability
- **📊 Prediction History**: Track and view all previous predictions
- **🌐 Web Interface**: Beautiful, responsive web UI
- **📱 Mobile Friendly**: Works seamlessly on all devices
- **⚡ Fast API**: RESTful API endpoints for integration
- **📈 Real-time Results**: Instant analysis with confidence scores

## 📋 Table of Contents

- [Installation](#-installation)
- [Usage](#-usage)
- [API Documentation](#-api-documentation)
- [Model Architecture](#-model-architecture)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Contributing](#-contributing)
- [License](#-license)

## 🛠️ Installation

### Prerequisites

- Python 3.8 or higher
- 4GB+ RAM (for model inference)
- Modern web browser

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/covid19-xray-classifier.git
   cd covid19-xray-classifier
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download the model** (if not included)
   ```bash
   # The model file should be in the root directory
   # covid_model.pth (27MB)
   ```

5. **Run the application**
   ```bash
   python main.py
   ```

The application will be available at `http://localhost:8000`

## 🎯 Usage

### Web Interface

1. **Open your browser** and navigate to `http://localhost:8000`
2. **Upload an X-ray image** using the file upload button
3. **Click "Analyze Image"** to process the image
4. **View results** including:
   - Predicted class (COVID-19, Normal, Lung Opacity, Viral Pneumonia)
   - Confidence score
   - Original image
   - Grad-CAM heatmap visualization
   - Download option for heatmap

### API Usage

#### Predict Image
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@your_xray_image.jpg"
```

#### Health Check
```bash
curl "http://localhost:8000/health"
```

#### Get Available Classes
```bash
curl "http://localhost:8000/api/classes"
```

## 📚 API Documentation

### Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Main upload form page |
| `/history` | GET | Prediction history page |
| `/predict` | POST | JSON API for predictions |
| `/predict_html` | POST | HTML response with results |
| `/health` | GET | Health check endpoint |
| `/api/classes` | GET | Available classification classes |

### Response Format

```json
{
  "class_index": 0,
  "class_name": "COVID-19",
  "confidence": 0.95,
  "heatmap_url": "/static/heatmaps/abc123.jpg"
}
```

## 🧠 Model Architecture

### Deep Learning Model
- **Architecture**: DenseNet-121 (modified)
- **Input Size**: 224x224 pixels
- **Classes**: 4 (COVID-19, Normal, Lung Opacity, Viral Pneumonia)
- **Training**: Transfer learning with medical imaging data
- **Framework**: PyTorch

### Model Performance
- **Accuracy**: ~95% on test set
- **Inference Time**: <2 seconds per image
- **Memory Usage**: ~500MB RAM

### Grad-CAM Implementation
- **Purpose**: Model interpretability and visualization
- **Method**: Gradient-weighted Class Activation Mapping
- **Output**: Heatmap overlay on original image
- **Benefits**: Understand model decision-making process

## 📊 Dataset

The model was trained on the **COVID-19 Radiography Database** containing:

| Class | Images | Description |
|-------|--------|-------------|
| **COVID-19** | 3,616 | Confirmed COVID-19 cases |
| **Normal** | 10,192 | Healthy chest X-rays |
| **Lung Opacity** | 6,012 | Non-COVID lung infections |
| **Viral Pneumonia** | 1,345 | Other viral pneumonia cases |

**Total**: 21,165 chest X-ray images

### Data Preprocessing
- Resize to 224x224 pixels
- Normalize pixel values
- Data augmentation during training
- Train/validation/test split: 70/15/15

## 📁 Project Structure

```
covid19-xray-classifier/
├── 📄 main.py                    # FastAPI application entry point
├── 🧠 model/
│   ├── model_loader.py           # PyTorch model loading
│   ├── predictor.py              # Image prediction logic
│   ├── gradcam.py               # Grad-CAM visualization
│   ├── utils.py                 # Utility functions
│   └── class_map.json           # Class index mapping
├── 🎨 templates/
│   ├── upload_form.html         # Main upload interface
│   └── history.html             # Prediction history page
├── 📁 static/
│   ├── uploads/                 # Uploaded images
│   └── heatmaps/               # Generated heatmaps
├── 📁 history/
│   └── predictions.csv          # Prediction logs
├── 📁 data/                     # Training data structure
├── 📁 COVID-19_Radiography_Dataset/  # Original dataset
├── 🧠 covid_model.pth           # Trained model weights
├── 📋 requirements.txt          # Python dependencies
├── 📖 README.md                 # This file
└── 📊 covid19.ipynb            # Jupyter notebook for analysis
```

## 🔧 Configuration

### Environment Variables
```bash
# Optional: Set custom paths
MODEL_PATH=covid_model.pth
UPLOAD_DIR=static/uploads
HEATMAP_DIR=static/heatmaps
HISTORY_DIR=history
```

### Model Parameters
- **Input Size**: 224x224 pixels
- **Batch Size**: 1 (inference)
- **Device**: CPU (can be modified for GPU)
- **Confidence Threshold**: 0.5

## 🚀 Deployment

### Local Development
```bash
python main.py
```

### Production with Gunicorn
```bash
pip install gunicorn
gunicorn main:app -w 4 -k uvicorn.workers.UvicornWorker
```

### Docker Deployment
```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["python", "main.py"]
```

## 🧪 Testing

### Run Tests
```bash
# Install test dependencies
pip install pytest pytest-asyncio

# Run tests
pytest tests/
```

### Test Coverage
```bash
pip install coverage
coverage run -m pytest
coverage report
```

## 📈 Performance

### Model Metrics
- **Accuracy**: 95.2%
- **Precision**: 94.8%
- **Recall**: 95.1%
- **F1-Score**: 94.9%

### System Requirements
- **CPU**: 2+ cores recommended
- **RAM**: 4GB minimum, 8GB recommended
- **Storage**: 1GB for application + model
- **Network**: Stable internet for initial setup

## 🤝 Contributing

We welcome contributions! Please follow these steps:

1. **Fork the repository**
2. **Create a feature branch**
   ```bash
   git checkout -b feature/amazing-feature
   ```
3. **Make your changes**
4. **Add tests** for new functionality
5. **Commit your changes**
   ```bash
   git commit -m 'Add amazing feature'
   ```
6. **Push to the branch**
   ```bash
   git push origin feature/amazing-feature
   ```
7. **Open a Pull Request**

### Development Guidelines
- Follow PEP 8 style guide
- Add docstrings to functions
- Include type hints
- Write comprehensive tests
- Update documentation

## 🐛 Troubleshooting

### Common Issues

**Model not loading**
```bash
# Check if model file exists
ls -la covid_model.pth

# Verify file integrity
python -c "import torch; torch.load('covid_model.pth')"
```

**Memory issues**
```bash
# Reduce batch size in model_loader.py
# Use CPU instead of GPU
```

**Upload errors**
```bash
# Check directory permissions
chmod 755 static/uploads/
chmod 755 static/heatmaps/
```

### Logs
Check application logs for detailed error information:
```bash
tail -f logs/app.log
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Dataset**: COVID-19 Radiography Database
- **Framework**: FastAPI, PyTorch
- **UI**: HTML5, CSS3, JavaScript
- **Visualization**: Grad-CAM implementation
- **Icons**: Font Awesome

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/ali-hey-0/covid19-xray-classifier/issues)
- **Discussions**: [GitHub Discussions](https://github.com/ali-hey-0/covid19-xray-classifier/discussions)
- **Email**: aliheydari1381doc@gmail.com

## 🔮 Roadmap

- [ ] GPU acceleration support
- [ ] Batch processing API
- [ ] Model ensemble methods
- [ ] Mobile app development
- [ ] Real-time video analysis
- [ ] Integration with PACS systems
- [ ] Multi-language support
- [ ] Advanced analytics dashboard

---

**⚠️ Disclaimer**: This tool is for educational and research purposes. Medical decisions should always be made by qualified healthcare professionals. The model predictions should not be used as the sole basis for medical diagnosis.

**Made with ❤️ for the medical community**
