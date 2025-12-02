# 🌱 Crop Disease Prediction System

An AI-powered web application for detecting and diagnosing crop diseases from leaf images using deep learning and Large Language Models (LLMs). This system combines computer vision with intelligent follow-up questioning to provide accurate disease predictions for farmers.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Technology Stack](#technology-stack)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [Model Details](#model-details)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [API Endpoints](#api-endpoints)
- [Project Structure](#project-structure)
- [Results & Performance](#results--performance)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

This project implements an intelligent crop disease detection system that:

- **Analyzes leaf images** using a MobileNet-based deep learning model
- **Provides disease predictions** across 38 different disease classes
- **Asks intelligent follow-up questions** using Google Gemini AI to improve accuracy
- **Refines predictions** based on farmer responses with progressive confidence boosting
- **Supports 14 crop types**: Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, and Tomato

## ✨ Features

### Core Features
- 🖼️ **Image Upload**: Drag-and-drop or click-to-upload interface for leaf images
- 🤖 **AI-Powered Prediction**: Deep learning model for initial disease classification
- ❓ **Intelligent Follow-up Questions**: Dynamic question generation using Google Gemini API
- 📊 **Progressive Confidence System**: Confidence scores improve as more information is gathered
- 🎯 **Refined Predictions**: Enhanced accuracy through multi-step refinement process
- 📱 **Responsive UI**: Modern, user-friendly interface optimized for all devices

### Advanced Features
- **Weighted Confidence Calculation**: Combines image classification (50%), crop detection (20%), and Q&A answers (30%)
- **Session Management**: Tracks user sessions for multi-step interactions
- **Fallback Mechanisms**: Graceful degradation when API services are unavailable
- **Model Optimization**: TensorFlow Lite model for efficient inference

## 🛠️ Technology Stack

### Backend
- **Python 3.12+**
- **Flask**: Web framework for API endpoints
- **TensorFlow/TensorFlow Lite**: Deep learning model inference
- **Google Gemini API**: LLM for intelligent question generation and refinement
- **Pillow (PIL)**: Image processing
- **NumPy**: Numerical computations

### Frontend
- **HTML5/CSS3**: Modern, responsive UI
- **JavaScript (ES6+)**: Client-side interactivity
- **Fetch API**: HTTP requests to backend

### Machine Learning
- **MobileNet**: Pre-trained CNN architecture (transfer learning)
- **TensorFlow/Keras**: Model training and deployment
- **Image Augmentation**: Data augmentation for improved generalization

## 🏗️ Architecture

### System Architecture

```
┌─────────────┐
│   Frontend  │ (HTML/CSS/JavaScript)
│  (Browser)  │
└──────┬──────┘
       │ HTTP Requests
       ▼
┌─────────────────────────────────────┐
│         Flask Backend                │
│  ┌───────────────────────────────┐  │
│  │   Image Preprocessing         │  │
│  └───────────┬─────────────────┘  │
│              ▼                      │
│  ┌───────────────────────────────┐  │
│  │  TensorFlow Lite Interpreter  │  │
│  │  (MobileNet Model)            │  │
│  └───────────┬─────────────────┘  │
│              ▼                      │
│  ┌───────────────────────────────┐  │
│  │  Confidence Calculation       │  │
│  │  (Image + Crop + Q&A)        │  │
│  └───────────┬─────────────────┘  │
│              ▼                      │
│  ┌───────────────────────────────┐  │
│  │  Google Gemini API            │  │
│  │  (Question Generation)        │  │
│  └───────────────────────────────┘  │
└─────────────────────────────────────┘
```

### Model Architecture

The system uses **MobileNet** (pre-trained on ImageNet) with the following modifications:

1. **Base Model**: MobileNet (ImageNet weights, top layers removed)
2. **Global Average Pooling**: Reduces spatial dimensions
3. **Dropout Layer**: 0.2 dropout rate for regularization
4. **Dense Layer**: 38-class softmax output layer

```
Input (224×224×3)
    ↓
MobileNet Base (frozen weights)
    ↓
Global Average Pooling 2D
    ↓
Dropout (0.2)
    ↓
Dense (38 classes, softmax)
    ↓
Output (38 disease probabilities)
```

## 📊 Dataset

### PlantVillage Dataset

The model is trained on the **PlantVillage dataset** by Hughes et al., which contains:

- **Total Images**: ~87,000 leaf images
- **Training Set**: 70,295 images
- **Test Set**: 17,572 images
- **Classes**: 38 disease categories

### Supported Crops and Diseases

#### Apple (4 classes)
- Apple Scab
- Black Rot
- Cedar Apple Rust
- Healthy

#### Blueberry (1 class)
- Healthy

#### Cherry (2 classes)
- Powdery Mildew
- Healthy

#### Corn/Maize (4 classes)
- Cercospora Leaf Spot / Gray Leaf Spot
- Common Rust
- Northern Leaf Blight
- Healthy

#### Grape (4 classes)
- Black Rot
- Esca (Black Measles)
- Leaf Blight (Isariopsis Leaf Spot)
- Healthy

#### Orange (1 class)
- Huanglongbing (Citrus Greening)

#### Peach (2 classes)
- Bacterial Spot
- Healthy

#### Pepper/Bell Pepper (2 classes)
- Bacterial Spot
- Healthy

#### Potato (3 classes)
- Early Blight
- Late Blight
- Healthy

#### Raspberry (1 class)
- Healthy

#### Soybean (1 class)
- Healthy

#### Squash (1 class)
- Powdery Mildew

#### Strawberry (2 classes)
- Leaf Scorch
- Healthy

#### Tomato (10 classes)
- Bacterial Spot
- Early Blight
- Late Blight
- Leaf Mold
- Septoria Leaf Spot
- Spider Mites (Two-spotted Spider Mite)
- Target Spot
- Tomato Yellow Leaf Curl Virus
- Tomato Mosaic Virus
- Healthy

## 🧠 Model Details

### Training Configuration

- **Image Size**: 224×224 pixels
- **Batch Size**: 32
- **Epochs**: 25 (with early stopping)
- **Optimizer**: Adam (default parameters)
- **Loss Function**: Categorical Crossentropy
- **Data Augmentation**:
  - Rescaling: 1/255.0
  - Shear Range: 0.2
  - Zoom Range: 0.2
  - Width Shift: 0.2
  - Height Shift: 0.2
  - Fill Mode: Nearest

### Model Performance

- **Test Accuracy**: 94.01%
- **Test Loss**: 19.10
- **Validation Accuracy**: ~92% (varies by epoch)

### Model Conversion

The trained Keras model is converted to **TensorFlow Lite** format for:
- **Faster inference** on edge devices
- **Reduced model size**
- **Cross-platform compatibility**

## 📦 Installation

### Prerequisites

- Python 3.12 or higher
- pip (Python package manager)
- Google Gemini API key (optional, for enhanced features)

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd "CROP DISEASE PREDICTION"
```

### Step 2: Create Virtual Environment

```bash
python -m venv venv
```

### Step 3: Activate Virtual Environment

**Windows:**
```bash
venv\Scripts\activate
```

**Linux/Mac:**
```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
cd Backend
pip install -r requirements.txt
```

### Step 5: Download Model Files

Ensure the following model files are present in the `Backend` directory:
- `crop_prediction.tflite` - TensorFlow Lite model for inference
- `plant-disease-model-complete.pth` - PyTorch model (if available)

## ⚙️ Configuration

### Environment Variables

Create a `.env` file in the `Backend` directory (or use `env_template.txt` as reference):

```env
# Google Gemini API Configuration
# Get your API key from: https://aistudio.google.com/app/apikey
GOOGLE_API_KEY=your_api_key_here

# Optional: Adjust timeout (default: 30 seconds)
GEMINI_TIMEOUT_SEC=30
```

### Model Configuration

The model expects:
- **Input Size**: 224×224×3 (RGB images)
- **Input Type**: uint8 or float32 (normalized to [0,1])
- **Output**: 38-class probability distribution

## 🚀 Usage

### Starting the Backend Server

1. Navigate to the Backend directory:
```bash
cd Backend
```

2. Run the Flask application:
```bash
python app.py
```

Or use the newer version:
```bash
python app_new.py
```

The server will start on `http://localhost:5000`

### Using the Web Interface

1. Open your browser and navigate to `http://localhost:5000`
2. **Select Crop Type**: Choose your crop from the dropdown menu
3. **Upload Image**: Click or drag-and-drop a leaf image
4. **Get Prediction**: Click "Predict Disease" button
5. **Answer Questions**: If uncertain, answer follow-up questions
6. **View Refined Results**: Get improved predictions with higher confidence

### API Usage

#### Predict Disease

```bash
curl -X POST http://localhost:5000/predict \
  -F "file=@path/to/leaf_image.jpg" \
  -F "crop_name=Tomato"
```

#### Refine Prediction

```bash
curl -X POST http://localhost:5000/refine \
  -H "Content-Type: application/json" \
  -d '{
    "top_classes": [["Tomato___Early_blight", 0.65], ["Tomato___Late_blight", 0.35]],
    "answers": {"0": "yes", "1": "circular spots"},
    "crop_name": "Tomato"
  }'
```

## 🔌 API Endpoints

### `GET /`
- **Description**: Serves the main web interface
- **Response**: HTML page

### `GET /crops`
- **Description**: Returns list of available crops
- **Response**: JSON with crop list
```json
{
  "crops": ["Apple", "Blueberry", "Cherry", ...]
}
```

### `POST /predict`
- **Description**: Predicts disease from uploaded image
- **Request**: Multipart form data with `file` and optional `crop_name`
- **Response**: JSON with predictions and follow-up questions
```json
{
  "session_id": "uuid",
  "status": "uncertain",
  "prediction": [["Disease_Name", 0.65], ["Disease_Name_2", 0.35]],
  "crop_name": "Tomato",
  "original_confidence": 0.85,
  "current_confidence": 0.55,
  "followup_questions": ["Question 1", "Question 2"],
  "progressive_confidence_updates": [...]
}
```

### `POST /answer`
- **Description**: Submits answer to follow-up question and gets updated prediction
- **Request**: JSON with `session_id` and `answer`
- **Response**: Updated confidence and next questions or final prediction

### `POST /refine`
- **Description**: Refines prediction based on answers (legacy endpoint)
- **Request**: JSON with `top_classes`, `answers`, and `crop_name`
- **Response**: Refined prediction with boosted confidence

### `GET /health`
- **Description**: Health check endpoint
- **Response**: `{"status": "ok"}`

## 📁 Project Structure

```
CROP DISEASE PREDICTION/
│
├── Backend/
│   ├── app.py                 # Main Flask application (original)
│   ├── app_new.py             # Enhanced Flask application (recommended)
│   ├── crop_prediction.tflite # TensorFlow Lite model
│   ├── plant-disease-model-complete.pth  # PyTorch model
│   ├── requirements.txt       # Python dependencies
│   ├── env_template.txt       # Environment variable template
│   └── __pycache__/          # Python cache files
│
├── templates/
│   └── index.html             # Main web interface
│
├── Reports/
│   ├── 7Th_Semester_B.Tech._Thesis.pdf  # Thesis document
│   ├── Crop Disease Prediction.pdf      # Project report
│   ├── Crop Disease.ipynb               # Jupyter notebook (training)
│   ├── PlantVillage_38_Classes_LLM_Training_Data.xlsx  # Dataset info
│   └── UI.png                          # UI screenshot
│
├── Figures/
│   ├── Architecture Diagram.png
│   ├── Confusion_Matrix.png
│   ├── MobileNet Main Architecture.png
│   ├── Proposed_Model.png
│   ├── Training_Accuracy.png
│   ├── Training_Loss.png
│   └── ... (other visualization files)
│
├── index_first.html           # Alternative frontend (legacy)
├── README.md                  # This file
└── venv/                      # Virtual environment (excluded from git)
```

## 📈 Results & Performance

### Model Evaluation Metrics

- **Overall Test Accuracy**: 94.01%
- **Test Loss**: 19.10
- **Training Accuracy**: ~89% (final epoch)
- **Validation Accuracy**: ~92% (final epoch)

### Confidence System

The system uses a **weighted confidence calculation**:

1. **Image Classification** (50% weight): Direct model prediction
2. **Crop Detection** (20% weight): Crop name extraction from class label
3. **Q&A Answers** (30% weight): Progressive confidence boost from answers

**Confidence Thresholds**:
- **Confident**: ≥ 90% total confidence
- **Uncertain**: < 90% total confidence (triggers follow-up questions)

### Progressive Refinement

- Initial prediction may show lower confidence (artificially lowered for UX)
- Follow-up questions help differentiate between similar diseases
- Each answer improves confidence score
- Final prediction typically achieves ≥ 90% confidence

## 🔬 Technical Details

### Image Preprocessing

1. **Resize**: Images resized to 224×224 pixels using LANCZOS resampling
2. **Color Conversion**: Converted to RGB format
3. **Normalization**: 
   - For uint8 models: Direct pixel values (0-255)
   - For float32 models: Normalized to [0, 1] range

### Model Inference

1. **Input Preparation**: Image preprocessed and batched
2. **TensorFlow Lite Inference**: Model runs on optimized TFLite interpreter
3. **Output Processing**: 
   - Handles quantization if present
   - Applies softmax if outputs are logits
   - Extracts top-2 predictions

### LLM Integration

**Google Gemini API** is used for:
- **Dynamic Question Generation**: Creates context-aware follow-up questions
- **Prediction Refinement**: Analyzes answers to improve disease identification
- **Reasoning**: Provides explanations for predictions

**Fallback Mechanism**: If Gemini API is unavailable, system uses predefined questions and simple confidence boosting logic.

## 🎓 Academic Context

This project was developed as part of a **7th Semester B.Tech Thesis**. The system demonstrates:

- **Transfer Learning**: Using pre-trained MobileNet for efficient training
- **Hybrid AI Systems**: Combining deep learning with LLMs
- **Progressive Refinement**: Multi-step prediction improvement
- **Edge Deployment**: TensorFlow Lite for efficient inference

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 Future Enhancements

- [ ] Support for more crop types
- [ ] Mobile app development (iOS/Android)
- [ ] Offline mode with local LLM
- [ ] Multi-language support
- [ ] Treatment recommendations
- [ ] Historical prediction tracking
- [ ] Integration with agricultural databases
- [ ] Real-time camera capture

## 🐛 Known Issues

- Gemini API timeout may occur with slow internet connections
- Large image files (>10MB) may cause performance issues
- Model accuracy varies for rare disease classes

## 📄 License

This project is part of academic research. Please refer to the thesis document for detailed licensing information.

## 🙏 Acknowledgments

- **PlantVillage Dataset**: Hughes et al. for the comprehensive dataset
- **MobileNet**: Google Research for the efficient CNN architecture
- **Google Gemini**: For LLM capabilities
- **TensorFlow Team**: For the deep learning framework

## 📧 Contact

For questions or support, please refer to the thesis document or project reports in the `Reports/` directory.

---

**Note**: This README is generated based on the project files and reports. For the most detailed information, please refer to:
- `Reports/7Th_Semester_B.Tech._Thesis.pdf` - Complete thesis document
- `Reports/Crop Disease Prediction.pdf` - Project report
- `Reports/Crop Disease.ipynb` - Training notebook with detailed code

---

*Last Updated: Based on project files analysis*

