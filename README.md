# 🎵 Audio Classification System using Deep Learning

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-green.svg)](https://scikit-learn.org/)

## 📋 Overview

A robust audio classification system built with deep learning techniques to classify environmental sounds from the UrbanSound8K dataset. The system uses Mel-frequency Cepstral Coefficients (MFCCs) as features and a fully connected neural network for classification.

## ✨ Key Features

- **🎯 Multi-class Audio Classification** - Classifies 10 different urban sound categories
- **📊 MFCC Feature Extraction** - Advanced audio feature engineering using librosa
- **🧠 Deep Neural Network** - 4-layer fully connected architecture with dropout regularization
- **📈 Real-time Prediction** - Fast inference on new audio samples
- **🔄 Model Persistence** - Save and load trained models for deployment
- **📚 Interactive Analysis** - Jupyter notebook for exploratory data analysis

## 🎵 Supported Audio Categories

The system can classify the following urban sound categories:

| Category | Description |
|----------|-------------|
| Air Conditioner | HVAC and cooling system sounds |
| Car Horn | Vehicle horn and honking sounds |
| Children Playing | Playground and recreational sounds |
| Dog Bark | Canine vocalizations |
| Drilling | Construction and drilling sounds |
| Engine Idling | Vehicle engine idle sounds |
| Gun Shot | Firearm discharge sounds |
| Jackhammer | Heavy construction equipment |
| Siren | Emergency vehicle sirens |
| Street Music | Outdoor musical performances |

## 🏗️ Model Architecture
Input Layer (40 MFCC features)
↓
Dense Layer (100 neurons) → ReLU → Dropout(0.5)
↓
Dense Layer (200 neurons) → ReLU → Dropout(0.5)
↓
Dense Layer (100 neurons) → ReLU → Dropout(0.5)
↓
Output Layer (10 classes) → Softmax


**Model Statistics:**
- **Total Parameters:** 45,410
- **Trainable Parameters:** 45,410
- **Optimizer:** Adam
- **Loss Function:** Categorical Crossentropy

### Prerequisites

Python 3.8+
TensorFlow 2.x
librosa
scikit-learn
pandas
numpy
matplotlib


## 📊 Feature Engineering

The system extracts comprehensive audio features:

### MFCC Features (40 coefficients)
- **Mel-frequency Cepstral Coefficients** capture spectral characteristics
- **Mean normalization** across time frames for consistency
- **Robust to noise** and variations in recording conditions

### Feature Processing Pipeline
1. Audio loading with librosa (22kHz sampling rate)
2. MFCC extraction (40 coefficients)
3. Mean aggregation across time frames
4. Feature normalization and scaling

## 🔧 Model Training Details

### Training Configuration
- **Epochs:** 500 (with early stopping)
- **Batch Size:** 32
- **Validation Split:** 20%
- **Optimizer:** Adam with default parameters
- **Callbacks:** ModelCheckpoint for best model saving

### Performance Monitoring
- Training and validation accuracy tracking
- Loss curves visualization
- Model checkpointing for best validation performance

## 📈 Results & Performance

### Training Results
- **Training Accuracy:** ~70% (Epoch 161+)
- **Validation Accuracy:** ~80%
- **Model Convergence:** Achieved within 200 epochs
- **Best Model:** Saved based on validation loss

### Performance Metrics
- Real-time prediction capability
- Robust feature extraction pipeline
- Consistent performance across different audio qualities

## 🛠️ Technical Implementation

### Dependencies
- **TensorFlow/Keras:** Deep learning framework
- **librosa:** Audio processing and feature extraction
- **scikit-learn:** Machine learning utilities and preprocessing
- **NumPy/Pandas:** Data manipulation and numerical computing
- **Matplotlib:** Visualization and plotting

### Key Components
- **Feature Extractor:** MFCC-based audio feature engineering
- **Neural Network:** Multi-layer perceptron with dropout regularization
- **Data Pipeline:** Efficient audio loading and preprocessing
- **Model Persistence:** Save/load functionality for deployment

## 🔮 Future Enhancements

- [ ] **Advanced Architectures:** CNN and RNN implementations
- [ ] **Real-time Processing:** Live audio stream classification
- [ ] **Mobile Deployment:** TensorFlow Lite model optimization
- [ ] **Extended Dataset:** Support for more audio categories
- [ ] **Web Interface:** Flask/FastAPI web application
- [ ] **Performance Optimization:** Model quantization and pruning

## 🧪 Experimentation

The project includes comprehensive experimentation capabilities:

- **Hyperparameter Tuning:** Grid search for optimal parameters
- **Architecture Variants:** Different network configurations
- **Feature Engineering:** Alternative audio feature extraction methods
- **Data Augmentation:** Audio transformation techniques
