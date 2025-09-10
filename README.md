# VGG16 Transfer Learning for Medical Image Classification (TBX11 Dataset)

A high-performance medical image classification system using VGG16 transfer learning with mixed precision training (`float16`) for classifying tuberculosis X-ray images. Achieves **98.53% accuracy** with a compact **129 MB** model.

## 📋 Table of Contents

- [Overview](#overview)
- [Project Team](#project-team)
- [Key Features](#key-features)
- [Model Performance](#model-performance)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Training Configuration](#training-configuration)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Results & Visualization](#results--visualization)
- [Modular Design](#modular-design)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgments](#acknowledgments)

## 🔬 Overview

This project implements a state-of-the-art medical image classification system for detecting tuberculosis in chest X-rays using transfer learning with VGG16. The model uses mixed precision training (`float16`) to achieve superior performance while maintaining a compact model size.

### Classes
- **Health**: Normal chest X-rays
- **Sick**: Abnormal chest X-rays (non-TB pathologies)
- **TB**: Tuberculosis positive chest X-rays

## 👥 Project Team

**Student Researchers:**
- BSSE23010
- BSSE23029
- BSSE23075

**Supervisor:**
[Dr. Muhammad Asif](https://itu.edu.pk/faculty-itu/muhammad-asif/) - Information Technology University

## ✨ Key Features

- 🏥 **Medical Image Classification**: Specialized for tuberculosis detection
- 🎯 **High Accuracy**: 98.53% test accuracy with 97.54 Matthews Correlation Coefficient
- 📦 **Compact Model**: 129 MB (12.4x smaller than float32 version)
- ⚡ **Mixed Precision**: `float16` training for efficiency and implicit regularization
- 🔄 **Transfer Learning**: Leverages pre-trained VGG16 features
- 📊 **Comprehensive Metrics**: Detailed evaluation with confusion matrices and diagnostic metrics
- 🎨 **Rich Visualizations**: Training curves, weight distributions, and TensorBoard integration
- 🧩 **Modular Design**: Clean, reusable code architecture
- 📈 **TensorBoard Support**: Real-time training monitoring

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| **Overall Accuracy** | **98.53%** |
| **Matthews Correlation Coefficient** | **97.54%** |
| **Model Size** | **129 MB** |
| **Precision (Macro-Avg)** | **98.57%** |
| **Recall (Macro-Avg)** | **97.06%** |
| **F1-Score (Macro-Avg)** | **97.78%** |

### Per-Class Performance
| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Health | 97.71% | 99.67% | 98.68% | 300 |
| Sick | 99.33% | 99.00% | 99.17% | 300 |
| TB | 98.67% | 92.50% | 95.48% | 80 |

## 🚀 Installation

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (recommended for training)
- 8GB+ RAM

### Clone Repository
```bash
git clone https://github.com/your-username/VGG16_TBX11_float16.git
cd VGG16_TBX11_float16
```

### Install Dependencies
```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install requirements
pip install -r requirements.txt
```

## 🏃‍♂️ Quick Start

### For Image Classification (Inference)
```bash
# Place your images in the input/ directory
python classify_images.py
```

### For Model Training
```bash
# Download dataset first (see Dataset section)
python train_model.py
```

### Using Modular Components
```python
from src import inference, config

# Classify images using modular approach
inference.classify_images_in_directory(
    input_dir=config.INPUT_DIR,
    output_dir=config.OUTPUT_DIR,
    classifier_model_path=config.CLASSIFIER_MODEL_PATH,
    class_names=config.CLASS_NAMES,
    image_size=config.INFERENCE_IMAGE_SIZE
)
```

## 📁 Dataset

### Download Complete Dataset
The full TBX11 dataset is available for download:
[**Download Dataset (Google Drive)**](https://drive.google.com/file/d/10wy7PLqemYNSqSNscqYFami9Mzq5KLYy/view?usp=sharing)

### Dataset Structure
```
Model_train_db/
├── train/
│   ├── health/
│   ├── sick/
│   └── tb/
├── validation/
│   ├── health/
│   ├── sick/
│   └── tb/
└── test/
    ├── health/
    ├── sick/
    └── tb/
```

> **Note**: The `Model_train_db/` included in this repository contains only structural reference. Download the complete dataset from the link above for training.

## 🏗️ Model Architecture

### Base Model
- **Pre-trained VGG16** (ImageNet weights, frozen)
- **Input Size**: 512×512×3 pixels
- **Feature Extraction**: Global feature maps → Flattened features

### Classifier Head
```python
Sequential([
    Dense(1024, activation='relu'),     # 134,218,752 params
    Dropout(0.5),                       # Regularization
    Dense(3, activation='softmax')      # 3,075 params
])
```

**Total Parameters**: 134,221,827 (all trainable)

## ⚙️ Training Configuration

| Parameter | Value |
|-----------|-------|
| **Precision** | Mixed Float16 |
| **Image Size** | 512×512 pixels |
| **Batch Size** | 32 |
| **Learning Rate** | 1e-4 (adaptive) |
| **Epochs** | 100 (with early stopping) |
| **Optimizer** | Adam |
| **Loss Function** | Categorical Crossentropy |

### Callbacks
- **ModelCheckpoint**: Save best model based on validation accuracy
- **EarlyStopping**: Stop training when validation loss plateaus
- **ReduceLROnPlateau**: Adaptive learning rate reduction
- **TensorBoard**: Real-time training visualization
- **Custom Confusion Matrix Logger**: Per-epoch confusion matrices

## 💻 Usage

### Training a New Model
```bash
# Ensure dataset is downloaded and placed in Model_train_db/
python train_model.py

# Or use the modular version
python train_model_modular.py
```

### Classifying Images
```bash
# Place images in input/ directory
python classify_images.py

# Results will be organized in output/ directory:
# output/health/, output/sick/, output/tb/
```

### Monitoring Training
```bash
# Launch TensorBoard
tensorboard --logdir artifacts/logs

# Open browser to http://localhost:6006
```

### Using Pre-trained Model
The repository includes a pre-trained model (`model/best_head_model_float16_129mb.keras`) ready for inference.

## 📂 Project Structure

```
VGG16_TBX11_float16/
├── 📁 src/                          # Modular source code
│   ├── __init__.py                  # Package initialization
│   ├── config.py                    # Configuration & constants
│   ├── feature_extraction.py        # VGG16 feature extraction
│   ├── model_builder.py             # Model architecture
│   ├── callbacks.py                 # Custom training callbacks
│   ├── training.py                  # Training orchestration
│   ├── evaluation.py                # Model evaluation & metrics
│   └── visualization.py             # Plotting & saving results
├── 📁 model/                        # Trained models
│   └── best_head_model_float16_129mb.keras
├── 📁 input/                        # Input images for classification
├── 📁 output/                       # Classified image outputs
├── 📁 reports/                      # Generated reports & visualizations
│   ├── documentation.md             # Detailed model report
│   ├── *.png                        # Performance plots
│   └── ...
├── 📁 documentation/                # Project documentation
│   ├── *.pdf                        # Research reports
│   └── drawio/                      # Architecture diagrams (XML)
├── 📁 artifacts/                    # Training artifacts
│   └── logs/                        # TensorBoard logs
├── 📄 train_model.py                # Original training script
├── 📄 train_model_modular.py        # Modular training script
├── 📄 classify_images.py            # Image classification script
├── 📄 requirements.txt              # Python dependencies
└── 📄 README.md                     # This file
```

## 📈 Results & Visualization

The project generates comprehensive visualizations and reports:

### Training Metrics
- **Accuracy vs Epochs**: Training and validation accuracy curves
- **Loss vs Epochs**: Training and validation loss progression  
- **Learning Rate Schedule**: Adaptive learning rate changes
- **Confusion Matrices**: Per-epoch validation confusion matrices

### Model Analysis
- **Weight Distributions**: Kernel and bias histograms
- **Performance Metrics**: Detailed classification report
- **Confusion Matrix**: Final test set performance

### Accessing Results
```bash
# View training logs
tensorboard --logdir artifacts/logs

# Check generated reports
ls reports/
# → epoch_accuracy.png, confusion_matrix.png, metrics_report.png, etc.
```

## 🧩 Modular Design

The codebase is organized into clean, reusable modules:

```python
# Example: Using individual modules
from src import feature_extraction, model_builder, training

# Extract features
base_model = feature_extraction.create_base_model()
features, labels, classes = feature_extraction.extract_features(data_dir, base_model)

# Build and train model
model = model_builder.build_classifier_model(features.shape[1])
history = training.train_model(model, features, labels, val_features, val_labels, classes)
```

### Module Overview
- **`config.py`**: Centralized configuration management
- **`feature_extraction.py`**: VGG16 feature extraction utilities
- **`model_builder.py`**: Neural network architecture definition
- **`training.py`**: Training pipeline orchestration
- **`evaluation.py`**: Model evaluation and metrics calculation
- **`visualization.py`**: Results visualization and saving
- **`callbacks.py`**: Custom training callbacks

## 🔧 Advanced Configuration

### Mixed Precision Training
```python
# Automatically enabled in config.py
from tensorflow.keras import mixed_precision
policy = mixed_precision.Policy('mixed_float16')
mixed_precision.set_global_policy(policy)
```

### Custom Image Size
```python
# Modify in src/config.py
IMG_WIDTH, IMG_HEIGHT = 512, 512  # Training size
INFERENCE_IMAGE_SIZE = (224, 224)  # Inference size (must match training)
```

### Adding New Classes
1. Update `CLASS_NAMES` in `src/config.py`
2. Update `NUM_CLASSES` accordingly
3. Organize dataset with new class directories
4. Retrain model

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Dr. Muhammad Asif** for project supervision and guidance
- **TensorFlow/Keras Team** for the excellent deep learning framework
- **VGG16 Authors** for the foundational architecture

## 📚 Additional Resources

- [Detailed Model Report](reports/documentation.md)

---

**🔬 For medical research and educational purposes only. Not intended for clinical diagnosis.**
