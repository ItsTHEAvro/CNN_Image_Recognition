# CNN Image Recognition Project 🧠🖼️

## 📋 Overview
This project implements a **Convolutional Neural Network (CNN)** for image recognition and compares its performance with a **Multi-Layer Perceptron (MLP)**. The project demonstrates why CNNs are superior for computer vision tasks.

### Objectives Completed:
✅ Build CNN using convolution, pooling, and dense layers  
✅ Train on CIFAR-10 and Fashion-MNIST datasets  
✅ Compare performance with MLP  
✅ Generate comprehensive performance metrics and visualizations  

---

## 🎯 Features
- **CNN Architecture**: Deep CNN with:
  - 3 Convolutional blocks with batch normalization
  - Max pooling layers for downsampling
  - Dropout for regularization
  - Dense layers for classification

- **MLP Architecture**: Baseline model with:
  - Multiple fully connected layers
  - Batch normalization
  - Dropout regularization

- **Datasets**:
  - **CIFAR-10**: 60,000 natural images (32×32 RGB, 10 classes)
  - **Fashion-MNIST**: 70,000 fashion items (28×28 grayscale, 10 classes)

---

## 🏗️ Model Architecture

### CNN Model
```
Input → Conv2D(32) → BatchNorm → Conv2D(32) → BatchNorm → MaxPool(2×2) → Dropout(0.25)
     → Conv2D(64) → BatchNorm → Conv2D(64) → BatchNorm → MaxPool(2×2) → Dropout(0.25)
     → Conv2D(128) → BatchNorm → Conv2D(128) → BatchNorm → MaxPool(2×2) → Dropout(0.4)
     → Flatten → Dense(256) → BatchNorm → Dropout(0.5)
     → Dense(128) → BatchNorm → Dropout(0.5)
     → Dense(10, softmax) → Output
```

**Total Parameters**: ~1.5M (varies by input size)

### MLP Model
```
Input → Flatten → Dense(512) → BatchNorm → Dropout(0.5)
     → Dense(256) → BatchNorm → Dropout(0.5)
     → Dense(128) → BatchNorm → Dropout(0.5)
     → Dense(10, softmax) → Output
```

**Total Parameters**: ~1M (varies by input size)

---

## 🚀 Getting Started

### Prerequisites
- **Python 3.8+** (recommended: Python 3.9 or 3.10)
- **pip** (Python package manager)
- At least **4GB RAM** (8GB+ recommended)
- **GPU** (optional but recommended for faster training)

### Step-by-Step Installation Guide

#### 1️⃣ **Create Virtual Environment**

Open your terminal/command prompt in the project directory and run:

**Windows (CMD):**
```cmd
python -m venv venv
```

**Windows (PowerShell):**
```powershell
python -m venv venv
```

**Linux/Mac:**
```bash
python3 -m venv venv
```

> **What this does**: Creates an isolated Python environment named `venv` in your project folder.

---

#### 2️⃣ **Activate Virtual Environment**

**Windows (CMD):**
```cmd
venv\Scripts\activate
```

**Windows (PowerShell):**
```powershell
venv\Scripts\Activate.ps1
```
> ⚠️ If you get an error about execution policy, run:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

**Linux/Mac:**
```bash
source venv/bin/activate
```

> **Success indicator**: Your prompt should now start with `(venv)`:
> ```
> (venv) F:\Desktop>
> ```

---

#### 3️⃣ **Install Required Packages**

With the virtual environment activated, install dependencies:

```bash
pip install -r requirements.txt
```

This will install:
- **TensorFlow** 2.12+ (Deep learning framework)
- **NumPy** (Numerical computing)
- **Matplotlib** (Plotting)
- **Scikit-learn** (Metrics)
- **Seaborn** (Enhanced visualizations)

**Installation time**: 5-10 minutes depending on internet speed

---

#### 4️⃣ **Verify Installation**

Check if packages are installed correctly:

```bash
pip list
```

You should see tensorflow, numpy, matplotlib, scikit-learn, and seaborn in the list.

---

## 💻 Usage

### Running the Complete Experiment

Make sure your virtual environment is activated (you see `(venv)` in your prompt), then:

```bash
python cnn_image_recognition.py
```

### What Happens When You Run:

1. **Downloads datasets** (first run only):
   - CIFAR-10: ~170 MB
   - Fashion-MNIST: ~30 MB

2. **Trains CNN on CIFAR-10**:
   - Preprocessing data
   - Training with early stopping
   - Evaluating on test set
   - Generating visualizations

3. **Trains MLP on CIFAR-10**:
   - Same process for comparison

4. **Trains CNN on Fashion-MNIST**:
   - Repeats for second dataset

5. **Trains MLP on Fashion-MNIST**:
   - Completes comparison

6. **Generates final summary**:
   - Comparison metrics
   - Performance analysis

**Estimated Runtime**:
- **With GPU**: 20-40 minutes
- **CPU only**: 1-3 hours

---

## 📊 Output Files & Results

After running the script, you'll get:

### 1. **Saved Models** (`.h5` files)
   - `cnn_model_cifar10.h5` - CNN trained on CIFAR-10
   - `mlp_model_cifar10.h5` - MLP trained on CIFAR-10
   - `cnn_model_fashion_mnist.h5` - CNN trained on Fashion-MNIST
   - `mlp_model_fashion_mnist.h5` - MLP trained on Fashion-MNIST

### 2. **Training History Plots** (`.png` files)
   - `CNN_cifar10_history.png` - CNN training/validation curves (CIFAR-10)
   - `MLP_cifar10_history.png` - MLP training/validation curves (CIFAR-10)
   - `CNN_fashion_mnist_history.png` - CNN curves (Fashion-MNIST)
   - `MLP_fashion_mnist_history.png` - MLP curves (Fashion-MNIST)

### 3. **Confusion Matrices** (`.png` files)
   - `CNN_cifar10_confusion_matrix.png`
   - `MLP_cifar10_confusion_matrix.png`
   - `CNN_fashion_mnist_confusion_matrix.png`
   - `MLP_fashion_mnist_confusion_matrix.png`

### 4. **Console Output**
The script will generate:
### 4. **Console Output**
The script will generate:
   - Model summaries (layer-by-layer architecture)
   - Training progress with epoch-by-epoch metrics
   - Test accuracy and loss for each model
   - Classification reports (precision, recall, F1-score per class)
   - Final comparison summary

---

## 📈 Expected Results

### Why CNN Outperforms MLP:

1. **Spatial Feature Learning**: Convolution layers preserve and learn spatial relationships
2. **Parameter Efficiency**: Weight sharing reduces parameters and prevents overfitting
3. **Translation Invariance**: Better handles shifted/rotated images
4. **Hierarchical Features**: Learns edges → textures → patterns → objects

### Typical Performance:

| Dataset | CNN Accuracy | MLP Accuracy | CNN Advantage |
|---------|-------------|--------------|---------------|
| **CIFAR-10** | 75-85% | 45-55% | +25-35% |
| **Fashion-MNIST** | 90-93% | 88-90% | +2-5% |

> **Note**: Fashion-MNIST has smaller gap because images are simpler (grayscale, centered objects)

### Sample Output:
```
================================================================
COMPARISON RESULTS
================================================================

Dataset: CIFAR10

CNN Test Accuracy: 78.45%
MLP Test Accuracy: 52.13%

Improvement: +26.32%
Relative Improvement: +50.47%
```

---

## 🔧 Customization & Advanced Usage

### Adjust Training Parameters

Edit `cnn_image_recognition.py` and modify the `main()` function:

```python
# Change number of epochs
cifar_results = train_and_evaluate(dataset_name='cifar10', epochs=100, batch_size=128)

# Change batch size
fashion_results = train_and_evaluate(dataset_name='fashion_mnist', epochs=50, batch_size=64)
```

### Train on Single Dataset Only

Comment out the dataset you don't want:

```python
def main():
    # Train on CIFAR-10 only
    cifar_results = train_and_evaluate(dataset_name='cifar10', epochs=50, batch_size=128)
    
    # # Comment out Fashion-MNIST
    # fashion_results = train_and_evaluate(dataset_name='fashion_mnist', epochs=50, batch_size=128)
```

### Load Saved Models

```python
from tensorflow import keras

# Load a trained model
model = keras.models.load_model('cnn_model_cifar10.h5')

# Make predictions
predictions = model.predict(test_images)
```

---

## 🛠️ Troubleshooting

### Issue: "No module named 'tensorflow'"
**Solution**: Make sure virtual environment is activated and packages are installed:
```bash
venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

### Issue: "Python not recognized"
**Solution**: Install Python from [python.org](https://www.python.org/downloads/) and add to PATH

### Issue: Training is very slow
**Solution**: 
- Reduce epochs: `epochs=20` instead of `epochs=50`
- Increase batch size: `batch_size=256` instead of `batch_size=128`
- Train on Fashion-MNIST only (faster than CIFAR-10)

### Issue: Out of Memory
**Solution**:
- Reduce batch size: `batch_size=64` or `batch_size=32`
- Close other applications
- Train models separately (comment out one dataset)

### Issue: GPU not detected
**Solution**: 
- Install `tensorflow-gpu` (optional)
- CPU training will work but be slower
- Verify GPU: Run `python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"`

---

## 📁 Project Structure

```
tota/
│
├── venv/                          # Virtual environment (created by you)
│   ├── Scripts/                   # Activation scripts (Windows)
│   ├── Lib/                       # Installed packages
│   └── ...
│
├── cnn_image_recognition.py       # Main script
├── requirements.txt               # Package dependencies
├── README.md                      # This file
├── desc.txt                       # Project description
│
├── CNN_cifar10_history.png        # Generated plots
├── MLP_cifar10_history.png
├── CNN_fashion_mnist_history.png
├── MLP_fashion_mnist_history.png
│
├── CNN_cifar10_confusion_matrix.png
├── MLP_cifar10_confusion_matrix.png
├── CNN_fashion_mnist_confusion_matrix.png
├── MLP_fashion_mnist_confusion_matrix.png
│
├── cnn_model_cifar10.h5          # Saved models
├── mlp_model_cifar10.h5
├── cnn_model_fashion_mnist.h5
└── mlp_model_fashion_mnist.h5
```

---

## 📚 Key Components Explained

### 1. Data Preprocessing
- **Normalization**: Scales pixel values from [0, 255] to [0, 1]
- **One-hot Encoding**: Converts labels to categorical format
- **Train/Validation Split**: 80% training, 20% validation

### 2. Training Features
- **Early Stopping**: Stops training if validation loss doesn't improve for 10 epochs
- **Learning Rate Reduction**: Reduces LR by 50% if loss plateaus for 5 epochs
- **Batch Normalization**: Normalizes layer inputs for stable training
- **Dropout**: Randomly drops neurons to prevent overfitting

### 3. Evaluation Metrics
- **Accuracy**: Overall correct predictions
- **Loss**: Cross-entropy loss value
- **Precision**: Of predicted positives, how many are correct
- **Recall**: Of actual positives, how many are found
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Visual representation of predictions vs actual

---

## 🎓 Learning Outcomes

After completing this project, you will understand:

✅ How to build CNN architectures from scratch  
✅ The difference between CNN and MLP for image tasks  
✅ Why spatial feature learning matters  
✅ How to use TensorFlow/Keras for deep learning  
✅ Proper data preprocessing and normalization  
✅ Training techniques (dropout, batch norm, early stopping)  
✅ Model evaluation and performance metrics  
✅ How to compare different architectures  

---

## 🔗 Dataset Information

### CIFAR-10
- **Classes**: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
- **Training samples**: 50,000
- **Test samples**: 10,000
- **Image size**: 32×32×3 (RGB)
- **Source**: [CIFAR-10 Dataset](https://www.cs.toronto.edu/~kriz/cifar.html)

### Fashion-MNIST
- **Classes**: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot
- **Training samples**: 60,000
- **Test samples**: 10,000
- **Image size**: 28×28×1 (Grayscale)
- **Source**: [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)

---

## 📝 Quick Start Summary

```bash
# 1. Create virtual environment
python -m venv venv

# 2. Activate it (Windows CMD)
venv\Scripts\activate

# 3. Install packages
pip install -r requirements.txt

# 4. Run the script
python cnn_image_recognition.py

# 5. Wait for training to complete (20 mins - 3 hours)

# 6. Check output files and plots!
```

---

## ⚙️ System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **Python** | 3.8 | 3.9 or 3.10 |
| **RAM** | 4 GB | 8 GB+ |
| **Storage** | 2 GB free | 5 GB free |
| **CPU** | Dual-core | Quad-core+ |
| **GPU** | Not required | NVIDIA GPU with CUDA |

---

## 🤝 Contributing

Feel free to:
- Experiment with different architectures
- Try other datasets (MNIST, SVHN, etc.)
- Add data augmentation
- Implement other models (ResNet, VGG, etc.)
- Optimize hyperparameters

---

## 📄 License

This project is for educational purposes.

---

## 🙋 FAQ

**Q: How long does training take?**  
A: 20-40 minutes with GPU, 1-3 hours with CPU only.

**Q: Can I stop training early?**  
A: Yes, press `Ctrl+C`. Early stopping will save the best model automatically.

**Q: What if I don't have a GPU?**  
A: CPU training works fine, just slower. Consider reducing epochs to 20-30.

**Q: Can I use my own images?**  
A: Yes! Load and preprocess them to match the dataset format (normalize to [0,1], resize appropriately).

**Q: Why is CNN better than MLP?**  
A: CNNs preserve spatial relationships through convolution, while MLPs flatten images and lose spatial information.

---

## 📧 Support

If you encounter issues:
1. Check the **Troubleshooting** section above
2. Verify all installation steps were completed
3. Ensure Python 3.8+ is installed
4. Check that virtual environment is activated

---

**Happy Learning! 🚀**

---

*Project created for image recognition learning and CNN vs MLP comparison.*
