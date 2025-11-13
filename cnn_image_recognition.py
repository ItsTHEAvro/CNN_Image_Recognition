"""
CNN Image Recognition using CIFAR-10 and Fashion-MNIST
Compares CNN performance with MLP (Multi-Layer Perceptron)
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import cifar10, fashion_mnist
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# Set random seed for reproducibility
np.random.seed(42)
tf.random.set_seed(42)


def build_cnn_model(input_shape, num_classes):
    """
    Build CNN model with convolution, pooling, and dense layers
    """
    model = keras.Sequential([
        # First Convolutional Block
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Second Convolutional Block
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Third Convolutional Block
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),
        
        # Dense Layers
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model


def build_mlp_model(input_shape, num_classes):
    """
    Build MLP model for comparison
    """
    model = keras.Sequential([
        layers.Flatten(input_shape=input_shape),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model


def load_and_preprocess_data(dataset_name='cifar10'):
    """
    Load and preprocess the dataset
    """
    if dataset_name == 'cifar10':
        (x_train, y_train), (x_test, y_test) = cifar10.load_data()
        class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                      'dog', 'frog', 'horse', 'ship', 'truck']
    else:  # fashion_mnist
        (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
        # Add channel dimension for Fashion-MNIST
        x_train = np.expand_dims(x_train, -1)
        x_test = np.expand_dims(x_test, -1)
        class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                      'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
    
    # Normalize pixel values to [0, 1]
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    
    # Convert labels to one-hot encoding
    y_train = keras.utils.to_categorical(y_train, len(class_names))
    y_test = keras.utils.to_categorical(y_test, len(class_names))
    
    return (x_train, y_train), (x_test, y_test), class_names


def plot_training_history(history, model_name, dataset_name):
    """
    Plot training and validation accuracy/loss
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot accuracy
    axes[0].plot(history.history['accuracy'], label='Training Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy')
    axes[0].set_title(f'{model_name} - {dataset_name} - Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot loss
    axes[1].plot(history.history['loss'], label='Training Loss')
    axes[1].plot(history.history['val_loss'], label='Validation Loss')
    axes[1].set_title(f'{model_name} - {dataset_name} - Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(f'{model_name}_{dataset_name}_history.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_confusion_matrix(y_true, y_pred, class_names, model_name, dataset_name):
    """
    Plot confusion matrix
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'{model_name} - {dataset_name} - Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(f'{model_name}_{dataset_name}_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()


def train_and_evaluate(dataset_name='cifar10', epochs=50, batch_size=128):
    """
    Train and evaluate both CNN and MLP models
    """
    print(f"\n{'='*60}")
    print(f"Training on {dataset_name.upper()} dataset")
    print(f"{'='*60}\n")
    
    # Load data
    (x_train, y_train), (x_test, y_test), class_names = load_and_preprocess_data(dataset_name)
    input_shape = x_train.shape[1:]
    num_classes = len(class_names)
    
    print(f"Training samples: {x_train.shape[0]}")
    print(f"Test samples: {x_test.shape[0]}")
    print(f"Input shape: {input_shape}")
    print(f"Number of classes: {num_classes}\n")
    
    # Callbacks
    early_stopping = keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=10, restore_best_weights=True
    )
    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7
    )
    
    results = {}
    
    # Train CNN
    print("\n" + "="*60)
    print("Training CNN Model")
    print("="*60)
    
    cnn_model = build_cnn_model(input_shape, num_classes)
    cnn_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("\nCNN Model Summary:")
    cnn_model.summary()
    
    cnn_history = cnn_model.fit(
        x_train, y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_split=0.2,
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )
    
    # Evaluate CNN
    cnn_loss, cnn_accuracy = cnn_model.evaluate(x_test, y_test, verbose=0)
    print(f"\nCNN Test Accuracy: {cnn_accuracy*100:.2f}%")
    print(f"CNN Test Loss: {cnn_loss:.4f}")
    
    # Plot CNN history
    plot_training_history(cnn_history, 'CNN', dataset_name)
    
    # CNN predictions and confusion matrix
    y_pred_cnn = np.argmax(cnn_model.predict(x_test), axis=1)
    y_true = np.argmax(y_test, axis=1)
    plot_confusion_matrix(y_true, y_pred_cnn, class_names, 'CNN', dataset_name)
    
    results['CNN'] = {
        'accuracy': cnn_accuracy,
        'loss': cnn_loss,
        'history': cnn_history
    }
    
    # Train MLP
    print("\n" + "="*60)
    print("Training MLP Model")
    print("="*60)
    
    mlp_model = build_mlp_model(input_shape, num_classes)
    mlp_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("\nMLP Model Summary:")
    mlp_model.summary()
    
    mlp_history = mlp_model.fit(
        x_train, y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_split=0.2,
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )
    
    # Evaluate MLP
    mlp_loss, mlp_accuracy = mlp_model.evaluate(x_test, y_test, verbose=0)
    print(f"\nMLP Test Accuracy: {mlp_accuracy*100:.2f}%")
    print(f"MLP Test Loss: {mlp_loss:.4f}")
    
    # Plot MLP history
    plot_training_history(mlp_history, 'MLP', dataset_name)
    
    # MLP predictions and confusion matrix
    y_pred_mlp = np.argmax(mlp_model.predict(x_test), axis=1)
    plot_confusion_matrix(y_true, y_pred_mlp, class_names, 'MLP', dataset_name)
    
    results['MLP'] = {
        'accuracy': mlp_accuracy,
        'loss': mlp_loss,
        'history': mlp_history
    }
    
    # Comparison
    print("\n" + "="*60)
    print("COMPARISON RESULTS")
    print("="*60)
    print(f"\nDataset: {dataset_name.upper()}")
    print(f"\nCNN Test Accuracy: {cnn_accuracy*100:.2f}%")
    print(f"MLP Test Accuracy: {mlp_accuracy*100:.2f}%")
    print(f"\nImprovement: {(cnn_accuracy - mlp_accuracy)*100:.2f}%")
    print(f"Relative Improvement: {((cnn_accuracy - mlp_accuracy)/mlp_accuracy)*100:.2f}%")
    
    # Classification reports
    print("\n" + "-"*60)
    print("CNN Classification Report:")
    print("-"*60)
    print(classification_report(y_true, y_pred_cnn, target_names=class_names))
    
    print("\n" + "-"*60)
    print("MLP Classification Report:")
    print("-"*60)
    print(classification_report(y_true, y_pred_mlp, target_names=class_names))
    
    # Save models
    cnn_model.save(f'cnn_model_{dataset_name}.h5')
    mlp_model.save(f'mlp_model_{dataset_name}.h5')
    print(f"\nModels saved: cnn_model_{dataset_name}.h5 and mlp_model_{dataset_name}.h5")
    
    return results


def main():
    """
    Main function to run experiments on both datasets
    """
    print("="*60)
    print("CNN vs MLP Image Recognition Comparison")
    print("="*60)
    
    # Train on CIFAR-10
    print("\n\nStarting CIFAR-10 Experiment...")
    cifar_results = train_and_evaluate(dataset_name='cifar10', epochs=50, batch_size=128)
    
    # Train on Fashion-MNIST
    print("\n\nStarting Fashion-MNIST Experiment...")
    fashion_results = train_and_evaluate(dataset_name='fashion_mnist', epochs=50, batch_size=128)
    
    # Final Summary
    print("\n" + "="*60)
    print("FINAL SUMMARY - ALL EXPERIMENTS")
    print("="*60)
    
    print("\nCIFAR-10 Results:")
    print(f"  CNN Accuracy: {cifar_results['CNN']['accuracy']*100:.2f}%")
    print(f"  MLP Accuracy: {cifar_results['MLP']['accuracy']*100:.2f}%")
    print(f"  CNN Advantage: {(cifar_results['CNN']['accuracy'] - cifar_results['MLP']['accuracy'])*100:.2f}%")
    
    print("\nFashion-MNIST Results:")
    print(f"  CNN Accuracy: {fashion_results['CNN']['accuracy']*100:.2f}%")
    print(f"  MLP Accuracy: {fashion_results['MLP']['accuracy']*100:.2f}%")
    print(f"  CNN Advantage: {(fashion_results['CNN']['accuracy'] - fashion_results['MLP']['accuracy'])*100:.2f}%")
    
    print("\n" + "="*60)
    print("Experiment Completed Successfully!")
    print("="*60)


if __name__ == "__main__":
    main()
