import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Activation
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from datetime import datetime
import matplotlib.pyplot as plt

class AudioClassificationModel:
    def __init__(self, n_features=40, n_classes=10):
        self.n_features = n_features
        self.n_classes = n_classes
        self.model = None
        self.label_encoder = LabelEncoder()
        self.history = None
    
    def build_model(self):
        """Build the neural network architecture"""
        self.model = Sequential([
            Dense(100, input_shape=(self.n_features,)),
            Activation('relu'),
            Dropout(0.5),
            
            Dense(200),
            Activation('relu'),
            Dropout(0.5),
            
            Dense(100),
            Activation('relu'),
            Dropout(0.5),
            
            Dense(self.n_classes),
            Activation('softmax')
        ])
        
        self.model.compile(
            loss='categorical_crossentropy',
            optimizer=Adam(),
            metrics=['accuracy']
        )
        
        return self.model
    
    def prepare_data(self, X, y, test_size=0.2):
        """Prepare data for training"""
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        y_categorical = to_categorical(y_encoded, num_classes=self.n_classes)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_categorical, test_size=test_size, random_state=42, stratify=y_encoded
        )
        
        return X_train, X_test, y_train, y_test
    
    def train(self, X_train, y_train, X_test, y_test, 
              epochs=500, batch_size=32, model_path='models/saved_models/'):
        """Train the model"""
        
        # Create callbacks
        checkpoint = ModelCheckpoint(
            filepath=f'{model_path}/audio_classification.keras',
            verbose=1,
            save_best_only=True,
            monitor='val_loss'
        )
        
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=50,
            restore_best_weights=True
        )
        
        # Train model
        start_time = datetime.now()
        
        self.history = self.model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(X_test, y_test),
            callbacks=[checkpoint, early_stopping],
            verbose=1
        )
        
        duration = datetime.now() - start_time
        print(f"Training completed in: {duration}")
        
        return self.history
    
    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            print("No training history available")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Plot accuracy
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        
        # Plot loss
        ax2.plot(self.history.history['loss'], label='Training Loss')
        ax2.plot(self.history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        
        plt.tight_layout()
        plt.show()
