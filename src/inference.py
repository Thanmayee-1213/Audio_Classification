import numpy as np
import librosa
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder

class AudioClassifier:
    def __init__(self, model_path, classes=None):
        self.model = load_model(model_path)
        self.label_encoder = LabelEncoder()
        
        # Default UrbanSound8K classes
        if classes is None:
            classes = [
                'air_conditioner', 'car_horn', 'children_playing', 
                'dog_bark', 'drilling', 'engine_idling', 
                'gun_shot', 'jackhammer', 'siren', 'street_music'
            ]
        
        self.label_encoder.classes_ = np.array(classes)
    
    def extract_features(self, audio_path, n_mfcc=40, sr=22050):
        """Extract MFCC features from audio file"""
        try:
            audio, sample_rate = librosa.load(audio_path, sr=sr, res_type='kaiser_fast')
            mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=n_mfcc)
            mfccs_mean = np.mean(mfccs.T, axis=0)
            return mfccs_mean.reshape(1, -1)
        except Exception as e:
            print(f"Error processing audio: {e}")
            return None
    
    def predict(self, audio_path, return_probabilities=False):
        """Predict class for audio file"""
        features = self.extract_features(audio_path)
        
        if features is None:
            return None
        
        # Make prediction
        predictions = self.model.predict(features)
        predicted_class_idx = np.argmax(predictions, axis=-1)
        
        # Convert to class name
        predicted_class = self.label_encoder.inverse_transform(predicted_class_idx)[0]
        
        if return_probabilities:
            return {
                'class': predicted_class,
                'confidence': float(np.max(predictions)),
                'probabilities': {
                    class_name: float(prob) 
                    for class_name, prob in zip(self.label_encoder.classes_, predictions[0])
                }
            }
        
        return predicted_class
    
    def predict_batch(self, audio_paths):
        """Predict classes for multiple audio files"""
        results = []
        for audio_path in audio_paths:
            result = self.predict(audio_path, return_probabilities=True)
            results.append(result)
        return results
