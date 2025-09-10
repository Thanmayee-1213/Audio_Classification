import librosa
import numpy as np
import pandas as pd
from pathlib import Path

class AudioFeatureExtractor:
    def __init__(self, n_mfcc=40, sample_rate=22050):
        self.n_mfcc = n_mfcc
        self.sample_rate = sample_rate
    
    def extract_features(self, audio_path):
        """Extract MFCC features from audio file"""
        try:
            # Load audio file
            audio, sr = librosa.load(audio_path, sr=self.sample_rate, res_type='kaiser_fast')
            
            # Extract MFCC features
            mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=self.n_mfcc)
            
            # Take mean across time axis
            mfccs_mean = np.mean(mfccs.T, axis=0)
            
            return mfccs_mean
        
        except Exception as e:
            print(f"Error processing {audio_path}: {e}")
            return None
    
    def process_dataset(self, data_dir, metadata_file):
        """Process entire dataset and extract features"""
        features = []
        labels = []
        
        # Load metadata
        metadata = pd.read_csv(metadata_file)
        
        for idx, row in metadata.iterrows():
            audio_path = Path(data_dir) / f"fold{row['fold']}" / row['slice_file_name']
            
            if audio_path.exists():
                feature = self.extract_features(audio_path)
                if feature is not None:
                    features.append(feature)
                    labels.append(row['class'])
        
        return np.array(features), np.array(labels)
