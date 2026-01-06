"""
Perfect Disaster Tweet Classification Model
Combines traditional ML models with ANN for optimal performance
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import xgboost as xgb
import lightgbm as lgb
try:
    from catboost import CatBoostClassifier
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
import re
import string
import warnings
warnings.filterwarnings('ignore')

# Neural Network imports
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import LabelEncoder

class DisasterTweetMLPipeline:
    def __init__(self):
        self.models = {}
        self.results = {}
        self.vectorizer = None
        self.scaler = StandardScaler()
        self.best_model = None
        self.ensemble_model = None
        
    def clean_text(self, text):
        """Clean and preprocess text data"""
        if pd.isna(text):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove user mentions and hashtags
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def load_and_preprocess_data(self):
        """Load and preprocess the disaster tweet data"""
        print("🔄 Loading and preprocessing data...")
        
        # Load data
        train_df = pd.read_csv('train.csv')
        test_df = pd.read_csv('test.csv')
        
        print(f"Training data shape: {train_df.shape}")
        print(f"Test data shape: {test_df.shape}")
        print(f"Target distribution:\n{train_df['target'].value_counts()}")
        
        # Clean text data
        train_df['cleaned_text'] = train_df['text'].apply(self.clean_text)
        test_df['cleaned_text'] = test_df['text'].apply(self.clean_text)
        
        # Handle missing values in keyword and location
        train_df['keyword'] = train_df['keyword'].fillna('')
        train_df['location'] = train_df['location'].fillna('')
        test_df['keyword'] = test_df['keyword'].fillna('')
        test_df['location'] = test_df['location'].fillna('')
        
        # Combine text features
        train_df['combined_text'] = (train_df['keyword'] + ' ' + 
                                   train_df['location'] + ' ' + 
                                   train_df['cleaned_text'])
        test_df['combined_text'] = (test_df['keyword'] + ' ' + 
                                  test_df['location'] + ' ' + 
                                  test_df['cleaned_text'])
        
        # TF-IDF Vectorization
        self.vectorizer = TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            stop_words='english',
            min_df=2,
            max_df=0.95
        )
        
        X_train_tfidf = self.vectorizer.fit_transform(train_df['combined_text'])
        X_test_tfidf = self.vectorizer.transform(test_df['combined_text'])
        
        # Convert to dense arrays for neural networks
        X_train_dense = X_train_tfidf.toarray()
        X_test_dense = X_test_tfidf.toarray()
        
        # Scale features for neural networks
        X_train_scaled = self.scaler.fit_transform(X_train_dense)
        X_test_scaled = self.scaler.transform(X_test_dense)
        
        y_train = train_df['target'].values
        test_ids = test_df['id'].values
        
        return X_train_tfidf, X_train_scaled, y_train, X_test_tfidf, X_test_scaled, test_ids
    
    def setup_traditional_models(self):
        """Setup traditional ML models"""
        print("🔧 Setting up traditional ML models...")
        
        models = {
            'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000),
            'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42),
            'GradientBoosting': GradientBoostingClassifier(random_state=42),
            'XGBoost': xgb.XGBClassifier(random_state=42, eval_metric='logloss'),
            'LightGBM': lgb.LGBMClassifier(random_state=42, verbose=-1),
            'SVM': SVC(probability=True, random_state=42),
            'NaiveBayes': MultinomialNB()
        }
        
        # Note: CatBoost temporarily disabled due to sklearn compatibility issues
        # if CATBOOST_AVAILABLE:
        #     models['CatBoost'] = CatBoostClassifier(random_state=42, verbose=False)
        
        self.models = models
    
    def create_neural_networks(self, input_dim):
        """Create different neural network architectures"""
        print("🧠 Creating neural network models...")
        
        # Simple ANN
        simple_ann = Sequential([
            Dense(256, activation='relu', input_shape=(input_dim,)),
            Dropout(0.3),
            Dense(128, activation='relu'),
            Dropout(0.3),
            Dense(64, activation='relu'),
            Dropout(0.2),
            Dense(32, activation='relu'),
            Dense(1, activation='sigmoid')
        ])
        
        simple_ann.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        # Advanced ANN
        advanced_ann = Sequential([
            Dense(512, activation='relu', input_shape=(input_dim,)),
            BatchNormalization(),
            Dropout(0.4),
            Dense(256, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            Dense(128, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            Dense(64, activation='relu'),
            Dropout(0.2),
            Dense(32, activation='relu'),
            Dropout(0.1),
            Dense(1, activation='sigmoid')
        ])
        
        advanced_ann.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        # Deep ANN
        deep_ann = Sequential([
            Dense(1024, activation='relu', input_shape=(input_dim,)),
            BatchNormalization(),
            Dropout(0.5),
            Dense(512, activation='relu'),
            BatchNormalization(),
            Dropout(0.4),
            Dense(256, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            Dense(128, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            Dense(64, activation='relu'),
            Dropout(0.2),
            Dense(32, activation='relu'),
            Dropout(0.1),
            Dense(16, activation='relu'),
            Dense(1, activation='sigmoid')
        ])
        
        deep_ann.compile(
            optimizer=Adam(learning_rate=0.0005),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return {
            'Simple_ANN': simple_ann,
            'Advanced_ANN': advanced_ann,
            'Deep_ANN': deep_ann
        }
    
    def train_traditional_models(self, X_train, y_train):
        """Train traditional ML models with cross-validation"""
        print("🚀 Training traditional ML models...")
        
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        for name, model in self.models.items():
            print(f"Training {name}...")
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
            
            # Fit on full training data
            model.fit(X_train, y_train)
            
            self.results[name] = {
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'model': model
            }
            
            print(f"{name} - CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    def train_neural_networks(self, X_train, y_train, X_val, y_val):
        """Train neural network models"""
        print("🧠 Training neural network models...")
        
        ann_models = self.create_neural_networks(X_train.shape[1])
        
        callbacks = [
            EarlyStopping(monitor='val_accuracy', patience=20, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=1e-7)
        ]
        
        for name, model in ann_models.items():
            print(f"Training {name}...")
            
            history = model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=100,
                batch_size=32,
                callbacks=callbacks,
                verbose=0
            )
            
            # Evaluate on validation set
            val_loss, val_accuracy = model.evaluate(X_val, y_val, verbose=0)
            
            self.results[name] = {
                'cv_mean': val_accuracy,
                'cv_std': 0.0,  # Single validation score
                'model': model,
                'history': history
            }
            
            print(f"{name} - Validation Accuracy: {val_accuracy:.4f}")
    
    def create_ensemble_model(self, X_train, y_train):
        """Create ensemble model from best performers"""
        print("🎯 Creating ensemble model...")
        
        # Select top 3 traditional models
        traditional_results = {k: v for k, v in self.results.items() 
                             if not k.endswith('_ANN')}
        
        top_models = sorted(traditional_results.items(), 
                          key=lambda x: x[1]['cv_mean'], reverse=True)[:3]
        
        ensemble_models = [(name, results['model']) for name, results in top_models]
        
        self.ensemble_model = VotingClassifier(
            estimators=ensemble_models,
            voting='soft'
        )
        
        self.ensemble_model.fit(X_train, y_train)
        
        # Evaluate ensemble
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        ensemble_scores = cross_val_score(self.ensemble_model, X_train, y_train, 
                                        cv=cv, scoring='accuracy')
        
        self.results['Ensemble'] = {
            'cv_mean': ensemble_scores.mean(),
            'cv_std': ensemble_scores.std(),
            'model': self.ensemble_model
        }
        
        print(f"Ensemble - CV Accuracy: {ensemble_scores.mean():.4f} (+/- {ensemble_scores.std() * 2:.4f})")
    
    def generate_predictions(self, X_test_sparse, X_test_dense, test_ids):
        """Generate predictions for all models"""
        print("🎯 Generating predictions...")
        
        predictions = {}
        
        # Traditional model predictions
        for name, result in self.results.items():
            if not name.endswith('_ANN') and name != 'Ensemble':
                model = result['model']
                pred = model.predict(X_test_sparse)
                predictions[name] = pred
                
                # Save individual predictions
                pred_df = pd.DataFrame({
                    'id': test_ids,
                    'target': pred
                })
                pred_df.to_csv(f'{name.lower()}_predictions.csv', index=False)
        
        # Neural network predictions
        for name, result in self.results.items():
            if name.endswith('_ANN'):
                model = result['model']
                pred_proba = model.predict(X_test_dense, verbose=0)
                pred = (pred_proba > 0.5).astype(int).flatten()
                predictions[name] = pred
                
                # Save individual predictions
                pred_df = pd.DataFrame({
                    'id': test_ids,
                    'target': pred
                })
                pred_df.to_csv(f'{name.lower()}_predictions.csv', index=False)
        
        # Ensemble predictions
        if self.ensemble_model:
            ensemble_pred = self.ensemble_model.predict(X_test_sparse)
            predictions['Ensemble'] = ensemble_pred
            
            pred_df = pd.DataFrame({
                'id': test_ids,
                'target': ensemble_pred
            })
            pred_df.to_csv('ensemble_predictions.csv', index=False)
        
        # Create final ensemble of all models
        all_predictions = np.array(list(predictions.values()))
        final_ensemble = np.round(np.mean(all_predictions, axis=0)).astype(int)
        
        final_df = pd.DataFrame({
            'id': test_ids,
            'target': final_ensemble
        })
        final_df.to_csv('perfect_disaster_predictions.csv', index=False)
        
        return predictions, final_ensemble
    
    def create_results_summary(self):
        """Create comprehensive results summary"""
        print("📊 Creating results summary...")
        
        results_data = []
        for name, result in self.results.items():
            results_data.append({
                'Model': name,
                'CV_Accuracy': result['cv_mean'],
                'CV_Std': result['cv_std'],
                'Model_Type': 'Neural Network' if name.endswith('_ANN') else 
                            'Ensemble' if name == 'Ensemble' else 'Traditional ML'
            })
        
        results_df = pd.DataFrame(results_data)
        results_df = results_df.sort_values('CV_Accuracy', ascending=False)
        results_df.to_csv('perfect_model_results.csv', index=False)
        
        print("\n" + "="*60)
        print("🏆 FINAL MODEL PERFORMANCE RANKING")
        print("="*60)
        
        for idx, row in results_df.iterrows():
            print(f"{idx+1:2d}. {row['Model']:20s} - {row['CV_Accuracy']:.4f} (+/- {row['CV_Std']:.4f})")
        
        print("="*60)
        
        return results_df
    
    def run_complete_pipeline(self):
        """Run the complete ML pipeline"""
        print("🚀 Starting Perfect Disaster Tweet Classification Pipeline")
        print("="*60)
        
        # Load and preprocess data
        X_train_sparse, X_train_dense, y_train, X_test_sparse, X_test_dense, test_ids = self.load_and_preprocess_data()
        
        # Split for neural network validation
        X_train_nn, X_val_nn, y_train_nn, y_val_nn = train_test_split(
            X_train_dense, y_train, test_size=0.2, random_state=42, stratify=y_train
        )
        
        # Setup and train traditional models
        self.setup_traditional_models()
        self.train_traditional_models(X_train_sparse, y_train)
        
        # Train neural networks
        self.train_neural_networks(X_train_nn, y_train_nn, X_val_nn, y_val_nn)
        
        # Create ensemble
        self.create_ensemble_model(X_train_sparse, y_train)
        
        # Generate predictions
        predictions, final_ensemble = self.generate_predictions(
            X_test_sparse, X_test_dense, test_ids
        )
        
        # Create results summary
        results_df = self.create_results_summary()
        
        print(f"\n🎉 Pipeline Complete!")
        print(f"📁 Generated {len(predictions) + 2} prediction files")
        print(f"🏆 Best Model: {results_df.iloc[0]['Model']} ({results_df.iloc[0]['CV_Accuracy']:.4f})")
        print(f"📊 Results saved to: perfect_model_results.csv")
        print(f"🎯 Final predictions: perfect_disaster_predictions.csv")
        
        return results_df

def main():
    """Main execution function"""
    pipeline = DisasterTweetMLPipeline()
    results = pipeline.run_complete_pipeline()
    return results

if __name__ == "__main__":
    results = main()