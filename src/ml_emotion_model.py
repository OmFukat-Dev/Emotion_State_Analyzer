import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pickle
import os
from typing import Dict, List, Tuple, Optional
import re
import warnings
warnings.filterwarnings('ignore')

class MLEmotionModel:
    """
    Machine Learning based emotion detection using TF-IDF + classifiers
    """
    
    def __init__(self, model_dir: str = "data/ml_models"):
        self.model_dir = model_dir
        self.emotions = ['happy', 'sad', 'angry', 'fear', 'surprise', 'disgust', 'neutral']
        
        # Create model directory if it doesn't exist
        os.makedirs(model_dir, exist_ok=True)
        
        # Initialize TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 3),  # Include unigrams, bigrams, trigrams
            stop_words='english',
            lowercase=True,
            min_df=2,
            max_df=0.8,
            sublinear_tf=True
        )
        
        # Initialize classifiers
        self.classifiers = {
            'naive_bayes': MultinomialNB(alpha=0.1),
            'logistic_regression': LogisticRegression(
                C=1.0,
                max_iter=1000,
                random_state=42,
                solver='lbfgs'
            ),
            'random_forest': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                min_samples_split=5,
                min_samples_leaf=2
            ),
            'svm': SVC(
                C=1.0,
                kernel='rbf',
                gamma='scale',
                probability=True,
                random_state=42
            )
        }
        
        # Best classifier (will be set after training)
        self.best_classifier = None
        self.best_classifier_name = None
        self.is_trained = False
    
    def create_training_data(self) -> Tuple[List[str], List[str]]:
        """
        Create synthetic training data for emotion detection
        """
        training_data = []
        labels = []
        
        # Happy examples
        happy_texts = [
            "I am so happy today!", "This is wonderful news!", "I feel great!",
            "What a beautiful day!", "I'm excited about this!", "Life is good!",
            "I love this!", "This makes me smile!", "Feeling joyful!", "Amazing!",
            "I'm thrilled!", "This is fantastic!", "So pleased!", "Wonderful!",
            "I'm ecstatic!", "This is perfect!", "Feeling blessed!", "Great news!",
            "I'm delighted!", "This makes me happy!", "Feeling cheerful!",
            "I'm overjoyed!", "This is marvelous!", "Feeling euphoric!", "Excellent!"
        ]
        training_data.extend(happy_texts)
        labels.extend(['happy'] * len(happy_texts))
        
        # Sad examples
        sad_texts = [
            "I feel so sad today.", "This is depressing.", "I'm heartbroken.",
            "Feeling down.", "This makes me cry.", "I'm miserable.",
            "This is terrible.", "Feeling gloomy.", "I'm devastated.", "So sad.",
            "This breaks my heart.", "Feeling sorrowful.", "I'm grieving.",
            "This is awful.", "Feeling melancholy.", "I'm dejected.",
            "This is dismal.", "Feeling forlorn.", "I'm crestfallen.", "So unhappy.",
            "This is bleak.", "Feeling woeful.", "I'm despondent.", "This is tragic."
        ]
        training_data.extend(sad_texts)
        labels.extend(['sad'] * len(sad_texts))
        
        # Angry examples
        angry_texts = [
            "I'm so angry!", "This makes me furious!", "I'm enraged!",
            "This is infuriating!", "I'm mad!", "This is unacceptable!",
            "I'm irritated!", "This is outrageous!", "I'm livid!",
            "This makes me furious!", "I'm incensed!", "This is frustrating!",
            "I'm annoyed!", "This is aggravating!", "I'm resentful!",
            "This is offensive!", "I'm indignant!", "This is provoking!",
            "I'm bitter!", "This is maddening!", "I'm exasperated!", "This is enraging!"
        ]
        training_data.extend(angry_texts)
        labels.extend(['angry'] * len(angry_texts))
        
        # Fear examples
        fear_texts = [
            "I'm scared.", "This is terrifying!", "I'm frightened.",
            "This is alarming!", "I'm afraid.", "This is scary!", "I'm terrified!",
            "This is horrifying!", "I'm worried.", "This is concerning!", "I'm anxious.",
            "This is unsettling!", "I'm nervous.", "This is disturbing!", "I'm panicked!",
            "This is dreadful!", "I'm apprehensive!", "This is shocking!", "I'm fearful.",
            "This is intimidating!", "I'm timid!", "This is menacing!", "I'm hesitant!"
        ]
        training_data.extend(fear_texts)
        labels.extend(['fear'] * len(fear_texts))
        
        # Surprise examples
        surprise_texts = [
            "I'm surprised!", "This is amazing!", "I'm shocked!", "Wow!",
            "This is incredible!", "I'm astonished!", "This is unbelievable!",
            "I'm amazed!", "This is stunning!", "I'm flabbergasted!", "Whoa!",
            "This is unexpected!", "I'm bewildered!", "This is remarkable!",
            "I'm stunned!", "This is astonishing!", "I'm perplexed!", "Goodness!",
            "This is surprising!", "I'm startled!", "This is sudden!", "I'm amazed!"
        ]
        training_data.extend(surprise_texts)
        labels.extend(['surprise'] * len(surprise_texts))
        
        # Disgust examples
        disgust_texts = [
            "This is disgusting!", "I'm revolted!", "This is gross!", "I'm sickened.",
            "This is vile!", "I'm repulsed!", "This is nauseating!", "I'm appalled.",
            "This is awful!", "I'm horrified!", "This is repulsive!", "I'm disgusted.",
            "This is nasty!", "I'm sick!", "This is filthy!", "I'm nauseated.",
            "This is abhorrent!", "I'm loathsome!", "This is detestable!", "I'm revolted.",
            "This is offensive!", "I'm offended!", "This is inappropriate!", "I'm grossed out."
        ]
        training_data.extend(disgust_texts)
        labels.extend(['disgust'] * len(disgust_texts))
        
        # Neutral examples
        neutral_texts = [
            "I'm okay.", "This is fine.", "I feel normal.", "This is standard.",
            "I'm alright.", "This is typical.", "I feel calm.", "This is regular.",
            "I'm good.", "This is normal.", "I feel balanced.", "This is usual.",
            "I'm fine.", "This is common.", "I feel steady.", "This is ordinary.",
            "I'm well.", "This is average.", "I feel peaceful.", "This is moderate.",
            "I'm stable.", "This is consistent.", "I feel tranquil.", "This is acceptable."
        ]
        training_data.extend(neutral_texts)
        labels.extend(['neutral'] * len(neutral_texts))
        
        return training_data, labels
    
    def train(self, X: Optional[List[str]] = None, y: Optional[List[str]] = None) -> Dict[str, float]:
        """
        Train the ML models
        """
        if X is None or y is None:
            X, y = self.create_training_data()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Transform text to TF-IDF features
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        X_test_tfidf = self.vectorizer.transform(X_test)
        
        # Train and evaluate each classifier
        results = {}
        best_score = 0
        best_model = None
        best_name = None
        
        for name, classifier in self.classifiers.items():
            print(f"Training {name}...")
            
            # Train classifier
            classifier.fit(X_train_tfidf, y_train)
            
            # Predict on test set
            y_pred = classifier.predict(X_test_tfidf)
            
            # Calculate accuracy
            accuracy = accuracy_score(y_test, y_pred)
            results[name] = accuracy
            
            # Cross-validation score
            cv_scores = cross_val_score(classifier, X_train_tfidf, y_train, cv=5)
            cv_mean = cv_scores.mean()
            
            print(f"{name} - Test Accuracy: {accuracy:.3f}, CV Score: {cv_mean:.3f}")
            
            # Update best model
            if cv_mean > best_score:
                best_score = cv_mean
                best_model = classifier
                best_name = name
        
        # Set best classifier
        self.best_classifier = best_model
        self.best_classifier_name = best_name
        self.is_trained = True
        
        # Save the best model
        self.save_model()
        
        print(f"\nBest classifier: {best_name} with CV score: {best_score:.3f}")
        
        return results
    
    def predict(self, text: str) -> Dict[str, float]:
        """
        Predict emotion probabilities for given text
        """
        if not self.is_trained:
            raise ValueError("Model is not trained. Call train() first.")
        
        # Transform text to TF-IDF
        text_tfidf = self.vectorizer.transform([text])
        
        # Get probability predictions
        probabilities = self.best_classifier.predict_proba(text_tfidf)[0]
        
        # Create emotion probability dictionary
        emotion_probs = {}
        for i, emotion in enumerate(self.emotions):
            emotion_probs[emotion] = float(probabilities[i])
        
        return emotion_probs
    
    def save_model(self):
        """
        Save the trained model and vectorizer
        """
        if not self.is_trained:
            return
        
        # Save vectorizer
        vectorizer_path = os.path.join(self.model_dir, 'tfidf_vectorizer.pkl')
        with open(vectorizer_path, 'wb') as f:
            pickle.dump(self.vectorizer, f)
        
        # Save best classifier
        model_path = os.path.join(self.model_dir, f'{self.best_classifier_name}_classifier.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(self.best_classifier, f)
        
        # Save metadata
        metadata = {
            'best_classifier_name': self.best_classifier_name,
            'emotions': self.emotions,
            'is_trained': self.is_trained
        }
        metadata_path = os.path.join(self.model_dir, 'metadata.pkl')
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata, f)
        
        print(f"Model saved to {self.model_dir}")
    
    def load_model(self) -> bool:
        """
        Load the trained model and vectorizer
        """
        try:
            # Load metadata
            metadata_path = os.path.join(self.model_dir, 'metadata.pkl')
            with open(metadata_path, 'rb') as f:
                metadata = pickle.load(f)
            
            # Load vectorizer
            vectorizer_path = os.path.join(self.model_dir, 'tfidf_vectorizer.pkl')
            with open(vectorizer_path, 'rb') as f:
                self.vectorizer = pickle.load(f)
            
            # Load classifier
            model_path = os.path.join(self.model_dir, f"{metadata['best_classifier_name']}_classifier.pkl")
            with open(model_path, 'rb') as f:
                self.best_classifier = pickle.load(f)
            
            self.best_classifier_name = metadata['best_classifier_name']
            self.emotions = metadata['emotions']
            self.is_trained = metadata['is_trained']
            
            print(f"Model loaded from {self.model_dir}")
            print(f"Best classifier: {self.best_classifier_name}")
            return True
            
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def get_feature_importance(self, text: str, top_n: int = 10) -> List[Tuple[str, float]]:
        """
        Get top features (words/n-grams) contributing to emotion prediction
        """
        if not self.is_trained:
            return []
        
        # Transform text
        text_tfidf = self.vectorizer.transform([text])
        
        # Get feature names and scores
        feature_names = self.vectorizer.get_feature_names_out()
        tfidf_scores = text_tfidf.toarray()[0]
        
        # Create list of (feature, score) pairs
        feature_scores = [(feature_names[i], tfidf_scores[i]) for i in range(len(feature_names))]
        
        # Sort by score and return top features
        feature_scores.sort(key=lambda x: x[1], reverse=True)
        
        return feature_scores[:top_n]

# Example usage and testing
if __name__ == "__main__":
    model = MLEmotionModel()
    
    # Train the model
    print("Training ML model...")
    results = model.train()
    print("Training results:", results)
    
    # Test predictions
    test_texts = [
        "I am so happy today!",
        "This is very sad.",
        "I'm angry about this!",
        "I'm scared of this.",
        "Wow, this is surprising!",
        "This is disgusting.",
        "I feel okay about this."
    ]
    
    print("\nTesting predictions:")
    for text in test_texts:
        probs = model.predict(text)
        predicted_emotion = max(probs, key=probs.get)
        confidence = probs[predicted_emotion]
        print(f"Text: {text}")
        print(f"Predicted: {predicted_emotion} ({confidence:.3f})")
        print(f"All scores: {probs}")
        print("-" * 50)
