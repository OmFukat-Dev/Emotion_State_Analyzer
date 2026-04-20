import numpy as np
from typing import Dict, List, Tuple, Optional
import json
import os
from text_preprocessor import TextPreprocessor
from emotion_lexicon import EmotionLexiconEngine
from ml_emotion_model import MLEmotionModel

class HybridEmotionAnalyzer:
    """
    Hybrid emotion analyzer combining lexicon and ML approaches
    """
    
    def __init__(self, model_dir: str = "data/emotion_models"):
        self.model_dir = model_dir
        self.emotions = ['happy', 'sad', 'angry', 'fear', 'surprise', 'disgust', 'neutral']
        
        # Initialize components
        self.preprocessor = TextPreprocessor()
        self.lexicon_engine = EmotionLexiconEngine()
        self.ml_model = MLEmotionModel(model_dir)
        
        # Hybrid weights (can be tuned)
        self.lexicon_weight = 0.4
        self.ml_weight = 0.6
        
        # Confidence thresholds
        self.high_confidence_threshold = 0.7
        self.medium_confidence_threshold = 0.5
        self.low_confidence_threshold = 0.3
        
        # Try to load existing ML model
        if not self.ml_model.load_model():
            print("No pre-trained ML model found. Training new model...")
            self.ml_model.train()
    
    def analyze_text(self, text: str) -> Dict:
        """
        Analyze text emotion using hybrid approach
        """
        if not text or not isinstance(text, str):
            return self._create_empty_result()
        
        # Preprocess text
        features = self.preprocessor.preprocess(text)
        
        # Get lexicon scores
        lexicon_scores = self.lexicon_engine.calculate_emotion_scores(text, features)
        
        # Get ML scores
        try:
            ml_scores = self.ml_model.predict(text)
        except Exception as e:
            print(f"ML model prediction failed: {e}")
            ml_scores = {emotion: 1.0/len(self.emotions) for emotion in self.emotions}
        
        # Combine scores using hybrid approach
        hybrid_scores = self._combine_scores(lexicon_scores, ml_scores)
        
        # Get top emotion and confidence
        top_emotion = max(hybrid_scores, key=hybrid_scores.get)
        confidence = hybrid_scores[top_emotion]
        
        # Create explanation
        explanation = self._create_explanation(text, features, lexicon_scores, ml_scores, hybrid_scores)
        
        # Create result
        result = {
            'text': text,
            'emotion': top_emotion,
            'confidence': confidence,
            'scores': hybrid_scores,
            'lexicon_scores': lexicon_scores,
            'ml_scores': ml_scores,
            'explanation': explanation,
            'features': features,
            'confidence_level': self._get_confidence_level(confidence)
        }
        
        return result
    
    def _combine_scores(self, lexicon_scores: Dict[str, float], ml_scores: Dict[str, float]) -> Dict[str, float]:
        """
        Combine lexicon and ML scores using weighted average
        """
        combined_scores = {}
        
        for emotion in self.emotions:
            lexicon_score = lexicon_scores.get(emotion, 0.0)
            ml_score = ml_scores.get(emotion, 0.0)
            
            # Weighted combination
            combined_score = (self.lexicon_weight * lexicon_score + 
                            self.ml_weight * ml_score)
            combined_scores[emotion] = combined_score
        
        # Normalize scores
        total_score = sum(combined_scores.values())
        if total_score > 0:
            combined_scores = {emotion: score / total_score 
                             for emotion, score in combined_scores.items()}
        
        return combined_scores
    
    def _create_explanation(self, text: str, features: Dict, 
                          lexicon_scores: Dict[str, float], 
                          ml_scores: Dict[str, float], 
                          hybrid_scores: Dict[str, float]) -> List[str]:
        """
        Create explanation for the emotion prediction
        """
        explanation = []
        
        # Get detected emotion words
        detected_words = self.lexicon_engine.get_detected_words(text, features)
        
        # Add detected words for top emotion
        top_emotion = max(hybrid_scores, key=hybrid_scores.get)
        if detected_words[top_emotion]:
            explanation.append(f"Detected emotion words: {', '.join(detected_words[top_emotion])}")
        
        # Add intensity indicators
        intensity_indicators = self.lexicon_engine.get_intensity_indicators(features)
        explanation.extend(intensity_indicators)
        
        # Add ML model insights
        if features['tokens']:
            top_features = self.ml_model.get_feature_importance(text, top_n=5)
            if top_features:
                feature_words = [f[0] for f in top_features if f[1] > 0]
                if feature_words:
                    explanation.append(f"Key linguistic features: {', '.join(feature_words)}")
        
        # Add confidence explanation
        confidence = hybrid_scores[top_emotion]
        if confidence >= self.high_confidence_threshold:
            explanation.append(f"High confidence prediction ({confidence:.2f})")
        elif confidence >= self.medium_confidence_threshold:
            explanation.append(f"Medium confidence prediction ({confidence:.2f})")
        else:
            explanation.append(f"Low confidence prediction ({confidence:.2f}) - consider additional context")
        
        # Add scoring breakdown
        lexicon_contrib = lexicon_scores[top_emotion] * self.lexicon_weight
        ml_contrib = ml_scores[top_emotion] * self.ml_weight
        explanation.append(f"Lexicon contribution: {lexicon_contrib:.3f}, ML contribution: {ml_contrib:.3f}")
        
        return explanation
    
    def _get_confidence_level(self, confidence: float) -> str:
        """
        Get confidence level description
        """
        if confidence >= self.high_confidence_threshold:
            return "High"
        elif confidence >= self.medium_confidence_threshold:
            return "Medium"
        elif confidence >= self.low_confidence_threshold:
            return "Low"
        else:
            return "Very Low"
    
    def _create_empty_result(self) -> Dict:
        """
        Create empty result for invalid input
        """
        neutral_scores = {emotion: (1.0/len(self.emotions)) if emotion == 'neutral' else 0.0 
                         for emotion in self.emotions}
        
        return {
            'text': '',
            'emotion': 'neutral',
            'confidence': 0.0,
            'scores': neutral_scores,
            'lexicon_scores': neutral_scores,
            'ml_scores': neutral_scores,
            'explanation': ['No valid text provided'],
            'features': {},
            'confidence_level': 'Very Low'
        }
    
    def batch_analyze(self, texts: List[str]) -> List[Dict]:
        """
        Analyze multiple texts
        """
        results = []
        for text in texts:
            result = self.analyze_text(text)
            results.append(result)
        return results
    
    def get_emotion_statistics(self, texts: List[str]) -> Dict:
        """
        Get emotion statistics for a batch of texts
        """
        results = self.batch_analyze(texts)
        
        # Count emotions
        emotion_counts = {emotion: 0 for emotion in self.emotions}
        total_confidence = 0
        
        for result in results:
            emotion = result['emotion']
            confidence = result['confidence']
            emotion_counts[emotion] += 1
            total_confidence += confidence
        
        # Calculate percentages
        total_texts = len(texts)
        emotion_percentages = {emotion: (count / total_texts) * 100 
                             for emotion, count in emotion_counts.items()}
        
        # Average confidence
        avg_confidence = total_confidence / total_texts if total_texts > 0 else 0
        
        return {
            'total_texts': total_texts,
            'emotion_counts': emotion_counts,
            'emotion_percentages': emotion_percentages,
            'average_confidence': avg_confidence,
            'dominant_emotion': max(emotion_counts, key=emotion_counts.get)
        }
    
    def save_model(self):
        """
        Save the hybrid analyzer configuration
        """
        config = {
            'lexicon_weight': self.lexicon_weight,
            'ml_weight': self.ml_weight,
            'high_confidence_threshold': self.high_confidence_threshold,
            'medium_confidence_threshold': self.medium_confidence_threshold,
            'low_confidence_threshold': self.low_confidence_threshold,
            'emotions': self.emotions
        }
        
        config_path = os.path.join(self.model_dir, 'hybrid_config.json')
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"Hybrid analyzer configuration saved to {config_path}")
    
    def load_config(self) -> bool:
        """
        Load the hybrid analyzer configuration
        """
        try:
            config_path = os.path.join(self.model_dir, 'hybrid_config.json')
            with open(config_path, 'r') as f:
                config = json.load(f)
            
            self.lexicon_weight = config.get('lexicon_weight', 0.4)
            self.ml_weight = config.get('ml_weight', 0.6)
            self.high_confidence_threshold = config.get('high_confidence_threshold', 0.7)
            self.medium_confidence_threshold = config.get('medium_confidence_threshold', 0.5)
            self.low_confidence_threshold = config.get('low_confidence_threshold', 0.3)
            self.emotions = config.get('emotions', self.emotions)
            
            print(f"Configuration loaded from {config_path}")
            return True
            
        except Exception as e:
            print(f"Error loading configuration: {e}")
            return False

# Example usage and testing
if __name__ == "__main__":
    analyzer = HybridEmotionAnalyzer()
    
    # Test texts
    test_texts = [
        "I am SO HAPPY today!!!",
        "I feel very sad and depressed...",
        "Why are you so angry?!",
        "This is absolutely amazing!",
        "I'm not sure about this.",
        "I'm terrified of spiders!",
        "Wow, this is surprising!",
        "This is disgusting!",
        "I feel okay about this."
    ]
    
    print("Testing Hybrid Emotion Analyzer:")
    print("=" * 50)
    
    for text in test_texts:
        result = analyzer.analyze_text(text)
        print(f"Text: {text}")
        print(f"Emotion: {result['emotion']} ({result['confidence']:.3f})")
        print(f"Confidence Level: {result['confidence_level']}")
        print("Explanation:")
        for exp in result['explanation']:
            print(f"  - {exp}")
        print("-" * 50)
    
    # Batch analysis
    print("\nBatch Analysis:")
    stats = analyzer.get_emotion_statistics(test_texts)
    print(f"Total texts: {stats['total_texts']}")
    print(f"Dominant emotion: {stats['dominant_emotion']}")
    print(f"Average confidence: {stats['average_confidence']:.3f}")
    print("Emotion distribution:")
    for emotion, percentage in stats['emotion_percentages'].items():
        print(f"  {emotion}: {percentage:.1f}%")
