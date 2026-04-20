import re
from typing import Dict, List, Tuple, Set
import numpy as np

class EmotionLexiconEngine:
    """
    Advanced emotion lexicon engine with weighted scoring
    """
    
    def __init__(self):
        # Comprehensive emotion lexicon with weights
        self.emotion_lexicon = {
            'happy': {
                'words': {
                    'happy': 2.0, 'joy': 3.0, 'joyful': 2.5, 'delighted': 2.8,
                    'pleased': 2.0, 'glad': 2.2, 'cheerful': 2.3, 'merry': 2.1,
                    'excited': 2.7, 'thrilled': 3.0, 'ecstatic': 3.2, 'euphoric': 3.5,
                    'content': 2.1, 'satisfied': 2.0, 'gratified': 2.4, 'elated': 2.9,
                    'blissful': 3.1, 'jubilant': 2.8, 'exultant': 3.0, 'gleeful': 2.6,
                    'radiant': 2.4, 'sunny': 2.2, 'bright': 1.8, 'positive': 1.9,
                    'optimistic': 2.1, 'hopeful': 2.0, 'upbeat': 2.3, 'lively': 2.2
                },
                'boosters': ['very', 'extremely', 'incredibly', 'absolutely', 'totally']
            },
            'sad': {
                'words': {
                    'sad': 2.0, 'depressed': 3.0, 'depressing': 2.8, 'melancholy': 2.7,
                    'sorrowful': 2.9, 'gloomy': 2.3, 'miserable': 2.8, 'unhappy': 2.5,
                    'downcast': 2.4, 'disheartened': 2.6, 'discouraged': 2.3, 'dejected': 2.7,
                    'despondent': 2.8, 'forlorn': 2.5, 'woeful': 2.4, 'dismal': 2.3,
                    'bleak': 2.2, 'somber': 2.1, 'grief': 2.9, 'grieving': 2.8,
                    'mournful': 2.7, 'tearful': 2.5, 'weeping': 2.6, 'crying': 2.4,
                    'heartbroken': 3.2, 'devastated': 3.0, 'crushed': 2.9, 'shattered': 2.8
                },
                'boosters': ['deeply', 'terribly', 'horribly', 'extremely', 'utterly']
            },
            'angry': {
                'words': {
                    'angry': 2.0, 'furious': 3.0, 'enraged': 3.2, 'irate': 2.8,
                    'livid': 2.9, 'incensed': 2.7, 'infuriated': 3.1, 'outraged': 2.8,
                    'mad': 2.3, 'annoyed': 2.1, 'irritated': 2.2, 'frustrated': 2.4,
                    'exasperated': 2.6, 'aggravated': 2.5, 'provoked': 2.3, 'resentful': 2.4,
                    'indignant': 2.5, 'wrathful': 2.9, 'vengeful': 2.7, 'hostile': 2.6,
                    'bitter': 2.3, 'resentment': 2.5, 'fuming': 2.8, 'seething': 2.9,
                    'rage': 2.8, 'raging': 2.7, 'angrily': 2.2, 'madly': 2.1
                },
                'boosters': ['very', 'extremely', 'incredibly', 'absolutely', 'terribly']
            },
            'fear': {
                'words': {
                    'scared': 2.0, 'afraid': 2.1, 'fearful': 2.3, 'terrified': 3.0,
                    'frightened': 2.8, 'alarmed': 2.4, 'anxious': 2.2, 'worried': 2.1,
                    'nervous': 2.0, 'apprehensive': 2.3, 'concerned': 1.8, 'uneasy': 2.0,
                    'panicked': 2.9, 'horrified': 3.1, 'shocked': 2.5, 'stunned': 2.4,
                    'dreadful': 2.7, 'dread': 2.6, 'fear': 2.2, 'phobia': 2.5,
                    'timid': 2.0, 'timidly': 2.1, 'hesitant': 1.9, 'reluctant': 1.8,
                    'suspicious': 2.0, 'doubtful': 1.7, 'uncertain': 1.6, 'insecure': 2.1
                },
                'boosters': ['very', 'extremely', 'terribly', 'incredibly', 'deeply']
            },
            'surprise': {
                'words': {
                    'surprised': 2.0, 'amazed': 2.5, 'astonished': 2.8, 'astounded': 3.0,
                    'shocked': 2.4, 'stunned': 2.3, 'flabbergasted': 3.2, 'bewildered': 2.6,
                    'confused': 2.1, 'perplexed': 2.2, 'puzzled': 2.0, 'baffled': 2.3,
                    'startled': 2.4, 'amazing': 2.3, 'incredible': 2.5, 'unbelievable': 2.6,
                    'unexpected': 2.2, 'sudden': 2.0, 'abrupt': 2.1, 'wow': 2.4,
                    'whoa': 2.3, 'gosh': 2.1, 'goodness': 2.0, 'heavens': 2.1
                },
                'boosters': ['very', 'extremely', 'incredibly', 'absolutely', 'totally']
            },
            'disgust': {
                'words': {
                    'disgusted': 2.0, 'disgusting': 2.5, 'revolted': 2.8, 'repulsed': 2.7,
                    'sickened': 2.6, 'nauseated': 2.9, 'appalled': 2.7, 'horrified': 2.8,
                    'gross': 2.2, 'nasty': 2.3, 'vile': 2.5, 'filthy': 2.4,
                    'repulsive': 2.6, 'abhorrent': 2.8, 'detestable': 2.7, 'loathsome': 2.9,
                    'sick': 2.1, 'ill': 2.0, 'queasy': 2.2, 'unsettled': 2.0,
                    'unpleasant': 2.1, 'offensive': 2.3, 'inappropriate': 2.0, 'wrong': 1.8
                },
                'boosters': ['very', 'extremely', 'terribly', 'incredibly', 'absolutely']
            },
            'neutral': {
                'words': {
                    'neutral': 2.0, 'calm': 1.8, 'peaceful': 1.9, 'serene': 2.0,
                    'composed': 1.9, 'tranquil': 2.1, 'balanced': 1.8, 'steady': 1.7,
                    'normal': 1.6, 'regular': 1.5, 'typical': 1.5, 'standard': 1.4,
                    'okay': 1.3, 'fine': 1.2, 'alright': 1.3, 'good': 1.4,
                    'well': 1.3, 'better': 1.4, 'stable': 1.6, 'consistent': 1.5
                },
                'boosters': ['fairly', 'quite', 'rather', 'reasonably', 'moderately']
            }
        }
        
        # Intensifiers and their multipliers
        self.intensifiers = {
            'very': 1.5, 'extremely': 2.0, 'incredibly': 2.2, 'absolutely': 2.5,
            'totally': 2.3, 'completely': 2.1, 'utterly': 2.4, 'really': 1.6,
            'so': 1.7, 'quite': 1.3, 'rather': 1.2, 'fairly': 1.1,
            'somewhat': 0.8, 'slightly': 0.7, 'barely': 0.6, 'hardly': 0.5
        }
        
        # Negation words that reverse emotion
        self.negations = {
            'not', 'no', 'never', 'none', 'nothing', 'nobody', 'nowhere',
            'neither', 'nor', 'cannot', "can't", "won't", "don't", "didn't",
            "doesn't", "isn't", "aren't", "wasn't", "weren't", "shouldn't",
            "couldn't", "wouldn't", "mustn't", "mightn't", "needn't", "shan't"
        }
        
        # Punctuation intensity multipliers
        self.punctuation_multipliers = {
            '!': 1.2, '!!': 1.5, '!!!': 2.0, '!!!!': 2.2, '!!!!!': 2.5,
            '?': 1.1, '??': 1.3, '???': 1.5, '????': 1.7, '?????': 2.0
        }
    
    def calculate_emotion_scores(self, text: str, features: Dict) -> Dict[str, float]:
        """
        Calculate emotion scores using lexicon approach
        """
        if not text:
            return {emotion: 0.0 for emotion in self.emotion_lexicon.keys()}
        
        scores = {emotion: 0.0 for emotion in self.emotion_lexicon.keys()}
        
        # Get tokens from features
        tokens = features.get('tokens', [])
        text_lower = text.lower()
        
        # Calculate base scores from emotion words
        for emotion, emotion_data in self.emotion_lexicon.items():
            emotion_score = 0.0
            found_words = []
            
            # Check each token against emotion lexicon
            for token in tokens:
                if token in emotion_data['words']:
                    word_score = emotion_data['words'][token]
                    emotion_score += word_score
                    found_words.append(token)
            
            # Apply intensifier multiplier
            intensifier_multiplier = 1.0
            for intensifier in features.get('intensifiers', []):
                if intensifier in self.intensifiers:
                    intensifier_multiplier = max(intensifier_multiplier, self.intensifiers[intensifier])
            
            # Apply negation
            if any(neg in text_lower for neg in self.negations):
                intensifier_multiplier *= -0.8  # Reverse and reduce
            
            # Apply punctuation intensity
            punctuation_multiplier = 1.0
            exclamation_count = features.get('exclamation_count', 0)
            question_count = features.get('question_count', 0)
            
            if exclamation_count > 0:
                exclamation_str = '!' * min(exclamation_count, 5)
                if exclamation_str in self.punctuation_multipliers:
                    punctuation_multiplier = max(punctuation_multiplier, self.punctuation_multipliers[exclamation_str])
            
            if question_count > 0:
                question_str = '?' * min(question_count, 5)
                if question_str in self.punctuation_multipliers:
                    punctuation_multiplier = max(punctuation_multiplier, self.punctuation_multipliers[question_str])
            
            # Apply caps multiplier
            caps_multiplier = 1.0 + (features.get('caps_count', 0) * 0.3)
            
            # Calculate final score
            final_score = emotion_score * intensifier_multiplier * punctuation_multiplier * caps_multiplier
            scores[emotion] = max(0, final_score)  # Ensure non-negative
        
        # Normalize scores
        total_score = sum(scores.values())
        if total_score > 0:
            scores = {emotion: score / total_score for emotion, score in scores.items()}
        else:
            # If no emotion words found, assign neutral
            scores['neutral'] = 1.0
        
        return scores
    
    def get_detected_words(self, text: str, features: Dict) -> Dict[str, List[str]]:
        """
        Get detected emotion words for explainability
        """
        detected_words = {emotion: [] for emotion in self.emotion_lexicon.keys()}
        tokens = features.get('tokens', [])
        
        for token in tokens:
            for emotion, emotion_data in self.emotion_lexicon.items():
                if token in emotion_data['words']:
                    detected_words[emotion].append(token)
        
        return detected_words
    
    def get_intensity_indicators(self, features: Dict) -> List[str]:
        """
        Get intensity indicators for explainability
        """
        indicators = []
        
        if features.get('exclamation_count', 0) > 0:
            indicators.append(f"High punctuation intensity ({features['exclamation_count']} exclamation marks)")
        
        if features.get('caps_count', 0) > 0:
            indicators.append(f"Capitalized words detected ({features['caps_count']} words)")
        
        if features.get('intensifiers'):
            indicators.append(f"Intensifiers found: {', '.join(features['intensifiers'])}")
        
        if features.get('negations'):
            indicators.append(f"Negations detected: {', '.join(features['negations'])}")
        
        return indicators

# Example usage and testing
if __name__ == "__main__":
    lexicon = EmotionLexiconEngine()
    
    test_texts = [
        "I am SO HAPPY today!!!",
        "I feel very sad and depressed...",
        "Why are you so angry?!",
        "This is absolutely amazing!",
        "I'm not sure about this."
    ]
    
    for text in test_texts:
        print(f"Text: {text}")
        scores = lexicon.calculate_emotion_scores(text, {'tokens': text.lower().split()})
        print(f"Scores: {scores}")
        detected = lexicon.get_detected_words(text, {'tokens': text.lower().split()})
        print(f"Detected words: {detected}")
        print("-" * 50)
