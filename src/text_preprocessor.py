import re
import string
from typing import List, Dict, Tuple
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import warnings
warnings.filterwarnings('ignore')

class TextPreprocessor:
    """
    Advanced text preprocessing for emotion analysis
    """
    
    def __init__(self):
        # Download NLTK data if needed
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)
        
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords', quiet=True)
        
        self.stop_words = set(stopwords.words('english'))
        
        # Emotion-specific stop words to preserve
        self.emotion_stopwords = {
            'not', 'no', 'never', 'none', 'nothing', 'nobody', 
            'nowhere', 'neither', 'nor', 'cannot', "can't", 
            "won't", "don't", "didn't", "doesn't", "isn't", 
            "aren't", "wasn't", "weren't", "shouldn't", 
            "couldn't", "wouldn't", "mustn't", "mightn't", 
            "needn't", "shan't"
        }
        
        # Remove emotion stopwords from stop_words
        self.stop_words = self.stop_words - self.emotion_stopwords
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text
        """
        if not text or not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words
        """
        if not text:
            return []
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Filter tokens
        filtered_tokens = []
        for token in tokens:
            # Keep if it's alphabetic or contains emotion-relevant characters
            if (token.isalpha() or 
                re.match(r'^[a-zA-Z]+[!?]+$', token) or  # words with punctuation
                token in self.emotion_stopwords):  # keep emotion stopwords
                filtered_tokens.append(token)
        
        return filtered_tokens
    
    def remove_noise(self, tokens: List[str]) -> List[str]:
        """
        Remove noise and normalize tokens
        """
        cleaned_tokens = []
        
        for token in tokens:
            # Remove punctuation from tokens (except for emotion-relevant ones)
            clean_token = token
            if not re.match(r'^[a-zA-Z]+[!?]+$', token):
                clean_token = re.sub(r'[^\w\s]', '', token)
            
            # Skip if empty after cleaning
            if not clean_token:
                continue
            
            # Skip single character tokens (except 'i')
            if len(clean_token) == 1 and clean_token not in ['i', 'a']:
                continue
            
            # Skip if it's a stopword (except emotion stopwords)
            if clean_token in self.stop_words:
                continue
            
            cleaned_tokens.append(clean_token)
        
        return cleaned_tokens
    
    def extract_features(self, text: str) -> Dict[str, any]:
        """
        Extract linguistic features for emotion analysis
        """
        if not text:
            return {
                'cleaned_text': '',
                'tokens': [],
                'length': 0,
                'exclamation_count': 0,
                'question_count': 0,
                'caps_count': 0,
                'intensifiers': [],
                'negations': []
            }
        
        # Count exclamation marks
        exclamation_count = text.count('!')
        
        # Count question marks
        question_count = text.count('?')
        
        # Count uppercase words
        caps_words = re.findall(r'\b[A-Z]{2,}\b', text)
        caps_count = len(caps_words)
        
        # Find intensifiers
        intensifiers = ['very', 'extremely', 'really', 'so', 'absolutely', 
                       'totally', 'completely', 'utterly', 'quite', 'rather',
                       'highly', 'deeply', 'strongly', 'seriously', 'incredibly']
        found_intensifiers = []
        for intensifier in intensifiers:
            if re.search(r'\b' + re.escape(intensifier) + r'\b', text, re.IGNORECASE):
                found_intensifiers.append(intensifier)
        
        # Find negations
        negations = ['not', 'no', 'never', 'none', 'nothing', 'nobody', 
                    'nowhere', 'neither', 'nor', 'cannot']
        found_negations = []
        for negation in negations:
            if re.search(r'\b' + re.escape(negation) + r'\b', text, re.IGNORECASE):
                found_negations.append(negation)
        
        return {
            'cleaned_text': self.clean_text(text),
            'tokens': self.remove_noise(self.tokenize(self.clean_text(text))),
            'length': len(text),
            'exclamation_count': exclamation_count,
            'question_count': question_count,
            'caps_count': caps_count,
            'intensifiers': found_intensifiers,
            'negations': found_negations
        }
    
    def preprocess(self, text: str) -> Dict[str, any]:
        """
        Complete preprocessing pipeline
        """
        features = self.extract_features(text)
        
        # Add additional features
        features['token_count'] = len(features['tokens'])
        features['avg_word_length'] = sum(len(token) for token in features['tokens']) / max(len(features['tokens']), 1)
        
        # Calculate intensity score
        intensity_score = 0
        intensity_score += features['exclamation_count'] * 0.2
        intensity_score += features['caps_count'] * 0.3
        intensity_score += len(features['intensifiers']) * 0.4
        features['intensity_score'] = min(intensity_score, 1.0)  # Cap at 1.0
        
        return features

# Example usage and testing
if __name__ == "__main__":
    preprocessor = TextPreprocessor()
    
    test_texts = [
        "I am SO HAPPY today!!!",
        "I feel very sad and depressed...",
        "Why are you so angry?!",
        "This is absolutely amazing!",
        "I'm not sure about this."
    ]
    
    for text in test_texts:
        print(f"Original: {text}")
        features = preprocessor.preprocess(text)
        print(f"Cleaned: {features['cleaned_text']}")
        print(f"Tokens: {features['tokens']}")
        print(f"Features: {features}")
        print("-" * 50)
