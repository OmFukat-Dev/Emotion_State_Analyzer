from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import sys
import traceback
from datetime import datetime
from typing import Dict, List, Any

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from hybrid_emotion_analyzer import HybridEmotionAnalyzer

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Initialize the emotion analyzer
analyzer = HybridEmotionAnalyzer()

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'service': 'Emotion Analyzer API'
    })

@app.route('/analyze', methods=['POST'])
def analyze_text():
    """
    Analyze emotion in text
    Request body:
    {
        "text": "I am so happy today!"
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({
                'error': 'Missing text field in request body',
                'status': 'error'
            }), 400
        
        text = data['text']
        
        if not isinstance(text, str):
            return jsonify({
                'error': 'Text field must be a string',
                'status': 'error'
            }), 400
        
        # Analyze text
        result = analyzer.analyze_text(text)
        
        # Format response
        response = {
            'status': 'success',
            'timestamp': datetime.now().isoformat(),
            'data': {
                'emotion': result['emotion'],
                'confidence': round(result['confidence'], 3),
                'confidence_level': result['confidence_level'],
                'scores': {k: round(v, 3) for k, v in result['scores'].items()},
                'explanation': result['explanation']
            }
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({
            'error': str(e),
            'status': 'error',
            'timestamp': datetime.now().isoformat()
        }), 500

@app.route('/batch_analyze', methods=['POST'])
def batch_analyze():
    """
    Analyze multiple texts
    Request body:
    {
        "texts": ["I am happy", "I am sad", "I am angry"]
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'texts' not in data:
            return jsonify({
                'error': 'Missing texts field in request body',
                'status': 'error'
            }), 400
        
        texts = data['texts']
        
        if not isinstance(texts, list):
            return jsonify({
                'error': 'Texts field must be a list',
                'status': 'error'
            }), 400
        
        # Validate each text
        for i, text in enumerate(texts):
            if not isinstance(text, str):
                return jsonify({
                    'error': f'Text at index {i} must be a string',
                    'status': 'error'
                }), 400
        
        # Analyze texts
        results = analyzer.batch_analyze(texts)
        
        # Format response
        formatted_results = []
        for result in results:
            formatted_results.append({
                'text': result['text'],
                'emotion': result['emotion'],
                'confidence': round(result['confidence'], 3),
                'confidence_level': result['confidence_level'],
                'scores': {k: round(v, 3) for k, v in result['scores'].items()},
                'explanation': result['explanation']
            })
        
        response = {
            'status': 'success',
            'timestamp': datetime.now().isoformat(),
            'data': {
                'results': formatted_results,
                'total_texts': len(texts)
            }
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({
            'error': str(e),
            'status': 'error',
            'timestamp': datetime.now().isoformat()
        }), 500

@app.route('/statistics', methods=['POST'])
def get_statistics():
    """
    Get emotion statistics for a batch of texts
    Request body:
    {
        "texts": ["I am happy", "I am sad", "I am angry"]
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'texts' not in data:
            return jsonify({
                'error': 'Missing texts field in request body',
                'status': 'error'
            }), 400
        
        texts = data['texts']
        
        if not isinstance(texts, list):
            return jsonify({
                'error': 'Texts field must be a list',
                'status': 'error'
            }), 400
        
        # Get statistics
        stats = analyzer.get_emotion_statistics(texts)
        
        # Format response
        response = {
            'status': 'success',
            'timestamp': datetime.now().isoformat(),
            'data': {
                'total_texts': stats['total_texts'],
                'dominant_emotion': stats['dominant_emotion'],
                'average_confidence': round(stats['average_confidence'], 3),
                'emotion_counts': stats['emotion_counts'],
                'emotion_percentages': {k: round(v, 1) for k, v in stats['emotion_percentages'].items()}
            }
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({
            'error': str(e),
            'status': 'error',
            'timestamp': datetime.now().isoformat()
        }), 500

@app.route('/emotions', methods=['GET'])
def get_emotions():
    """Get list of supported emotions"""
    return jsonify({
        'status': 'success',
        'timestamp': datetime.now().isoformat(),
        'data': {
            'emotions': analyzer.emotions,
            'total_emotions': len(analyzer.emotions)
        }
    })

@app.route('/info', methods=['GET'])
def get_info():
    """Get information about the emotion analyzer"""
    return jsonify({
        'status': 'success',
        'timestamp': datetime.now().isoformat(),
        'data': {
            'name': 'Hybrid Emotion Analyzer',
            'version': '1.0.0',
            'description': 'Advanced emotion detection using hybrid lexicon and machine learning approach',
            'features': [
                'Text preprocessing and feature extraction',
                'Emotion lexicon with weighted scoring',
                'Machine learning classification (TF-IDF + Multiple classifiers)',
                'Hybrid scoring approach',
                'Explainable AI with detailed explanations',
                'Batch processing capabilities',
                'Emotion statistics and analytics'
            ],
            'supported_emotions': analyzer.emotions,
            'model_weights': {
                'lexicon_weight': analyzer.lexicon_weight,
                'ml_weight': analyzer.ml_weight
            },
            'confidence_thresholds': {
                'high': analyzer.high_confidence_threshold,
                'medium': analyzer.medium_confidence_threshold,
                'low': analyzer.low_confidence_threshold
            }
        }
    })

@app.errorhandler(404)
def not_found(error):
    return jsonify({
        'error': 'Endpoint not found',
        'status': 'error',
        'timestamp': datetime.now().isoformat()
    }), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({
        'error': 'Internal server error',
        'status': 'error',
        'timestamp': datetime.now().isoformat()
    }), 500

if __name__ == '__main__':
    print("Starting Emotion Analyzer API Server...")
    print("Available endpoints:")
    print("  GET  /health - Health check")
    print("  POST /analyze - Analyze single text")
    print("  POST /batch_analyze - Analyze multiple texts")
    print("  POST /statistics - Get emotion statistics")
    print("  GET  /emotions - Get supported emotions")
    print("  GET  /info - Get system information")
    print()
    print("Example usage:")
    print("  curl -X POST http://localhost:5000/analyze -H 'Content-Type: application/json' -d '{\"text\":\"I am so happy today!\"}'")
    print()
    
    app.run(host='0.0.0.0', port=5000, debug=True)
