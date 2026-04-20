#!/usr/bin/env python3
"""
Simple launcher for the Text-Only Emotion Analyzer
"""

import os
import sys
import subprocess
import argparse

def main():
    parser = argparse.ArgumentParser(description='Text-Only Emotion Analyzer Launcher')
    parser.add_argument('--mode', choices=['streamlit', 'api', 'test'], default='streamlit',
                       help='Choose what to run: streamlit (UI), api (REST API), or test (quick test)')
    parser.add_argument('--port', type=int, default=8501, help='Port for Streamlit or API')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("TEXT-ONLY EMOTION ANALYZER")
    print("=" * 60)
    print()
    
    if args.mode == 'test':
        print("Running quick test...")
        test_emotion_analyzer()
    elif args.mode == 'streamlit':
        print(f"Starting Streamlit UI on port {args.port}...")
        run_streamlit(args.port)
    elif args.mode == 'api':
        print(f"Starting REST API on port {args.port}...")
        run_api(args.port)

def test_emotion_analyzer():
    """Quick test of the emotion analyzer"""
    try:
        from src.hybrid_emotion_analyzer import HybridEmotionAnalyzer
        
        print("Initializing emotion analyzer...")
        analyzer = HybridEmotionAnalyzer()
        
        test_texts = [
            "I am SO HAPPY today!!!",
            "I feel very sad and depressed...",
            "Why are you so angry?!",
            "This is absolutely amazing!",
            "I'm terrified of spiders!",
            "This is disgusting!",
            "I feel okay about this."
        ]
        
        print("\nTesting emotion detection:")
        print("-" * 50)
        
        for text in test_texts:
            result = analyzer.analyze_text(text)
            print(f"Text: {text}")
            print(f"Emotion: {result['emotion']} (Confidence: {result['confidence']:.3f})")
            print(f"Explanation: {result['explanation'][0]}")
            print("-" * 50)
        
        print("\n" + "=" * 60)
        print("TEST COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        
    except Exception as e:
        print(f"Error during test: {e}")
        import traceback
        traceback.print_exc()

def run_streamlit(port):
    """Run Streamlit application"""
    try:
        cmd = [
            sys.executable, "-m", "streamlit", "run", 
            "app_text_only.py",
            "--server.port", str(port),
            "--server.headless", "false",
            "--browser.gatherUsageStats", "false"
        ]
        
        print(f"Command: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        
    except Exception as e:
        print(f"Error starting Streamlit: {e}")
        print("Make sure you have streamlit installed: pip install streamlit")

def run_api(port):
    """Run REST API server"""
    try:
        cmd = [
            sys.executable, "api_server.py"
        ]
        
        print(f"Command: {' '.join(cmd)}")
        print(f"API will be available at: http://localhost:{port}")
        subprocess.run(cmd, check=True)
        
    except Exception as e:
        print(f"Error starting API server: {e}")
        print("Make sure you have flask installed: pip install flask flask-cors")

if __name__ == "__main__":
    main()
