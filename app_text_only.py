import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os
from typing import Dict, List

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from hybrid_emotion_analyzer import HybridEmotionAnalyzer

# Page configuration
st.set_page_config(
    page_title="Advanced Emotion Analyzer",
    page_icon=":brain:",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .emotion-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: black;
        text-align: center;
        margin: 10px 0;
    }
    .confidence-high {
        background: linear-gradient(135deg, #4CAF50 0%, #45a049 100%);
        color: black;
    }
    .confidence-medium {
        background: linear-gradient(135deg, #FF9800 0%, #F57C00 100%);
        color: black;
    }
    .confidence-low {
        background: linear-gradient(135deg, #f44336 0%, #d32f2f 100%);
        color: black;
    }
    .explanation-box {
        background: #f0f2f6;
        padding: 15px;
        border-radius: 5px;
        border-left: 4px solid #667eea;
        margin: 10px 0;
        color: black;
    }
    .metric-card {
        background: white;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Initialize analyzer
@st.cache_resource
def load_analyzer():
    return HybridEmotionAnalyzer()

analyzer = load_analyzer()

def main():
    st.title("Advanced Emotion Analyzer")
    st.markdown("### Powered by Hybrid AI (Lexicon + Machine Learning)")
    
    # Sidebar
    st.sidebar.title("Configuration")
    
    # Analysis mode
    analysis_mode = st.sidebar.selectbox(
        "Analysis Mode",
        ["Single Text", "Batch Analysis", "Real-time Analysis"]
    )
    
    # Confidence threshold
    confidence_threshold = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.1,
        help="Minimum confidence level for emotion prediction"
    )
    
    # Show explanation
    show_explanation = st.sidebar.checkbox("Show Detailed Explanation", value=True)
    
    # Show scores breakdown
    show_breakdown = st.sidebar.checkbox("Show Scores Breakdown", value=True)
    
    if analysis_mode == "Single Text":
        single_text_analysis(confidence_threshold, show_explanation, show_breakdown)
    elif analysis_mode == "Batch Analysis":
        batch_analysis(confidence_threshold, show_explanation, show_breakdown)
    else:
        real_time_analysis(confidence_threshold, show_explanation, show_breakdown)

def single_text_analysis(confidence_threshold, show_explanation, show_breakdown):
    st.header("Single Text Analysis")
    
    # Text input
    text_input = st.text_area(
        "Enter text to analyze:",
        height=150,
        placeholder="Type or paste your text here... For example: I am so excited about this new opportunity!"
    )
    
    # Analyze button
    if st.button("Analyze Emotion", type="primary"):
        if not text_input.strip():
            st.error("Please enter some text to analyze.")
            return
        
        with st.spinner("Analyzing emotion..."):
            result = analyzer.analyze_text(text_input)
        
        # Display results
        display_analysis_result(result, confidence_threshold, show_explanation, show_breakdown)

def batch_analysis(confidence_threshold, show_explanation, show_breakdown):
    st.header("Batch Analysis")
    
    # Batch text input
    batch_input = st.text_area(
        "Enter multiple texts (one per line):",
        height=200,
        placeholder="Enter multiple texts, one per line:\n\nI am feeling happy today.\nThis makes me sad.\nI'm angry about this situation.\nI'm scared of what might happen.\nWow, this is surprising!\nThis is disgusting.\nI feel neutral about this."
    )
    
    # Analyze button
    if st.button("Analyze Batch", type="primary"):
        if not batch_input.strip():
            st.error("Please enter some texts to analyze.")
            return
        
        texts = [line.strip() for line in batch_input.split('\n') if line.strip()]
        
        with st.spinner("Analyzing emotions..."):
            results = analyzer.batch_analyze(texts)
            stats = analyzer.get_emotion_statistics(texts)
        
        # Display statistics
        st.subheader("Batch Statistics")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Texts", stats['total_texts'])
        
        with col2:
            st.metric("Dominant Emotion", stats['dominant_emotion'])
        
        with col3:
            st.metric("Avg Confidence", f"{stats['average_confidence']:.3f}")
        
        with col4:
            high_confidence = sum(1 for r in results if r['confidence'] >= confidence_threshold)
            st.metric("High Confidence", f"{high_confidence}/{len(results)}")
        
        # Emotion distribution chart
        st.subheader("Emotion Distribution")
        fig = px.pie(
            values=list(stats['emotion_percentages'].values()),
            names=list(stats['emotion_percentages'].keys()),
            title="Emotion Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Detailed results
        st.subheader("Detailed Results")
        
        for i, result in enumerate(results):
            with st.expander(f"Text {i+1}: {result['text'][:50]}..."):
                display_analysis_result(result, confidence_threshold, show_explanation, show_breakdown)

def real_time_analysis(confidence_threshold, show_explanation, show_breakdown):
    st.header("Real-time Analysis")
    
    # Real-time text input
    text_input = st.text_area(
        "Type text for real-time analysis:",
        height=100,
        placeholder="Start typing to see real-time emotion analysis..."
    )
    
    if text_input.strip():
        with st.spinner("Analyzing..."):
            result = analyzer.analyze_text(text_input)
        
        display_analysis_result(result, confidence_threshold, show_explanation, show_breakdown)
    else:
        st.info("Start typing to see real-time emotion analysis.")

def display_analysis_result(result, confidence_threshold, show_explanation, show_breakdown):
    # Main emotion display
    emotion = result['emotion']
    confidence = result['confidence']
    confidence_level = result['confidence_level']
    
    # Determine confidence class
    if confidence_level == "High":
        confidence_class = "confidence-high"
    elif confidence_level == "Medium":
        confidence_class = "confidence-medium"
    else:
        confidence_class = "confidence-low"
    
    # Display emotion card
    st.markdown(f"""
    <div class="emotion-card {confidence_class}">
        <h2>{emotion.upper()}</h2>
        <p>Confidence: {confidence:.3f} ({confidence_level})</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Confidence gauge
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = confidence,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Confidence Score"},
        gauge = {
            'axis': {'range': [None, 1]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 0.3], 'color': "lightgray"},
                {'range': [0.3, 0.7], 'color': "gray"},
                {'range': [0.7, 1], 'color': "lightgreen"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': confidence_threshold
            }
        }
    ))
    
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)
    
    # Emotion scores chart
    if show_breakdown:
        st.subheader("Emotion Scores Breakdown")
        
        emotions = list(result['scores'].keys())
        scores = list(result['scores'].values())
        
        fig = px.bar(
            x=emotions,
            y=scores,
            title="Emotion Probability Distribution",
            labels={'x': 'Emotion', 'y': 'Probability'},
            color=scores,
            color_continuous_scale='viridis'
        )
        
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        # Scores table
        st.subheader("Detailed Scores")
        scores_df = pd.DataFrame({
            'Emotion': emotions,
            'Score': [round(s, 4) for s in scores],
            'Percentage': [f"{s*100:.2f}%" for s in scores]
        })
        scores_df = scores_df.sort_values('Score', ascending=False)
        st.dataframe(scores_df, use_container_width=True)
    
    # Explanation
    if show_explanation:
        st.subheader("Analysis Explanation")
        
        for explanation in result['explanation']:
            st.markdown(f"""
            <div class="explanation-box">
                <strong>Explanation:</strong> {explanation}
            </div>
            """, unsafe_allow_html=True)
    
    # Features
    if 'features' in result and result['features']:
        st.subheader("Text Features")
        
        features = result['features']
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Text Length", features.get('length', 0))
            st.metric("Token Count", features.get('token_count', 0))
        
        with col2:
            st.metric("Exclamation Marks", features.get('exclamation_count', 0))
            st.metric("Question Marks", features.get('question_count', 0))
        
        with col3:
            st.metric("Capitalized Words", features.get('caps_count', 0))
            st.metric("Intensity Score", f"{features.get('intensity_score', 0):.3f}")
        
        # Intensifiers and negations
        if features.get('intensifiers'):
            st.markdown("**Intensifiers Found:** " + ", ".join(features['intensifiers']))
        
        if features.get('negations'):
            st.markdown("**Negations Found:** " + ", ".join(features['negations']))

def display_system_info():
    st.sidebar.markdown("---")
    st.sidebar.markdown("### System Information")
    
    info = {
        "Total Emotions": len(analyzer.emotions),
        "Lexicon Weight": analyzer.lexicon_weight,
        "ML Weight": analyzer.ml_weight,
        "High Confidence": analyzer.high_confidence_threshold,
        "Medium Confidence": analyzer.medium_confidence_threshold,
        "Low Confidence": analyzer.low_confidence_threshold
    }
    
    for key, value in info.items():
        st.sidebar.markdown(f"**{key}:** {value}")

if __name__ == "__main__":
    display_system_info()
    main()
