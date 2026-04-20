# Real-Time Emotional State Analyzer

A multi-modal emotion recognition system that analyzes text, audio, and visual inputs to detect emotions in real-time using deep learning.

## Features

- Multi-modal emotion recognition (text, audio, video)
- Real-time emotion analysis
- Web-based interface using Streamlit
- Ready for deployment on any platform

## Project Status: COMPLETED

This project has been successfully completed with all components implemented and tested:

- **Data Processing**: MELD dataset downloaded and processed with sample videos
- **Model Training**: Multi-modal fusion model and transformer text model trained
- **Testing**: End-to-end pipeline validated (5/5 tests passing)
- **Infrastructure**: Ready for deployment on any platform
- **Application**: Streamlit web interface running and functional

## Prerequisites

- Python 3.8+
- pip (Python package manager)
- FFmpeg (for audio/video processing)

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/EmotionalStateAnalyzer_AWS.git
   cd EmotionalStateAnalyzer_AWS
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Download and prepare the MELD dataset:
   ```bash
   python download_meld.py
   ```

## Usage

### Data Preparation

1. Extract features from the dataset:
   ```bash
   python -c "from src.preprocessing import process_and_save_features; process_and_save_features('data/MELD.Raw', 'data')"
   ```

### Training the Model

Train the multi-modal emotion recognition model:
```bash
python train.py
```

### Training the Text Transformer (Recommended for Text-Only Accuracy)

Fine-tune a transformer text classifier on MELD and save it for app inference:
```bash
python train_text_model.py
```
This writes the model to `data/text_model_transformer`.  
`app.py` automatically loads this model first (or uses `TEXT_MODEL_DIR` env var), and falls back to TF-IDF if unavailable.

### Running the Web Interface

Start the Streamlit web application:
```bash
streamlit run app.py
```

### AWS Deployment

1. Set up AWS credentials:
   ```bash
   aws configure
   ```

2. Deploy the application:
   ```bash
   cd infra
   terraform init
   terraform apply
   ```

## Project Structure

```
EmotionalStateAnalyzer/
├── app.py                 # Streamlit web application
├── train.py               # Model training script
├── download_meld.py       # Dataset download utility
├── requirements.txt       # Python dependencies
├── data/                  # Dataset and processed features
├── models/                # Trained model weights
├── notebooks/             # Jupyter notebooks for exploration
├── src/                   # Source code
│   ├── __init__.py
│   ├── model.py           # Model architecture
│   ├── preprocessing.py   # Data preprocessing
│   └── utils.py           # Utility functions
└── run_project.bat        # Complete project launcher
```

## Testing

Run the comprehensive test suite to validate the complete pipeline:
```bash
python test_end_to_end.py
```

Expected output: All 5 tests should pass (Preprocessing, Text Model, Multi-Modal Model, Inference, Streamlit App)

## Quick Start (Completed Setup)

For immediate testing with the completed setup:

1. **Start the web application**:
   ```bash
   streamlit run app.py
   ```

2. **Access the interface**: Open `http://localhost:8501` in your browser

3. **Test with sample data**: The app includes sample videos and text inputs for testing

## Deployment

### Local Deployment

1. **Start the application**:
   ```bash
   run_project.bat start
   ```

2. **Access the interface**: Open `http://localhost:8501` in your browser

### Docker Deployment

1. **Build Docker image**:
   ```bash
   docker build -t emotion-analyzer .
   ```

2. **Run container**:
   ```bash
   docker run -p 8501:8501 emotion-analyzer
   ```

### Manual Deployment

The application can be deployed to any platform that supports:
- Python 3.8+
- Docker containers
- Streamlit applications
- File-based model loading

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgements

- [MELD Dataset](https://affective-meld.github.io/)
- [Hugging Face Transformers](https://huggingface.co/transformers/)
- [PyTorch](https://pytorch.org/)
- [Streamlit](https://streamlit.io/)

---

**Project Completion Status**: All components implemented, tested, and ready for deployment. The end-to-end pipeline has been validated with comprehensive testing.
# Emotion Analysis with Multi-Modal Learning

This project implements a multi-modal emotion analysis system using PyTorch and Streamlit, with AWS deployment capabilities.

## Setup

1. Clone the repository:
   ```bash
   git clone [https://github.com/yourusername/emotion-analyzer.git](https://github.com/yourusername/emotion-analyzer.git)
   cd emotion-analyzer
