import pandas as pd
import numpy as np
import os
import cv2
import torch
import torchaudio
import json
import librosa
from tqdm import tqdm
from pathlib import Path
from .utils import load_meld_metadata, clean_text, get_video_path

# --- Configuration ---
# Define a fixed size for the visual features (frames)
FIXED_FRAME_WIDTH = 160
FIXED_FRAME_HEIGHT = 160
# Define a fixed length for audio features
FIXED_AUDIO_LENGTH = 100  # Example: 100 MFCC frames
# Define the number of frames to extract per video
NUM_FRAMES_TO_EXTRACT = 5
LABEL_TO_ID = {
    'anger': 0,
    'disgust': 1,
    'fear': 2,
    'joy': 3,
    'neutral': 4,
    'sadness': 5,
    'surprise': 6,
}


def _resolve_video_path(raw_data_dir: str, row: pd.Series) -> str:
    """
    Resolve MELD video path across common extracted directory layouts.
    """
    filename = f"dia{row['Dialogue_ID']}_utt{row['Utterance_ID']}.mp4"
    candidates = [
        os.path.join(raw_data_dir, 'video', filename),
        os.path.join(raw_data_dir, 'train', 'video', filename),
        os.path.join(raw_data_dir, 'dev', 'video', filename),
        os.path.join(raw_data_dir, 'test', 'video', filename),
    ]

    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0]


def _resolve_video_path_with_split(raw_data_dir: str, row: pd.Series, split: str) -> str:
    """
    Resolve MELD video path with split information.
    """
    filename = f"dia{row['Dialogue_ID']}_utt{row['Utterance_ID']}.mp4"
    candidates = [
        os.path.join(raw_data_dir, split, 'video', filename),
    ]

    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0]


def process_meld_dataset(raw_data_dir: str, output_dir: str, max_samples_per_split=100):
    """
    Process the MELD dataset and save it in a structured format.
    
    Args:
        raw_data_dir: Path to the raw MELD dataset directory
        output_dir: Directory to save processed data
        max_samples_per_split: Maximum number of samples to process per split (train/val/test)
    """
    print("Processing MELD dataset...")
    
    # Create output directories
    os.makedirs(output_dir, exist_ok=True)
    
    # Define splits to process
    splits = ['train', 'dev', 'test']
    
    # Process each split
    for split in splits:
        print(f"\nProcessing {split} split...")
        
        # Load metadata
        try:
            csv_path = os.path.join(raw_data_dir, f'{split}_sent_emo.csv')
            df = pd.read_csv(csv_path)
            print(f"Loaded {len(df)} samples from {split} split")
        except FileNotFoundError:
            print(f"Warning: {split} split not found at {csv_path}, skipping...")
            continue
        
        # Limit number of samples if specified
        if max_samples_per_split and len(df) > max_samples_per_split:
            df = df.sample(max_samples_per_split, random_state=42)
            print(f"Limited to {max_samples_per_split} samples for {split}")
        
        # Process each sample
        processed_data = []
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Processing {split}"):
            try:
                # Construct video path with split information
                video_path = _resolve_video_path_with_split(raw_data_dir, row, split)
                if not os.path.exists(video_path):
                    continue
                
                # Extract features
                visual_features = extract_visual_features(video_path)
                audio_features = extract_audio_features(video_path)
                
                # Prepare data sample
                sample = {
                    'text': clean_text(row['Utterance']),
                    'audio_features': audio_features.tolist(),
                    'visual_features': visual_features.tolist(),
                    'label': LABEL_TO_ID.get(str(row['Emotion']).lower()),
                    'original_emotion': row['Emotion'],
                    'dialogue_id': int(row['Dialogue_ID']),
                    'utterance_id': int(row['Utterance_ID'])
                }
                if sample['label'] is None:
                    continue
                
                processed_data.append(sample)
                
            except Exception as e:
                print(f"Error processing {video_path}: {e}")
                continue
        
        # Save processed data
        if not processed_data:
            raise RuntimeError(
                f"No valid samples processed for '{split}'. "
                f"Check media paths under: {raw_data_dir}"
            )
        output_file = os.path.join(output_dir, f"{split}.json")
        with open(output_file, 'w') as f:
            json.dump(processed_data, f)
        
        print(f"Saved {len(processed_data)} processed samples to {output_file}")
    
    print("\nMELD dataset processing complete.")


def extract_visual_features(video_path: str, num_frames: int = NUM_FRAMES_TO_EXTRACT) -> np.ndarray:
    """
    Extracts a fixed number of equally spaced frames from a video file.
    Resizes frames and returns them as a numpy array.
    """
    frames = []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return np.zeros((num_frames, FIXED_FRAME_HEIGHT, FIXED_FRAME_WIDTH, 3), dtype=np.uint8)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames > 0:
        # Calculate indices for equally spaced frames
        frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
        
        for index in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ret, frame = cap.read()
            
            if ret:
                # Resize and convert BGR to RGB
                resized_frame = cv2.resize(frame, (FIXED_FRAME_WIDTH, FIXED_FRAME_HEIGHT))
                rgb_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
                frames.append(rgb_frame)
            else:
                # If frame read fails, append a blank frame
                frames.append(np.zeros((FIXED_FRAME_HEIGHT, FIXED_FRAME_WIDTH, 3), dtype=np.uint8))
    
    cap.release()
    
    # Pad or truncate the list to ensure exactly `num_frames` are returned
    while len(frames) < num_frames:
        frames.append(np.zeros((FIXED_FRAME_HEIGHT, FIXED_FRAME_WIDTH, 3), dtype=np.uint8))
    
    return np.array(frames[:num_frames])


def extract_audio_features(video_path: str) -> np.ndarray:
    """
    Extracts audio from a video, calculates MFCCs, and standardizes length.
    Note: Requires FFMPEG/Libav to be installed and accessible.
    """
    try:
        # torchaudio loads audio, even from many video formats if dependencies are present
        waveform, sample_rate = torchaudio.load(video_path)
        if waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        
        # We will use Mel-frequency cepstral coefficients (MFCCs) as a standard feature
        # Ensure sample_rate is a required argument for MFCC
        mfcc_transform = torchaudio.transforms.MFCC(
            sample_rate=sample_rate,
            n_mfcc=40,  # 40 coefficients is a common choice
            melkwargs={"n_fft": 400, "hop_length": 160, "n_mels": 40}
        )
        mfccs = mfcc_transform(waveform).squeeze(0).transpose(0, 1).numpy().astype(np.float32) # Shape: (time steps, n_mfcc)

        # Pad or truncate to the fixed length
        if mfccs.shape[0] > FIXED_AUDIO_LENGTH:
            # Truncate
            mfccs = mfccs[:FIXED_AUDIO_LENGTH, :]
        elif mfccs.shape[0] < FIXED_AUDIO_LENGTH:
            # Pad with zeros
            padding_needed = FIXED_AUDIO_LENGTH - mfccs.shape[0]
            mfccs = np.pad(mfccs, ((0, padding_needed), (0, 0)), 'constant')
            
        return mfccs

    except Exception as e:
        # Fallback path for environments where torchaudio backends (e.g. TorchCodec) are unavailable.
        try:
            y, sample_rate = librosa.load(video_path, sr=None, mono=True)
            mfccs = librosa.feature.mfcc(
                y=y,
                sr=sample_rate,
                n_mfcc=40,
                n_fft=400,
                hop_length=160,
            ).T.astype(np.float32)
            if mfccs.shape[0] > FIXED_AUDIO_LENGTH:
                mfccs = mfccs[:FIXED_AUDIO_LENGTH, :]
            elif mfccs.shape[0] < FIXED_AUDIO_LENGTH:
                padding_needed = FIXED_AUDIO_LENGTH - mfccs.shape[0]
                mfccs = np.pad(mfccs, ((0, padding_needed), (0, 0)), 'constant')
            return mfccs
        except Exception as fallback_e:
            print(f"Error processing audio for {video_path}: {e}; fallback failed: {fallback_e}")
            return np.zeros((FIXED_AUDIO_LENGTH, 40), dtype=np.float32)

def process_and_save_features(base_data_path: str, output_path: str):
    """
    Main function to load metadata, process all video files, extract features,
    and save the results to a single output file (e.g., a pickled DataFrame or NPZ).
    """
    print("--- Starting Multi-Modal Feature Extraction ---")
    
    # 1. Load Metadata
    df = load_meld_metadata(base_data_path)
    
    # NEW CODE START: Apply the memory-saving limit here
    # -----------------------------------------------------------------
    
    # -----------------------------------------------------------------
    
    # 2. Add columns for features
    df['Text_Feature'] = df['Utterance'].apply(clean_text)
    
    # Initialize lists to store multi-modal features
# ... (rest of the code continues below)
    
    # 2. Add columns for features
    all_visual_features = []
    all_audio_features = []
    
    # 3. Iterate and Extract Multi-Modal Features
    # Use tqdm to show a progress bar
    for index, row in tqdm(df.iterrows(), total=len(df), desc="Extracting Features"):
        video_path = get_video_path(row, base_data_path)
        
        # Visual Feature Extraction
        visual_features = extract_visual_features(video_path)
        all_visual_features.append(visual_features)
        
        # Audio Feature Extraction
        audio_features = extract_audio_features(video_path)
        all_audio_features.append(audio_features)

    # 4. Save the processed data
    # Convert lists to NumPy arrays for efficient storage
    visual_features_array = np.array(all_visual_features)
    audio_features_array = np.array(all_audio_features)
    
    # Save all components in a single compressed NPZ file
    output_filename = os.path.join(output_path, 'processed_meld_features.npz')
    np.savez_compressed(
        output_filename, 
        metadata=df.to_dict('records'),  # Save metadata as a list of dictionaries
        visual_features=visual_features_array,
        audio_features=audio_features_array
    )
    
    print("\nFeature Extraction Complete.")
    print(f"Output saved to: {output_filename}")
    print(f"Visual Feature Shape: {visual_features_array.shape}")
    print(f"Audio Feature Shape: {audio_features_array.shape}")

if __name__ == "__main__":
    process_meld_dataset('data/MELD.Raw', 'data/processed', max_samples_per_split=None)
