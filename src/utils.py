import pandas as pd
import os
import re
from typing import List
import hashlib

# In src/utils.py, modify the body of load_meld_metadata function:

# In src/utils.py

def load_meld_metadata(base_data_path: str) -> pd.DataFrame:
    """
    Loads and combines the metadata (CSV files) for the MELD train, dev, and test sets.
    Modified to assume CSVs are directly in the base_data_path (the MELD.Raw folder).
    """
    dataframes = []
    splits = ['train', 'dev', 'test']
    
    for split in splits:
        # Check the correct file name (e.g., train_sent_emo.csv)
        csv_filename = f'{split}_sent_emo.csv'
        
        # Look for the file directly inside the base_data_path (MELD.Raw folder)
        csv_path = os.path.join(base_data_path, csv_filename)

        if not os.path.exists(csv_path):
            print(f"CRITICAL: Metadata file not found at {csv_path}. Skipping {split}.")
            continue
            
        # Add error handling for the "No columns to parse" issue (empty file)
        try:
            df = pd.read_csv(csv_path)
        except pd.errors.EmptyDataError:
            print(f"CRITICAL: Metadata file at {csv_path} is empty. Please replace it with the real file.")
            continue
            
        df['Split'] = split
        # This ID is essential for matching text to the correct video file
        df['Video_ID'] = df['Dialogue_ID'].astype(str) + '_' + df['Utterance_ID'].astype(str)
        dataframes.append(df)

    if not dataframes:
        raise FileNotFoundError("No MELD metadata files could be loaded. Check your data extraction path.")
        
    combined_df = pd.concat(dataframes, ignore_index=True)
    return combined_df

# YOU MUST ALSO MODIFY get_video_path to look for the videos after they are extracted!
# We will do this after the test run.

def clean_text(text: str) -> str:
    """
    Performs basic text cleaning: removing noise, punctuation, and standardizing.
    """
    if pd.isna(text):
        return ""
        
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text) 
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def get_video_path(row: pd.Series, base_data_path: str) -> str:
    """
    Constructs the expected path to the corresponding video file (.mp4).
    """
    video_filename = f'dia{row["Dialogue_ID"]}_utt{row["Utterance_ID"]}.mp4'
    video_path = os.path.join(base_data_path, row['Split'], 'video', video_filename)
    return video_path

# In src/utils.py, update the get_emotion_labels function
def get_emotion_labels(df: pd.DataFrame) -> (List[str], List[int], dict):
    """
    Maps emotion names to numerical IDs for model training.
    Returns: (emotion_names, label_ids, label_to_id_dict)
    """
    # Standard MELD Emotion set (all lowercase for case-insensitive matching)
    emotions = ['anger', 'disgust', 'fear', 'joy', 'neutral', 'sadness', 'surprise']
    
    # Create a mapping dictionary (case-insensitive)
    label_to_id = {label: i for i, label in enumerate(emotions)}
    
    # Convert the emotion column to numerical IDs (case-insensitive)
    labels = df['Emotion'].str.lower().map(label_to_id).tolist()
    
    return emotions, labels, label_to_id


class HashingTokenizer:
    """
    Lightweight deterministic tokenizer that does not need downloaded vocab files.
    """
    def __init__(self, vocab_size: int = 20000, max_length: int = 64):
        self.vocab_size = vocab_size
        self.max_length = max_length

    def _token_to_id(self, token: str) -> int:
        # Keep 0 for PAD and 1 for UNK-like empty token.
        # Built-in hash() is process-randomized; use a stable hash for train/infer consistency.
        digest = hashlib.md5(token.encode("utf-8")).digest()
        value = int.from_bytes(digest[:8], byteorder="big", signed=False)
        return (value % (self.vocab_size - 2)) + 2

    def encode(self, text: str):
        cleaned = clean_text(text)
        tokens = cleaned.split() if cleaned else []

        token_ids = [self._token_to_id(tok) for tok in tokens[:self.max_length]]
        attention = [1] * len(token_ids)

        while len(token_ids) < self.max_length:
            token_ids.append(0)
            attention.append(0)

        return token_ids, attention

    def encode_batch(self, texts: List[str]):
        import torch
        all_ids = []
        all_mask = []
        for text in texts:
            ids, mask = self.encode(text)
            all_ids.append(ids)
            all_mask.append(mask)
        return {
            'input_ids': torch.tensor(all_ids, dtype=torch.long),
            'attention_mask': torch.tensor(all_mask, dtype=torch.long)
        }
