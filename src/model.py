import torch
import torch.nn as nn

class TextEncoder(nn.Module):
    """
    Lightweight text encoder that works offline.
    """
    def __init__(self, vocab_size=20000, embed_dim=128, output_dim=128):
        super(TextEncoder, self).__init__()
        self.dropout = nn.Dropout(0.3)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.encoder = nn.LSTM(
            input_size=embed_dim,
            hidden_size=output_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        self.fc = nn.Linear(output_dim, output_dim)

    def forward(self, input_ids, attention_mask):
        embeds = self.embedding(input_ids)
        encoded, _ = self.encoder(embeds)
        mask = attention_mask.unsqueeze(-1).float()
        masked_encoded = encoded * mask
        pooled = masked_encoded.sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.fc(self.dropout(pooled))

class VisualEncoder(nn.Module):
    """
    CNN Encoder for Visual (Frame) Features.
    Processes a sequence of frames using a compact CNN and LSTM.
    """
    def __init__(self, output_dim=128):
        super(VisualEncoder, self).__init__()
        cnn_output_dim = 128
        self.cnn_backbone = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.lstm = nn.LSTM(input_size=cnn_output_dim, hidden_size=output_dim, batch_first=True)

    def forward(self, frames):
        # frames shape: (Batch_size, Num_frames, H, W, C)
        B, T, H, W, C = frames.shape
        frames = frames.float() / 255.0  # Normalize (0-1)
        frames = frames.permute(0, 1, 4, 2, 3) # Reshape to (B, T, C, H, W)
        
        # Flatten (B*T, C, H, W) to pass through CNN
        cnn_input = frames.reshape(B * T, C, H, W)
        cnn_features = self.cnn_backbone(cnn_input) # Output (B*T, 512)
        
        # Reshape back to sequence (B, T, 512)
        sequence_features = cnn_features.reshape(B, T, -1)
        
        # Pass sequence through LSTM
        _, (hn, cn) = self.lstm(sequence_features)
        
        # Use the final hidden state of the LSTM
        return hn.squeeze(0) # Output (B, output_dim)

class AudioEncoder(nn.Module):
    """
    Simple CNN/RNN Encoder for Audio (MFCC) Features.
    """
    def __init__(self, input_mfcc_dim=40, output_dim=128):
        super(AudioEncoder, self).__init__()
        self.proj = nn.Linear(input_mfcc_dim, 64)
        self.lstm = nn.LSTM(input_size=64, hidden_size=output_dim, batch_first=True)

    def forward(self, mfccs):
        # mfccs shape: (Batch_size, Seq_len, Input_mfcc_dim)
        mfccs = mfccs.float() # Ensure float type
        mfccs = torch.relu(self.proj(mfccs))
        _, (hn, cn) = self.lstm(mfccs)
        
        return hn.squeeze(0) # Output (B, output_dim)


class MultiModalFusionModel(nn.Module):
    """
    Combines the three encoders and performs the final classification.
    """
    def __init__(self, num_classes, fusion_dim=128, vocab_size=20000):
        super(MultiModalFusionModel, self).__init__()
        
        self.text_encoder = TextEncoder(output_dim=fusion_dim, vocab_size=vocab_size)
        self.visual_encoder = VisualEncoder(output_dim=fusion_dim)
        self.audio_encoder = AudioEncoder(output_dim=fusion_dim)
        
        # Final classification head: Input is the concatenation of all three features
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(fusion_dim * 3, fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(fusion_dim, num_classes)
        )

    def forward(self, text_input_ids, text_attention_mask, visual_frames, audio_mfccs):
        
        text_features = self.text_encoder(text_input_ids, text_attention_mask)
        visual_features = self.visual_encoder(visual_frames)
        audio_features = self.audio_encoder(audio_mfccs)
        
        # Concatenate features (Fusion)
        fused_features = torch.cat((text_features, visual_features, audio_features), dim=1)
        
        return self.classifier(fused_features)
