import torch
import torch.nn as nn
from transformers import AutoModel

class MERTStudent(nn.Module):
    """MERT takes raw 24 kHz waveform directly — no spectrogram."""
    def __init__(self, n_targets=3, ckpt="m-a-p/MERT-v1-95M"):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(ckpt, trust_remote_code=True)
        hidden = self.backbone.config.hidden_size
        self.head = nn.Sequential(
            nn.Linear(hidden, 256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, n_targets),
        )

    def forward(self, waveforms_24k):
        out = self.backbone(input_values=waveforms_24k).last_hidden_state
        h = out.mean(dim=1)              # time-average pooling
        return self.head(h)