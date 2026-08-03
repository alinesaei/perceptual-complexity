import torch
import torch.nn as nn
from transformers import ASTModel, ASTFeatureExtractor

class ASTStudent(nn.Module):
    def __init__(self, n_targets=3, ckpt="MIT/ast-finetuned-audioset-10-10-0.4593"):
        super().__init__()
        self.fe = ASTFeatureExtractor.from_pretrained(ckpt)
        self.backbone = ASTModel.from_pretrained(ckpt)
        self.head = nn.Sequential(
            nn.Linear(self.backbone.config.hidden_size, 256),
            nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, n_targets),
        )

    def forward(self, waveforms_24k):
        import torchaudio
        wav16 = torchaudio.functional.resample(waveforms_24k, 24000, 16000)
        inputs = self.fe(
            [w.cpu().numpy() for w in wav16], sampling_rate=16000,
            return_tensors="pt"
        ).input_values.to(waveforms_24k.device)
        h = self.backbone(input_values=inputs).pooler_output
        return self.head(h)