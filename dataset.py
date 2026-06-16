import os

import soundfile as sf
import torch
from torch.utils.data import Dataset


class VCTKDEMANDDataset(Dataset):
    """
    Paired noisy/clean speech dataset for speech enhancement.

    Expected layout under root_dir (e.g. VoiceBank-DEMAND-16k/train):
        clean/*.wav
        noisy/*.wav
    Files are matched by filename.
    """

    def __init__(self, root_dir, sample_rate=16000):
        self.root_dir = root_dir
        self.sample_rate = sample_rate
        self.clean_dir = os.path.join(root_dir, 'clean')
        self.noisy_dir = os.path.join(root_dir, 'noisy')

        if not os.path.isdir(self.clean_dir):
            raise FileNotFoundError(f'Clean directory not found: {self.clean_dir}')
        if not os.path.isdir(self.noisy_dir):
            raise FileNotFoundError(f'Noisy directory not found: {self.noisy_dir}')

        clean_files = sorted(
            f for f in os.listdir(self.clean_dir) if f.lower().endswith('.wav')
        )
        self.pairs = []
        for name in clean_files:
            noisy_path = os.path.join(self.noisy_dir, name)
            if os.path.isfile(noisy_path):
                self.pairs.append((noisy_path, os.path.join(self.clean_dir, name)))

        if not self.pairs:
            raise RuntimeError(
                f'No matching noisy/clean wav pairs found under {root_dir}'
            )

    def __len__(self):
        return len(self.pairs)

    def _load_wav(self, path):
        audio, sr = sf.read(path, dtype='float32')
        if sr != self.sample_rate:
            raise ValueError(
                f'Expected sample rate {self.sample_rate}, got {sr} for {path}'
            )
        if audio.ndim > 1:
            audio = audio[:, 0]
        return torch.from_numpy(audio)

    def __getitem__(self, idx):
        noisy_path, clean_path = self.pairs[idx]
        noisy = self._load_wav(noisy_path)
        clean = self._load_wav(clean_path)

        min_len = min(noisy.shape[0], clean.shape[0])
        return noisy[:min_len], clean[:min_len]
