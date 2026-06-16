import os
import torch
import soundfile as sf
from gtcrn import GTCRN


## load model
device = torch.device("cpu")
model = GTCRN().eval()
ckpt = torch.load(os.path.join('checkpoints', 'model_trained_on_dns3.tar'), map_location=device)
model.load_state_dict(ckpt['model'])

## load data
mix, fs = sf.read(os.path.join('test_wavs', 'mix.wav'), dtype='float32')
assert fs == 16000

## inference
input = torch.stft(torch.from_numpy(mix), 512, 256, 512, torch.hann_window(512).pow(0.5), return_complex=True)
# Convert complex to (real, imag) format expected by model
input = torch.view_as_real(input)  # (F, T, 2)
with torch.no_grad():
    output = model(input[None])[0]  # (F, T, 2)
# Convert back to complex for istft
output = torch.view_as_complex(output.contiguous())
enh = torch.istft(output, 512, 256, 512, torch.hann_window(512).pow(0.5))

## save enhanced wav
sf.write(os.path.join('test_wavs', 'enh.wav'), enh.detach().cpu().numpy(), fs)
