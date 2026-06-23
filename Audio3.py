import torch
import soundfile as sf
import sounddevice as sd
from denoiser import pretrained
from denoiser.dsp import convert_audio
import numpy as np
import matplotlib.pyplot as plt

# Load model
model = pretrained.dns64()
model.eval()

# Load audio
wav, sr = sf.read("test_signal.wav")

# Convert to mono
if len(wav.shape) > 1:

    wav = np.mean(wav, axis=1)

# Normalize
wav = wav / np.max(np.abs(wav))

# Convert to tensor
wav_tensor = torch.tensor(wav).float().unsqueeze(0)

# Resample
wav_tensor = convert_audio(wav_tensor, sr, model.sample_rate, model.chin)

# Denoise
with torch.no_grad():
    denoised = model(wav_tensor)[0]

clean_audio = denoised.squeeze().cpu().numpy()

# Normalize output
clean_audio = clean_audio / np.max(np.abs(clean_audio))

# Save output
sf.write("clean_audio.wav", clean_audio, model.sample_rate)

print("AI Noise Reduction Done!")

# Play audio
print("Playing original audio...")
sd.play(wav, sr)
sd.wait()

print("Playing cleaned audio...")
sd.play(clean_audio, model.sample_rate)
sd.wait()


# GRAPHS


# Time axis
time_orig = np.linspace(0, len(wav)/sr, len(wav))
time_clean = np.linspace(0, len(clean_audio)/model.sample_rate, len(clean_audio))

# Waveform Plot
plt.figure()
plt.title("Original vs Cleaned Waveform")

plt.plot(time_orig, wav, label="Original")
plt.plot(time_clean, clean_audio, label="Cleaned", alpha=0.7)

plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.legend()
plt.show()

# Spectrogram Plot
plt.figure()

plt.subplot(2, 1, 1)
plt.specgram(wav, Fs=sr)
plt.title("Original Spectrogram")

plt.subplot(2, 1, 2)
plt.specgram(clean_audio, Fs=model.sample_rate)
plt.title("Cleaned Spectrogram")

plt.tight_layout()
plt.show()