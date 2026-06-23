import soundfile as sf

audio, sr = sf.read("test_signal.wav")
print("File loaded:", len(audio))
import numpy as np
import soundfile as sf
from scipy.fft import fft, ifft
from sklearn.cluster import KMeans

# Step 1: Load audio
audio, sample_rate = sf.read("test_signal.wav")

# Step 2: Convert to mono (if stereo)
if len(audio.shape) > 1:
    audio = np.mean(audio, axis=1)

# Step 3: Normalize
audio = audio / np.max(np.abs(audio))

# Step 4: Apply FFT
fft_signal = fft(audio)

# Step 5: Magnitude spectrum
magnitude = np.abs(fft_signal).reshape(-1, 1)

# Step 6: K-means clustering
kmeans = KMeans(n_clusters=2, random_state=0).fit(magnitude)
labels = kmeans.labels_

# Step 7: Identify noise cluster
cluster_means = [magnitude[labels == i].mean() for i in range(2)]
noise_cluster = np.argmin(cluster_means)

# Step 8: Remove noise
clean_fft = fft_signal.copy()
clean_fft[labels == noise_cluster] = 0

# Step 9: Apply IFFT
clean_audio = np.real(ifft(clean_fft))

# Step 10: Save clean audio
sf.write("new_audio.wav", clean_audio, sample_rate)

print("Noise reduction complete!")
import sounddevice as sd

sd.play(clean_audio, sample_rate)
sd.wait()