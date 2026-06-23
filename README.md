#  AI Noise Reduction System

##  Project Overview
## Methodology

The project combines Machine Learning and Deep Learning techniques for audio enhancement:

### 1. K-Means Clustering
- Used to analyze and group audio signal characteristics.
- Helps identify patterns in noisy and clean audio segments.
- Supports preprocessing and noise analysis.

### 2. DNS64 Deep Learning Denoiser
- Facebook's pre-trained DNS64 model is used for speech enhancement.
- Removes background noise while preserving speech quality.
- Generates a cleaner audio output.

### 3. Visualization
- Waveform comparison between original and cleaned audio.
- Spectrogram analysis to visualize noise reduction performance.
---

##  Features

* AI-based noise removal using DNS64 pre-trained model
* Automatic audio normalization
* Mono audio conversion
* Audio resampling for model compatibility
* Save cleaned audio output
* Playback of original and denoised audio
* Waveform comparison visualization
* Spectrogram analysis before and after denoising

---

##  Technologies Used

* Python
* PyTorch
* Facebook Denoiser
* NumPy
* SoundFile
* SoundDevice
* Matplotlib

---

##  Project Structure

```
AI-Noise-Reduction/
│
├── test_signal.wav        # Input noisy audio
├── clean_audio.wav        # Output cleaned audio
├── noise_reduction.py     # Main Python script
├── requirements.txt       # Required libraries
└── README.md
```

---

## ⚙️ Installation

### Clone the Repository

```bash
git clone <your-github-link>
cd AI-Noise-Reduction
```

### Install Dependencies

```bash
pip install torch
pip install soundfile
pip install sounddevice
pip install matplotlib
pip install numpy
pip install denoiser
```

---

##  How to Run

Place your noisy audio file in the project folder and name it:

```text
test_signal.wav
```

Run the program:

```bash
python noise_reduction.py
```

The system will:

1. Load the noisy audio
2. Process it using the DNS64 AI model
3. Generate a cleaned audio file
4. Play both original and cleaned audio
5. Display waveform comparison
6. Display spectrogram comparison

---

##  Output

### Audio Output

```text
clean_audio.wav
```

### Visualization

#### Waveform Comparison

* Original Signal
* Cleaned Signal

#### Spectrogram Comparison

* Original Spectrogram
* Cleaned Spectrogram

These graphs help visualize the reduction of background noise and improvement in audio quality.

---

##  Working Principle

1. Load the noisy audio signal.
2. Convert stereo audio to mono if required.
3. Normalize the audio amplitude.
4. Convert audio into PyTorch tensors.
5. Resample audio to the model's required sample rate.
6. Pass the audio through the DNS64 denoising neural network.
7. Generate the cleaned output signal.
8. Save and play the enhanced audio.
9. Visualize results using waveform and spectrogram plots.

---

##  Applications

* Voice recording enhancement
* Podcast cleaning
* Online meetings and conferencing
* Speech recognition preprocessing
* Call center audio enhancement
* Hearing assistance systems

---

##  Future Enhancements

* Real-time microphone noise suppression
* Streamlit web application deployment
* Support for multiple audio formats
* Performance evaluation metrics (SNR, PESQ)
* Batch processing of audio files
* Custom model training on domain-specific noise

---

##  Conclusion

This project demonstrates the use of Deep Learning for intelligent audio denoising. By leveraging Facebook's DNS64 model, the system effectively reduces background noise while preserving speech quality, making audio recordings clearer and more suitable for communication and analysis tasks.


