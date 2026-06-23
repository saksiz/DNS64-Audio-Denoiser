import numpy as np
import matplotlib.pyplot as plt

# Time axis
t = np.linspace(0, 1, 1000)

# Original signal
signal = np.sin(2 * np.pi * 5 * t)

# Create delayed signal (echo)
delay = 0.2
echo = np.sin(2 * np.pi * 5 * (t - delay))

# Combine signals
combined = signal + 0.5 * echo

# Plot
plt.plot(t, signal, label="Original Signal")
plt.plot(t, combined, label="With Echo")

plt.title("Effect of Delay: Echo Formation")
plt.xlabel("Time")
plt.ylabel("Amplitude")
plt.legend()
plt.grid()

plt.show()