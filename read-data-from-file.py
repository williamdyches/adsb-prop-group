import numpy as np
import matplotlib.pyplot as plt

# 1. Define the exact same file path you saved to
load_path = r"C:\Users\willf\OneDrive - Georgia Institute of Technology\GT Classes\Propagation Group\ADSB_SDR_Testing\SDR_Data\raw_sdr_data.npy" 

# 2. Load the array from storage
print(f"Loading data from: {load_path}")
loaded_data = np.load(load_path)

# 3. FFT Parameters
fs = 12e6  # Your 12 MHz sample rate
N = len(loaded_data)

# 4. Compute the FFT
# Apply a Blackman window to reduce spectral leakage
window = np.blackman(N)
windowed_data = loaded_data * window

# Perform the FFT and shift the zero-frequency component to the center
fft_result = np.fft.fftshift(np.fft.fft(windowed_data))

# Convert the complex FFT output to magnitude in decibels (dB)
# Add a tiny offset (1e-12) to prevent taking the log of absolute zero
fft_mag_db = 20 * np.log10(np.abs(fft_result) + 1e-12)

# Create the frequency axis (shifted to match the FFT data) and convert to MHz
freqs = np.fft.fftshift(np.fft.fftfreq(N, d=1/fs)) / 1e6

# 5. Plot the Frequency Spectrum
plt.figure(figsize=(10, 6))

plt.plot(freqs, fft_mag_db, color='purple')

plt.title("Frequency Spectrum (FFT) of Received Signal")
plt.xlabel("Frequency Offset from Center (MHz)")
plt.ylabel("Magnitude (dB)")
plt.grid(True)
plt.tight_layout()

plt.show()