import numpy as np
import matplotlib.pyplot as plt

# 1. Setup Parameters
fs = 12e6  # 12 MHz for high resolution
t_preamble = 8e-6
samples = int(t_preamble * fs)

# 2. Create the Template (Theoretical ADS-B Preamble)
# Pulses at 0, 1.0, 3.5, 4.5 microseconds
signal = np.zeros(samples)
for p in [0, 1.0, 3.5, 4.5]:
    start = int(p * 1e-6 * fs)
    end = start + int(0.5e-6 * fs)
    signal[start:end] = 1.0

On = np.ones(6)
Off = -1 * np.ones(6)
template = np.hstack([
    On, Off, On, Off, Off, Off, Off, On, Off, On, Off, Off, Off, Off, Off, Off
])

# 3. Test different amplitudes
amplitudes = [5.0]
results = []

plt.figure(figsize=(10, 5))

for amp in amplitudes:
    # Create theoretical signal at this amplitude
    signal_scaled = (signal * amp) + np.ones(len(signal))
    plt.plot(signal-np.mean(signal))
    plt.plot(signal*signal_scaled)
    plt.show()
    
    # Correlate (Matched Filter)
    # Using 'valid' returns the single point where they perfectly overlap
    correlation = np.correlate(signal_scaled, signal-np.mean(signal), mode='same')
    max_val = np.max(correlation)
    results.append(max_val)
    
    plt.plot(correlation, label=f'Amp: {amp} (Peak: {max_val:.1f})')

plt.title("Matched Filter Output for Different Signal Amplitudes")
plt.xlabel("Sample Index")
plt.ylabel("Correlation Value")
plt.legend()
plt.grid(True)
plt.show()

# Print linear confirmation
print("Amplitude | Max Filter Value")
for a, r in zip(amplitudes, results):
    print(f"{a:<9} | {r}")

