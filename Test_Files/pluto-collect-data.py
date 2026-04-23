import numpy as np
import matplotlib.pyplot as plt
import os
from ADSB_SDR_Testing.adsb import ADSBTransceiver

save_directory = r"C:\Users\willf\OneDrive - Georgia Institute of Technology\GT Classes\Propagation Group\ADSB_SDR_Testing\SDR_Data" 
file_name = "raw_sdr_data_2s.npy"
full_path = os.path.join(save_directory, file_name)

target_total_samples = 24_000_000
rx_buffer_size = 100_000  # Size of each individual "pull"
num_captures = target_total_samples // rx_buffer_size

# 2. Setup SDR
adsb = ADSBTransceiver(fs=12e6)
adsb.discover_rx_radio()
adsb.configure_rx_radio(1090e6, rx_buffer_size)

# 3. Data Collection Loop
all_samples = []

print(f"Starting capture: {num_captures} buffers of {rx_buffer_size} samples...")

for i in range(num_captures):
    # Pull one buffer from the Pluto
    chunk = adsb.receive_data()
    all_samples.append(chunk)
    print(f"Captured chunk {i+1}/{num_captures}")

# 4. Combine and Save
# np.concatenate turns the list of arrays into one long 1D array
rx_signal = np.concatenate(all_samples)

print(f"Final array shape: {rx_signal.shape}")
print(f"Saving to: {full_path}")
np.save(full_path, rx_signal)
print("Save complete!")