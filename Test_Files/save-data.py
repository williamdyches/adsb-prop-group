import numpy as np
import matplotlib.pyplot as plt
import os
from ADSB_SDR_Testing.adsb import ADSBTransceiver

save_directory = r"C:\Users\willf\OneDrive - Georgia Institute of Technology\GT Classes\Propagation Group\ADSB_SDR_Testing\SDR_Data" 
file_name = "ideal_interfering_packets.npy"
full_path = os.path.join(save_directory, file_name)

adsb = ADSBTransceiver(fs=12e6)
ground_truth_strong = np.array([
    1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1,
    0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1,
    0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1,
    1
])
ground_truth_weak = np.array([
    1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1,
    0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1,
    0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0,
    0
])

# 2. Generate
# We create a signal with padding to simulate a real capture
packet_strong, packet_strong_len = adsb.create_packet(ground_truth_strong, noise_level=0)
signal_strong = np.hstack([np.zeros(1000), packet_strong, np.zeros(1000)]) 
offset = 200
packet_weak, packet_weak_len = adsb.create_packet(ground_truth_weak, noise_level=0)
signal_weak = np.hstack([np.zeros(1000+offset), packet_weak, np.zeros(1000-offset)]) 

rx_signal = 10*signal_strong + 5*signal_weak

print(f"Final array shape: {rx_signal.shape}")
print(f"Saving to: {full_path}")
np.save(full_path, rx_signal)
print("Save complete!")