import numpy as np
import matplotlib.pyplot as plt
from ADSB_SDR_Testing.adsb import ADSBTransceiver

adsb = ADSBTransceiver(fs=12e6)
payload_len = 20
ground_truth_strong = np.random.randint(0, 2, payload_len)
ground_truth_weak = np.random.randint(0, 2, payload_len)

# 2. Generate
# We create a signal with padding to simulate a real capture
packet_strong, packet_strong_len = adsb.create_packet(ground_truth_strong, noise_level=0)
signal_strong = np.hstack([np.zeros(100), packet_strong, np.zeros(100)]) 

packet_weak, packet_weak_len = adsb.create_packet(ground_truth_weak, noise_level=0)
signal_weak = np.hstack([np.zeros(150), packet_weak, np.zeros(50)]) 

rx_signal = 10*signal_strong + 5*signal_weak

# 3. Decode
decoded_bits, corr_out, start_idx, preamble_start_index, signal_amp = adsb.decode(rx_signal, payload_len)

# 4. Validation
if np.array_equal(decoded_bits, ground_truth_strong):
    print(f"✅ Success: Decoded payload matches ground truth!\nExpected: {ground_truth_strong}\nGot:      {decoded_bits}")
else:
    print(f"❌ Mismatch.\nExpected: {ground_truth_strong}\nGot:      {decoded_bits}")

# 5. Subtract the received signal
print(f"Signal Amplitude: {signal_amp}")

packet_subtract, packet_subtract_len = adsb.create_packet(decoded_bits, noise_level=0)
signal_subtract = np.hstack([np.zeros(preamble_start_index), packet_subtract, np.zeros(200-preamble_start_index)])
rx_signal_subtracted = rx_signal - signal_amp*signal_subtract
decoded_bits_sub, corr_out_sub, start_idx_sub, preamble_start_index_sub, signal_amp_sub = adsb.decode(rx_signal_subtracted, payload_len)

if np.array_equal(decoded_bits_sub, ground_truth_weak):
    print(f"✅ Success: Secondary decoded payload matches ground truth!\nExpected: {ground_truth_weak}\nGot:      {decoded_bits_sub}")
else:
    print(f"❌ Mismatch on secondary message.\nExpected: {ground_truth_weak}\nGot:      {decoded_bits_sub}")

# 5. Visualization
t = np.arange(len(rx_signal)) / adsb.fs * 1e6
plt.figure(figsize=(10, 6))

plt.subplot(2,2,1)
plt.plot(t, rx_signal, label='Received Signal')
plt.plot(t, signal_amp*signal_subtract, marker="o")
plt.axvline(start_idx / adsb.fs * 1e6, color='r', linestyle='--', label='Payload Start')
plt.legend()
plt.title("Received ADS-B Signal")

plt.subplot(2,2,3)
plt.plot(t, corr_out, color='orange')
plt.title("Matched Filter Output")
plt.xlabel("Time (µs)")
plt.tight_layout()

plt.subplot(2,2,2)
plt.plot(t, rx_signal_subtracted)
plt.title("Signal After Subtracting Strong Message")
plt.axvline(start_idx_sub / adsb.fs * 1e6, color='r', linestyle='--', label='Payload Start')

plt.subplot(2,2,4)
plt.plot(t, corr_out_sub, color='orange')
plt.title("Subtracted Matched Filter Output")
plt.xlabel("Time (µs)")
plt.tight_layout()
plt.show()

