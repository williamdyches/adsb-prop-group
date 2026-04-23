import adi
import numpy as np
import time
from ADSB_SDR_Testing.adsb import ADSBTransceiver
import iio
import matplotlib.pyplot as plt


adsb = ADSBTransceiver(fs=12e6)

# def find_my_plutos():
#     # 1. Scan for all available IIO contexts
#     contexts = iio.scan_contexts()
#     tx_uris = []
#     rx_uris = []

#     for uri, description in contexts.items():
#         #if "0456:b673" in description or "0456:b673" in uri:
#         # RX ID
#         if "1044739659930006f9ff260083d7272600" in description: 
#             rx_uris.append(uri)
#         # TX ID
#         if "104473965993000121001b003d3529263c" in description:
#             tx_uris.append(uri)

#     return tx_uris, rx_uris 

# tx_list, rx_list = find_my_plutos()

# if tx_list and rx_list:
#     print(f"\nSuccess! Found TX and RX")
#     sdr_tx = adi.Pluto(tx_list[0])
#     sdr_rx = adi.Pluto(rx_list[0])
#     print(f"TX URI: {tx_list[0]}")
#     print(f"RX URI: {tx_list[0]}")
# else:
#     print(f"\nOnly found {len(tx_list) + len(rx_list)} Pluto(s). Check connections.")

# # 2. Configure Transmitter
# sdr_tx.tx_lo = int(1090e6)
# sdr_tx.tx_hardwaregain_chan0 = -10
# sdr_tx.sample_rate = int(12e6)

# # 3. Configure Receiver
# sdr_rx.rx_lo = int(1090e6)
# sdr_rx.sample_rate = int(12e6)
# sdr_rx.rx_buffer_size = 10000  # Size of our "packet" window

# 4. Create a specific 1-packet signal (Barker Code / Preamble)
# A simple way to see a "packet" is to send a burst of a sine wave
t = np.arange(1000)
packet = np.exp(1j * 2 * np.pi * 0.01 * t) # A short 100kHz tone burst
packet *= 2**14 # Scale for hardware
# Pad with zeros so it's a distinct "burst"
tx_signal = np.concatenate([np.zeros(500), packet, np.zeros(500)])

# # 5. Execute: Transmit and Receive
# print("Starting transmission...")
# sdr_tx.tx_cyclic_buffer = True # Repeat the packet so we don't miss it
# sdr_tx.tx(tx_signal)

# print("Capturing 1 packet buffer...")
# time.sleep(0.1) # Let the buffers stabilize
# rx_data = sdr_rx.rx()

# # 6. Clean up
# sdr_tx.tx_destroy_buffer()

if adsb.discover_radios():
    print("Radios Discovered")
    adsb.configure_tx_radio(1090e6, 0)
    adsb.configure_rx_radio(1090e6, 10000)
    adsb.cyclic_transmit(tx_signal)

    time.sleep(0.1)

    rx_data = adsb.receive_data()
    adsb.clean_up()

    plt.plot(rx_data.real, label="I")
    plt.plot(rx_data.imag, label="Q")
    plt.title("Captured Single Packet Buffer")
    plt.legend()
    plt.show()
