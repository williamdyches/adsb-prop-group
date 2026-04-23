import numpy as np
import matplotlib.pyplot as plt
from ADSB_SDR_Testing.adsb import ADSBTransceiver
import pyModeS as pms

MODE_S_PAYLOAD_LEN = 112
MODE_S_PAYLOAD_LEN_SHORT = 56
adsb = ADSBTransceiver(fs=12e6)

# Load data from file
load_path_1s = r"C:\Users\willf\OneDrive - Georgia Institute of Technology\GT Classes\Propagation Group\ADSB_SDR_Testing\SDR_Data\raw_sdr_data.npy" 
load_path_100ms = r"C:\Users\willf\OneDrive - Georgia Institute of Technology\GT Classes\Propagation Group\ADSB_SDR_Testing\SDR_Data\raw_sdr_data_100ms.npy" 

print(f"Loading data from: {load_path_1s}")
raw_signal = np.load(load_path_1s)

print(f"Successfully loaded array of shape: {raw_signal.shape}")
print(f"Data type: {raw_signal.dtype}")

mag_squared_signal = np.abs(raw_signal)**2

# TODO: Take window of signal and set up message tracker 
window_signal = mag_squared_signal
sic_signal = window_signal

# Match filter window of data
correlation, sorted_peak_idxs, sorted_signal_amps = adsb.detect_preamble_peaks(sic_signal)
current_idx = 0
counter = 0
success_counter = 0
success_counter_nor = 0

while(current_idx < len(sorted_peak_idxs)):
    # Decode payload and validate CRC
    counter = counter+1
    payload_bits, raw_packet, preamble_start_index, preamble_end_index = adsb.decode_payload(sic_signal, MODE_S_PAYLOAD_LEN_SHORT, sorted_peak_idxs[current_idx])
    msg = adsb.convert_payload_bits_to_str(payload_bits)
    crc_check = pms.crc(msg)

    if (crc_check != 0):
        payload_bits, raw_packet, preamble_start_index, preamble_end_index = adsb.decode_payload(sic_signal, MODE_S_PAYLOAD_LEN, sorted_peak_idxs[current_idx])
        msg = adsb.convert_payload_bits_to_str(payload_bits)
        crc_check = pms.crc(msg)

    payload_bits_nor, raw_packet, preamble_start_index_nor, preamble_end_index_nor = adsb.decode_payload(window_signal, MODE_S_PAYLOAD_LEN_SHORT, sorted_peak_idxs[current_idx])
    msg_nor = adsb.convert_payload_bits_to_str(payload_bits_nor)
    crc_check_nor = pms.crc(msg_nor)
    
    if (crc_check_nor != 0):
        payload_bits_nor, raw_packet, preamble_start_index_nor, preamble_end_index_nor = adsb.decode_payload(window_signal, MODE_S_PAYLOAD_LEN, sorted_peak_idxs[current_idx])
        msg_nor = adsb.convert_payload_bits_to_str(payload_bits_nor)
        crc_check_nor = pms.crc(msg_nor)

    if (crc_check == 0):
        # Subtract the received signal
        packet_subtract, packet_subtract_len = adsb.create_packet(payload_bits, noise_level=0)
        packet_half_index = int(preamble_start_index + packet_subtract_len/2)
        packet_end_index = preamble_start_index + packet_subtract_len
        signal_subtract = np.hstack([np.zeros(preamble_start_index), packet_subtract, np.zeros(len(sic_signal)-packet_end_index)])
        pre_sub_signal = sic_signal

        estimated_pre_amp = adsb.estimate_optimal_amplitude(sic_signal[preamble_start_index:preamble_end_index], signal_subtract[preamble_start_index:preamble_end_index])
        estimated_packet_amp1 = adsb.estimate_optimal_amplitude(sic_signal[preamble_end_index:packet_half_index], signal_subtract[preamble_end_index:packet_half_index])
        estimated_packet_amp2 = adsb.estimate_optimal_amplitude(sic_signal[packet_half_index:packet_end_index], signal_subtract[packet_half_index:packet_end_index])

        signal_subtract[preamble_start_index:preamble_end_index] = signal_subtract[preamble_start_index:preamble_end_index]*estimated_pre_amp
        signal_subtract[preamble_end_index:packet_half_index] = signal_subtract[preamble_end_index:packet_half_index]*estimated_packet_amp1
        signal_subtract[packet_half_index:packet_end_index] = signal_subtract[packet_half_index:packet_end_index]*estimated_packet_amp2
        
        success_counter = success_counter + 1
        if (crc_check_nor == 0):
            success_counter_nor = success_counter_nor + 1
        else:
            print(f"CRC NOR: {crc_check_nor}, Payload: {msg_nor}")

        icao = pms.adsb.icao(msg)
        print(f"ICAO: {icao}, CRC SIC: {crc_check}, Payload: {msg}")
        # smoothed_subtract = adsb.bessel_low_pass_filter(signal_subtract)
        sic_signal = sic_signal - signal_subtract

        if (crc_check_nor != 0):
            plt.figure()
            plt.subplot(1,2,1)
            plt.plot(pre_sub_signal[preamble_start_index-100:packet_end_index+100], label="Initial Signal")
            plt.plot(signal_subtract[preamble_start_index-100:packet_end_index+100], label="Reconstructed Signal", marker='o')
            plt.legend()
            plt.xlabel('Sample Number')
            plt.ylabel('Amplitude')
            plt.title('Zoomed Signal Before Subtraction')


            plt.subplot(1,2,2)
            plt.plot(sic_signal[preamble_start_index-100:packet_end_index+100], label="Subtracted Signal")
            plt.legend()
            plt.xlabel('Sample Number')
            plt.ylabel('Amplitude')
            plt.title('Zoomed Signal After Subtraction')
            plt.show()

            plt.subplot(3,1,3)
            plt.plot(window_signal[preamble_start_index-100:packet_end_index+100])

        # CRC Passed, find new peaks on subtracted waveform
    if (crc_check == 0):
        correlation, sorted_peak_idxs, sorted_signal_amps = adsb.detect_preamble_peaks(sic_signal)
    else:
        # Try next largest peak
        current_idx = current_idx + 1
    
print(counter)
print(f"Successfully Decoded SIC: {success_counter}")
print(f"Successfully Decoded NOR: {success_counter_nor}")



