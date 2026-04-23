import numpy as np
import matplotlib.pyplot as plt
from adsb import ADSB
from radio import Radio
import utils
import pyModeS as pms


MODE_S_PAYLOAD_LEN = 112
MODE_S_PAYLOAD_LEN_SHORT = 56
SAMPLE_RATE = 12e6
adsb = ADSB(SAMPLE_RATE)
radio = Radio(SAMPLE_RATE)


# Load data from file
load_path_2s = r"C:\Users\willf\OneDrive - Georgia Institute of Technology\GT Classes\Propagation Group\ADSB_SDR_Testing\SDR_Data\raw_sdr_data_2s.npy" 
load_path_1s = r"C:\Users\willf\OneDrive - Georgia Institute of Technology\GT Classes\Propagation Group\ADSB_SDR_Testing\SDR_Data\raw_sdr_data.npy" 
load_path_100ms = r"C:\Users\willf\OneDrive - Georgia Institute of Technology\GT Classes\Propagation Group\ADSB_SDR_Testing\SDR_Data\raw_sdr_data_100ms.npy"
load_path_ideal = r"C:\Users\willf\OneDrive - Georgia Institute of Technology\GT Classes\Propagation Group\ADSB_SDR_Testing\SDR_Data\ideal_interfering_packets.npy" 

print(f"Loading data from: {load_path_1s}")
raw_signal = np.load(load_path_1s)

iq_signal = raw_signal.copy()

print(f"Successfully loaded array of shape: {raw_signal.shape}")
print(f"Data type: {raw_signal.dtype}")

mag_squared_signal = np.abs(raw_signal)**2
mag_squared_signal = utils.bessel_low_pass_filter(mag_squared_signal, SAMPLE_RATE, 3.5e6, 4)

# TODO: Take window of signal and set up message tracker 
window_signal = mag_squared_signal
sic_signal = window_signal.copy()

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
    msg = utils.convert_payload_bits_to_str(payload_bits)
    crc_check = pms.crc(msg)

    if (crc_check != 0):
        payload_bits, raw_packet, preamble_start_index, preamble_end_index = adsb.decode_payload(sic_signal, MODE_S_PAYLOAD_LEN, sorted_peak_idxs[current_idx])
        msg = utils.convert_payload_bits_to_str(payload_bits)
        crc_check = pms.crc(msg)

    payload_bits_nor, raw_packet_nor, preamble_start_index_nor, preamble_end_index_nor = adsb.decode_payload(window_signal, MODE_S_PAYLOAD_LEN_SHORT, sorted_peak_idxs[current_idx])
    msg_nor = utils.convert_payload_bits_to_str(payload_bits_nor)
    crc_check_nor = pms.crc(msg_nor)
    
    if (crc_check_nor != 0):
        payload_bits_nor, raw_packet_nor, preamble_start_index_nor, preamble_end_index_nor = adsb.decode_payload(window_signal, MODE_S_PAYLOAD_LEN, sorted_peak_idxs[current_idx])
        msg_nor = utils.convert_payload_bits_to_str(payload_bits_nor)
        crc_check_nor = pms.crc(msg_nor)

    if (crc_check == 0):
        # Subtract the received signal
        packet_subtract, packet_subtract_len = adsb.create_packet(payload_bits, noise_level=0)
        pre_sub_packet = sic_signal[preamble_start_index:preamble_start_index+len(packet_subtract)].copy()

        divide_index = len(packet_subtract)//3
        final_packet_subtract = adsb.generate_subtraction_template(raw_packet, packet_subtract, 41, 240)
        # first_packet_subtract = adsb.generate_subtraction_template(raw_packet[:divide_index], packet_subtract[:divide_index], 31)
        # second_packet_subtract = adsb.generate_subtraction_template(raw_packet[divide_index:], packet_subtract[divide_index:], 31)
        # final_packet_subtract = np.hstack([first_packet_subtract, second_packet_subtract])
        # signal_subtract = np.hstack([np.zeros(preamble_start_index), packet_subtract, np.zeros(len(sic_signal)-(preamble_start_index+len(final_packet_subtract)))])
        sic_signal[preamble_start_index:preamble_start_index+len(final_packet_subtract)] -= final_packet_subtract
        # sic_signal = sic_signal - signal_subtract

        success_counter = success_counter + 1
        if (crc_check_nor == 0):
            success_counter_nor = success_counter_nor + 1
        else:
            print(f"CRC NOR: {crc_check_nor}, Payload: {msg_nor}")

        icao = pms.adsb.icao(msg)
        print(f"ICAO: {icao}, CRC SIC: {crc_check}, Payload: {msg}")
        # smoothed_subtract = utils.bessel_low_pass_filter(signal_subtract)
        

        if (crc_check_nor != 0 or True):
            # utils.plot_constellation(iq_signal[preamble_start_index:preamble_start_index+96*3]) #+len(final_packet_subtract)
            plt.figure()
            plt.subplot(3,1,1)
            plt.plot(window_signal[preamble_start_index:preamble_start_index+len(final_packet_subtract)])
            plt.title('Signal Without SIC')

            plt.subplot(3,1,2)
            plt.plot(pre_sub_packet, label="Initial Signal")
            plt.plot(final_packet_subtract, label="Reconstructed Signal", linestyle="--", marker='o')
            plt.legend()
            plt.ylabel('Amplitude')
            plt.title('Signal Before Subtraction')

            plt.subplot(3,1,3)
            plt.plot(sic_signal[preamble_start_index:preamble_start_index+len(final_packet_subtract)], label="Subtracted Signal")
            plt.legend()
            plt.ylabel('Amplitude')
            plt.title('Signal After Subtraction')
            plt.show()


        # CRC Passed, find new peaks on subtracted waveform
    if (crc_check == 0):
        correlation, sorted_peak_idxs, sorted_signal_amps = adsb.detect_preamble_peaks(sic_signal)
    else:
        # Try next largest peak
        current_idx = current_idx + 1
    
print(counter)
print(f"Successfully Decoded SIC: {success_counter}")
print(f"Successfully Decoded NOR: {success_counter_nor}")



