from matplotlib import pyplot as plt
import numpy as np
import adi
import iio
from scipy.signal import find_peaks
from scipy import signal

from typing import Tuple, Optional

class ADSBTransceiver:
    def __init__(self, fs: float = 12e6):
        self.fs = fs
        self.samples_per_half_us = int(0.5e-6 * fs)
        self.samples_per_bit = self.samples_per_half_us * 2
        
        # Pre-compute Preamble Components
        self.H = np.ones(self.samples_per_half_us)
        self.L = np.zeros(self.samples_per_half_us)
        self.bit_one = np.hstack([self.H, self.L])
        self.bit_zero = np.hstack([self.L, self.H])

        # Standard ADS-B Preamble: P, Z, P, Z, Z, Z, Z, P, Z, P ...
        self.preamble_seq = np.hstack([
            self.H, self.L, self.H, self.L, self.L, self.L, self.L, self.H, self.L, self.H, 
            self.L, self.L, self.L, self.L, self.L, self.L
        ])
        
        # Create 0 mean Template for Matched Filter (+0.75 for Pulse, -0.25 for Gap)
        # Note: We only template the active part of the preamble (first 5 us approx) to save compute
        On = 0.75*np.ones(self.samples_per_half_us)
        Off = -0.25 * np.ones(self.samples_per_half_us)
        self.template = np.hstack([
            On, Off, On, Off, Off, Off, Off, On, Off, On, Off, Off, Off, Off, Off, Off
        ])

        self.template_energy = np.sum(np.abs(self.template)**2)
        print(f"Template Energy: {self.template_energy}")

        self.tx_uris = []
        self.rx_uris = []

        # to be assigned later
        self.sdr_tx = None
        self.sdr_rx = None
        rx_data = None

    def create_packet(self, payload_bits: np.ndarray, noise_level: float = 0.0):
        """
        Generates a noisy ADS-B packet from bits using vectorization.
        """
        # Vectorized PPM Modulation
        # Create an empty array for the payload signal
        num_bits = len(payload_bits)
        payload_signal = np.zeros((num_bits, self.samples_per_bit))
        
        # Where bit is 1: Set first half high
        payload_signal[payload_bits == 1, :self.samples_per_half_us] = 1
        # Where bit is 0: Set second half high
        payload_signal[payload_bits == 0, self.samples_per_half_us:] = 1
        
        # Flatten to 1D array
        payload_flat = payload_signal.flatten()
        
        # Combine
        signal = np.hstack([self.preamble_seq, payload_flat])
        signal_len = len(signal)
        
        # Add Noise
        if noise_level > 0:
            signal += noise_level * np.random.randn(len(signal))
            
        return signal, signal_len

    def discover_radios(self):
        contexts = iio.scan_contexts()

        for uri, description in contexts.items():
            # Check for RX ID
            if "1044739659930006f9ff260083d7272600" in description: 
                self.rx_uris.append(uri)
                print(f"TX URI: {uri}")
            # Check for TX ID
            if "104473965993000121001b003d3529263c" in description:
                self.tx_uris.append(uri)
                print(f"RX URI: {uri}")

        if self.tx_uris and self.rx_uris:
            self.sdr_tx = adi.Pluto(self.tx_uris[0])
            self.sdr_rx = adi.Pluto(self.rx_uris[0])
            return True
            
        return False
    
    def discover_rx_radio(self):
        contexts = iio.scan_contexts()

        for uri, description in contexts.items():
            # Check for RX ID
            if "1044739659930006f9ff260083d7272600" in description: 
                self.rx_uris.append(uri)
                print(f"TX URI: {uri}")

        if self.rx_uris:
            self.sdr_rx = adi.Pluto(self.rx_uris[0])
            return True
            
        return False
    
    def configure_tx_radio(self, tx_lo, tx_gain):
        # 2. Configure Transmitter
        self.sdr_tx.tx_lo = int(tx_lo)
        self.sdr_tx.tx_hardwaregain_chan0 = tx_gain
        self.sdr_tx.sample_rate = int(self.fs)

    def configure_rx_radio(self, rx_lo, rx_buffer_size):
        # 3. Configure Receiver
        self.sdr_rx.rx_lo = int(rx_lo)
        self.sdr_rx.sample_rate = int(self.fs)
        self.sdr_rx.rx_buffer_size = rx_buffer_size  # Size of our "packet" window
        self.sdr_rx.gain_control_mode_chan0 = "fast_attack"

    
    def cyclic_transmit(self, tx_packet):
        self.sdr_tx.tx_cyclic_buffer = True # Repeat the packet so we don't miss it
        self.sdr_tx.tx(tx_packet)

    def receive_data(self):
        self.rx_data = self.sdr_rx.rx()

        return self.rx_data

    def clean_up(self):
        self.sdr_tx.tx_destroy_buffer()

    def detect_preamble_peaks(self, signal):
        # Matched Filter
        correlation = np.convolve(signal[0:len(signal)-120*self.samples_per_bit], self.template[::-1], 'same')

        # Check if peak filter value is above threshold
        mean_score = np.mean(correlation)
        std_score = np.std(correlation)
        dynamic_threshold = mean_score + (0.2 * std_score)

        # plt.plot(correlation)
        # plt.show()

        # 2. Define the minimum distance between peaks
        # An ADS-B preamble is ~8 microseconds long. 
        # Allowing packets to overlap but not preambles
        min_distance_samples = int(8e-6 * self.fs)

        # 3. Find the peaks
        peaks, properties = find_peaks(
            correlation, 
            height=dynamic_threshold, 
            distance=min_distance_samples
        )   

        heights = properties['peak_heights']

        # Find the indices that would put the heights in decreasing order
        sorted_indices = np.argsort(heights)[::-1]
        sorted_peak_indices = peaks[sorted_indices]
        sorted_peak_heights = heights[sorted_indices]
        sorted_signal_amps = sorted_peak_heights/self.template_energy

        return correlation, sorted_peak_indices, sorted_signal_amps

    def decode_payload(self, signal: np.ndarray, payload_len: int, peak_index: int) -> tuple[np.ndarray, int, int]:
        
        # 3. Synchronization
        # Adjust from peak (center of preamble) to end of preamble
        # In 'same' mode, the peak is offset by half the template length
        template_len = len(self.template)
        data_start_idx = peak_index + (template_len // 2)
        preamble_start_index = peak_index - (template_len // 2)
        
        # 4. Vectorized Bit Slicing
        # Calculate total samples needed
        total_data_samples = payload_len * self.samples_per_bit
        
        # Safety check for signal length
        if data_start_idx + total_data_samples > len(signal):
            raise ValueError("Signal too short to decode full payload.")
            
        # Extract only the data portion
        raw_data = signal[data_start_idx : data_start_idx + total_data_samples]
        
        # Reshape into a matrix: [Number of Bits, Samples Per Bit]
        reshaped_data = raw_data.reshape(payload_len, self.samples_per_bit)
        
        # -- MATCHED FILTER DECODING --
        # Project each bit's data onto the ideal bit templates using the dot product.
        # reshaped_data is (Bits, Samples). bit_one is (Samples,). 
        # The result is a 1D array of length (Bits,) containing the correlation scores.
        score_one = np.dot(reshaped_data, self.bit_one)
        score_zero = np.dot(reshaped_data, self.bit_zero)
        
        # Decision: True if score_one > score_zero, else False. Convert to int (1s and 0s)
        decoded_bits = (score_one > score_zero).astype(int)
        
        return decoded_bits, preamble_start_index, data_start_idx
    
    import numpy as np

    def estimate_optimal_amplitude(self, raw_signal, reconstructed_waveform):
        """
        Calculates the least squares amplitude estimate to scale a reconstructed 
        waveform to best match a raw signal.
        
        Args:
            raw_signal (np.ndarray): The isolated slice of the received signal.
            reconstructed_waveform (np.ndarray): The ideal synthetic template.
            
        Returns:
            float: The optimal amplitude scaling factor (alpha).
        """
        if len(raw_signal) != len(reconstructed_waveform):
            raise ValueError("Arrays must be the same dimension for OLS estimation.")
        
        reshape_raw = raw_signal.reshape((int(len(raw_signal)/self.samples_per_half_us), self.samples_per_half_us))
        reshape_reconstructed = reconstructed_waveform.reshape((int(len(reconstructed_waveform)/self.samples_per_half_us), self.samples_per_half_us))

        reshape_raw[:,0] = 0
        reshape_raw[:,-1] = 0
        reshape_reconstructed[:,0] = 0
        reshape_reconstructed[:,-1] = 0

        no_boundaries_raw = reshape_raw.flatten()
        no_boundaries_reconstructed = reshape_reconstructed.flatten()

        cross_corr = np.dot(no_boundaries_raw, no_boundaries_reconstructed)
        
        template_energy = np.dot(no_boundaries_reconstructed, no_boundaries_reconstructed)
        
        # Prevent division by zero
        if template_energy == 0:
            return 0.0
            
        optimal_amplitude = cross_corr / template_energy
        
        return optimal_amplitude

    
    def convert_payload_bits_to_str(self, bits: np.ndarray) -> str:
        num_rows = int(len(bits) / 8)
        # We reshape to (14, 8) so each row is one byte
        bytes_data = bits.reshape(num_rows, 8)
        
        # sum(bit * 2^index) to get powers_of_two = [128, 64, 32, 16, 8, 4, 2, 1]
        powers_of_two = 2**np.arange(7, -1, -1)
        byte_values = np.dot(bytes_data, powers_of_two)
        
        # '02X' ensures each byte is 2 chars wide, uppercase, with leading zeros
        hex_string = "".join(f"{int(b):02X}" for b in byte_values)
        
        return hex_string

    ## -- Depricated -- ##

    def decode(self, signal: np.ndarray, payload_len: int) -> Tuple[np.ndarray, np.ndarray, int, int, float]:
        """
        Detects preamble and decodes payload using vectorized operations.
        Returns: (decoded_bits, correlation_output, start_index)
        """
        # 1. Matched Filter (Convolution)
        # We flip the template to perform valid correlation using convolve
        correlation = np.convolve(signal, self.template[::-1], 'same')
        
        # 2. Peak Detection
        peak_index = np.argmax(correlation)

        signal_amp = np.max(correlation)/self.template_energy
        # 3. Synchronization
        # Adjust from peak (center of preamble) to end of preamble
        # In 'same' mode, the peak is offset by half the template length
        template_len = len(self.template)
        data_start_idx = peak_index + (template_len // 2)
        preamble_start_index = peak_index - (template_len // 2)
        
        # 4. Vectorized Bit Slicing
        # Calculate total samples needed
        total_data_samples = payload_len * self.samples_per_bit
        
        # Safety check for signal length
        if data_start_idx + total_data_samples > len(signal):
            raise ValueError("Signal too short to decode full payload.")
            
        # Extract only the data portion
        raw_data = signal[data_start_idx : data_start_idx + total_data_samples]
        
        # Reshape into a matrix: [Number of Bits, Samples Per Bit]
        reshaped_data = raw_data.reshape(payload_len, self.samples_per_bit)
        
        # -- MATCHED FILTER DECODING --
        # Project each bit's data onto the ideal bit templates using the dot product.
        # reshaped_data is (Bits, Samples). bit_one is (Samples,). 
        # The result is a 1D array of length (Bits,) containing the correlation scores.
        score_one = np.dot(reshaped_data, self.bit_one)
        score_zero = np.dot(reshaped_data, self.bit_zero)
        
        # Decision: True if score_one > score_zero, else False. Convert to int (1s and 0s)
        decoded_bits = (score_one > score_zero).astype(int)
        
        return decoded_bits, correlation, data_start_idx, preamble_start_index, signal_amp

    def bessel_low_pass_filter(self, data, cutoff_freq=5e6, order=4):
        """
        Applies a zero-phase low-pass Bessel filter to a signal.
        """
        # 1. Calculate the Nyquist frequency (half the sample rate)
        nyquist = 0.5 * self.fs
        
        # 2. Normalize the cutoff frequency (must be between 0 and 1)
        normalized_cutoff = cutoff_freq / nyquist
        
        # 3. Design the Bessel filter
        b, a = signal.bessel(N=order, Wn=normalized_cutoff, btype='low', analog=False)
        
        # 4. Apply the filter forward and backward for ZERO time delay
        smoothed_data = signal.filtfilt(b, a, data)
        
        return smoothed_data