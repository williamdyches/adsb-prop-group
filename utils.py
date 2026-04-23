from scipy import signal
import numpy as np
from matplotlib import pyplot as plt


def bessel_low_pass_filter(data, sample_rate, cutoff_freq=3e6, order=4):
        """
        Applies a zero-phase low-pass Bessel filter to a signal.
        """
        # 1. Calculate the Nyquist frequency (half the sample rate)
        nyquist = 0.5 * sample_rate
        
        # 2. Normalize the cutoff frequency (must be between 0 and 1)
        normalized_cutoff = cutoff_freq / nyquist
        
        # 3. Design the Bessel filter
        b, a = signal.bessel(N=order, Wn=normalized_cutoff, btype='low', analog=False)
        
        # 4. Apply the filter forward and backward for ZERO time delay
        smoothed_data = signal.filtfilt(b, a, data)
        
        return smoothed_data
    
def plot_constellation(complex_array, title="I/Q Constellation Diagram"):
    """
    Plots the constellation diagram (I vs. Q) for an array of complex SDR data.
    """
    # Ensure the input is a NumPy array
    iq_data = np.asarray(complex_array)

    i_data = np.real(iq_data)
    q_data = np.imag(iq_data)
    
    # Create a time array (just an array of indices: 0, 1, 2... N)
    num_samples = len(iq_data)
    time_indices = np.arange(num_samples)
    
    # Set up the figure (made slightly wider to accommodate the colorbar)
    plt.figure(figsize=(8, 6))
    
    # 1. Draw the Trajectory Line (The "Path")
    # This connects sample N to sample N+1 with a faint grey line
    plt.plot(i_data, q_data, color='gray', alpha=0.3, linewidth=0.5, zorder=1)
    
    # 2. Draw the Scatter Points with a Colormap
    # 'viridis' goes from dark purple (start) to bright yellow (end)
    scatter = plt.scatter(i_data, q_data, c=time_indices, cmap='viridis', 
                        alpha=0.9, s=15, marker='o', zorder=2)
    
    # Draw the axes
    plt.axhline(0, color='black', linewidth=1, zorder=0)
    plt.axvline(0, color='black', linewidth=1, zorder=0)
    
    # Formatting
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.title(title)
    plt.xlabel("In-Phase (I)")
    plt.ylabel("Quadrature (Q)")
    
    # CRITICAL: Lock the aspect ratio
    plt.axis('equal')
    
    # 3. Add the Colorbar Legend
    cbar = plt.colorbar(scatter)
    cbar.set_label('Time (Sample Index)')
    
    plt.tight_layout()
    plt.show()

def convert_payload_bits_to_str(bits: np.ndarray) -> str:
        num_rows = int(len(bits) / 8)
        # We reshape to (14, 8) so each row is one byte
        bytes_data = bits.reshape(num_rows, 8)
        
        # sum(bit * 2^index) to get powers_of_two = [128, 64, 32, 16, 8, 4, 2, 1]
        powers_of_two = 2**np.arange(7, -1, -1)
        byte_values = np.dot(bytes_data, powers_of_two)
        
        # '02X' ensures each byte is 2 chars wide, uppercase, with leading zeros
        hex_string = "".join(f"{int(b):02X}" for b in byte_values)
        
        return hex_string