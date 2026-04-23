import adi
import iio

class Radio:
    def __init__(self, fs: float = 12e6):
        self.fs = fs
        
        self.tx_uris = []
        self.rx_uris = []

        # to be assigned later
        self.sdr_tx = None
        self.sdr_rx = None
    
    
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