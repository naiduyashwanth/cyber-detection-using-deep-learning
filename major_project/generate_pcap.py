import struct
import time
import random
import os

# PCAP Global Header Config
PCAP_GLOBAL_HEADER_FMT = '<IHHIIII'
PCAP_MAGIC_NUMBER = 0xa1b2c3d4
PCAP_VERSION_MAJOR = 2
PCAP_VERSION_MINOR = 4
PCAP_THISZONE = 0
PCAP_SIGFIGS = 0
PCAP_SNAPLEN = 65535
PCAP_NETWORK = 1  # Ethernet

# PCAP Packet Header Config
PCAP_PACKET_HEADER_FMT = '<IIII'

def create_pcap_header():
    return struct.pack(
        PCAP_GLOBAL_HEADER_FMT,
        PCAP_MAGIC_NUMBER,
        PCAP_VERSION_MAJOR,
        PCAP_VERSION_MINOR,
        PCAP_THISZONE,
        PCAP_SIGFIGS,
        PCAP_SNAPLEN,
        PCAP_NETWORK
    )

def create_dummy_packet():
    # Simulate a basic Ethernet IP TCP packet (approx 54 bytes minimum)
    # We will just fill it with random bytes for the demo "raw" view
    # In a real scenario, this would be a valid struct.
    
    timestamp = int(time.time())
    microsec = int(random.random() * 1000000)
    
    payload_len = random.randint(60, 1500)
    payload = os.urandom(payload_len)
    
    saved_len = len(payload)
    wire_len = len(payload)
    
    header = struct.pack(
        PCAP_PACKET_HEADER_FMT,
        timestamp,
        microsec,
        saved_len,
        wire_len
    )
    
    return header + payload

def generate_pcap(filename="demo_traffic.pcap", count=100):
    print(f"Generating {filename} with {count} packets...")
    with open(filename, 'wb') as f:
        # Write Global Header
        f.write(create_pcap_header())
        
        # Write Packets
        for _ in range(count):
            f.write(create_dummy_packet())
            
    print("Done.")

if __name__ == "__main__":
    generate_pcap(filename="major_project/demo.pcap", count=1000)
