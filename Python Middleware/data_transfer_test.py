import serial
import time
import struct
import statistics
from datetime import datetime
from collections import Counter

# ============================================================
# CONFIGURATION
# ============================================================

# configuring time for calculation of total time period
start_time = time.perf_counter()

CYTON_PORT = "/dev/cu.usbserial-D200QV62"
PORTENTA_PORT = "/dev/cu.usbmodem1201"

BAUD = 115200

PACKET_SIZE = 33
START_BYTE = 0xA0

REAL_CHANNELS = 16
MODEL_CHANNELS = 60
WINDOW_SIZE = 151

MODEL_INPUT_SIZE = WINDOW_SIZE * MODEL_CHANNELS  # 9060
MAGIC_HEADER = b"WIN1"

LOG_FILE = "log.txt"
SAVE_RAW_PREVIEW_COUNT = 10

predictions = []

# saved_windows = []
# MAX_WINDOWS_TO_SAVE = 10
# SAVE_FILE = "sample_windows.bin"

# ============================================================
# SERIAL SETUP
# ============================================================

def open_serial_connection(port, baud, name):
    print(f"[INFO] Opening {name} on {port}...")
    ser = serial.Serial(port, baud, timeout=1)
    time.sleep(2)
    print(f"[INFO] {name} connected.")
    return ser


def start_cyton_streaming(ser):
    ser.write(b"v")
    time.sleep(1)

    ser.write(b"C")
    time.sleep(1)

    ser.write(b"b")
    time.sleep(1)

    print("[INFO] Cyton streaming started.")


# ============================================================
# PORTENTA COMMUNICATION
# ============================================================

def wait_for_portenta_ready(portenta_ser):
    print("[INFO] Waiting for Portenta...")

    while True:
        line = portenta_ser.readline().decode(errors="ignore").strip()

        if line:
            print("[PORTENTA]", line)

        if line in ["PORTENTA_READY", "READY"]:
            print("[INFO] Portenta is ready.")
            return


def send_window_to_portenta(portenta_ser, flattened):
    if len(flattened) != MODEL_INPUT_SIZE:
        raise ValueError(f"Expected {MODEL_INPUT_SIZE} values, got {len(flattened)}")

    print("[INFO] Sending window to Portenta...")

    data_bytes = struct.pack("<" + "f" * len(flattened), *flattened)

    portenta_ser.write(MAGIC_HEADER)
    portenta_ser.write(struct.pack("<I", len(flattened)))
    portenta_ser.write(data_bytes)

    print("[INFO] Window sent.")


def read_portenta_response(portenta_ser):
    print("[INFO] Waiting for Portenta response...")
    response_lines = []

    while True:
        line = portenta_ser.readline().decode(errors="ignore").strip()

        if line:
            print("[PORTENTA]", line)
            response_lines.append(line)
            if "Predicted" in line:
                prediction = line.split(" ")[-1]
                predictions.append(prediction)

        if line == "READY":
            print("[INFO] Portenta finished processing.")
            return response_lines


# ============================================================
# PACKET READING
# ============================================================

def read_synced_packet(ser):
    while True:
        first = ser.read(1)

        if len(first) == 0:
            continue

        if first[0] != START_BYTE:
            continue

        rest = ser.read(PACKET_SIZE - 1)

        if len(rest) != PACKET_SIZE - 1:
            continue

        packet = first + rest

        if is_valid_packet(packet):
            return packet


def is_valid_packet(packet):
    if len(packet) != PACKET_SIZE:
        return False

    if packet[0] != START_BYTE:
        return False

    if (packet[-1] & 0xF0) != 0xC0:
        return False

    return True


# ============================================================
# CHANNEL EXTRACTION
# ============================================================

def decode_24bit_signed(b1, b2, b3):
    value = (b1 << 16) | (b2 << 8) | b3

    if value & 0x800000:
        value -= 0x1000000

    return value


def extract_8_channels(packet):
    channels = []

    for ch in range(8):
        base = 2 + ch * 3

        raw_value = decode_24bit_signed(
            packet[base],
            packet[base + 1],
            packet[base + 2]
        )

        channels.append(float(raw_value))

    return channels


# ============================================================
# PACKET MERGING
# ============================================================

def get_logical_sample_number(packet):
    return packet[1] + 1


def is_first_half_packet(packet):
    logical_sample = get_logical_sample_number(packet)
    return logical_sample % 2 == 1


def merge_packets(first_half, second_half):
    return first_half + second_half


# ============================================================
# WINDOW CREATION
# ============================================================

def pad_16_to_60_channels(sample_16):
    if len(sample_16) != REAL_CHANNELS:
        raise ValueError("Expected 16 real channels.")

    return sample_16 + [0.0] * (MODEL_CHANNELS - REAL_CHANNELS)


def add_sample_to_window(window_buffer, sample_16):
    padded_sample = pad_16_to_60_channels(sample_16)
    window_buffer.append(padded_sample)


def is_window_complete(window_buffer):
    return len(window_buffer) >= WINDOW_SIZE


# ============================================================
# FLATTENING
# ============================================================

def flatten_window_time_major(window_buffer):
    flattened = []

    for time_step in range(WINDOW_SIZE):
        for ch in range(MODEL_CHANNELS):
            flattened.append(window_buffer[time_step][ch])

    return flattened


# ============================================================
# LOGGING
# ============================================================

def get_timestamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def calculate_signal_stats(flattened):
    return {
        "mean": statistics.mean(flattened),
        "std": statistics.stdev(flattened) if len(flattened) > 1 else 0,
        "min": min(flattened),
        "max": max(flattened),
    }

def majority_vote(predictions):
    votes = Counter(predictions)
    final_prediction = votes.most_common(1)[0][0]
    return final_prediction, votes


def log_window_metadata(
    log_file,
    window_id,
    window_start_time,
    window_end_time,
    flattened,
    skipped_samples,
    build_time_ms,
    send_time_ms,
    portenta_response_lines=None
):
    stats = calculate_signal_stats(flattened)

    with open(log_file, "a") as f:
        f.write("=" * 70 + "\n")
        f.write(f"WINDOW_ID: {window_id}\n")
        f.write(f"START_TIME: {window_start_time}\n")
        f.write(f"END_TIME: {window_end_time}\n\n")

        f.write(f"SAMPLES_PER_WINDOW: {WINDOW_SIZE}\n")
        f.write(f"REAL_CHANNELS: {REAL_CHANNELS}\n")
        f.write(f"MODEL_CHANNELS_AFTER_PADDING: {MODEL_CHANNELS}\n")
        f.write(f"FLATTENED_SIZE: {len(flattened)}\n\n")

        f.write("SIGNAL_STATS:\n")
        f.write(f"  MEAN: {stats['mean']:.4f}\n")
        f.write(f"  STD: {stats['std']:.4f}\n")
        f.write(f"  MIN: {stats['min']:.4f}\n")
        f.write(f"  MAX: {stats['max']:.4f}\n\n")

        f.write("DATA_QUALITY:\n")
        f.write(f"  SKIPPED_SAMPLES: {skipped_samples}\n\n")

        f.write("PERFORMANCE:\n")
        f.write(f"  WINDOW_BUILD_TIME_MS: {build_time_ms:.2f}\n")
        f.write(f"  SEND_TIME_MS: {send_time_ms:.2f}\n\n")

        f.write("FIRST_VALUES_PREVIEW:\n")
        f.write(str(flattened[:SAVE_RAW_PREVIEW_COUNT]) + "\n\n")

        if portenta_response_lines:
            f.write("PORTENTA_RESPONSE:\n")
            for line in portenta_response_lines:
                f.write(f"  {line}\n")

        f.write("=" * 70 + "\n\n")


def final_outcome_log():
    final_prediction, votes = majority_vote(predictions)
    print(f"Votes: {votes}")
    print(f"Final prediction: {final_prediction}")

    end_time = time.perf_counter()
    total_time_sec = end_time - start_time
    total_time_microsec = total_time_sec * 1_000_000

    # write final prediction to log
    with open(LOG_FILE, "a") as f:
        f.write("\n" + "=" * 70 + "\n")
        f.write("FINAL PREDICTION:\n")
        f.write(f"Votes: {votes}\n")
        f.write(f"Final prediction: {final_prediction}\n")
        f.write(f"Total time in seconds: {total_time_sec:.2f} seconds\n")
        f.write(f"Total time in microseconds: {total_time_microsec:.0f} microseconds\n")
        f.write(f"Average time per window: {total_time_sec / len(predictions):.2f} seconds\n")
        f.write("=" * 70 + "\n\n")


# def save_windows_to_binary(file_path, windows):
#     """
#     Save multiple flattened windows into a binary file.

#     Format:
#     For each window:
#     [uint32 length] + [float32 * length]
#     """
#     import struct

#     with open(file_path, "wb") as f:
#         for idx, window in enumerate(windows):
#             if len(window) != MODEL_INPUT_SIZE:
#                 raise ValueError(f"Window {idx} has incorrect size.")

#             # Write length (uint32)
#             f.write(struct.pack("<I", len(window)))

#             # Write float data
#             f.write(struct.pack("<" + "f" * len(window), *window))

#     print(f"[INFO] Saved {len(windows)} windows to {file_path}")


# ============================================================
# DEBUG PRINTING
# ============================================================

def print_merged_sample(sample_16, sample_index):
    print(f"\n[MERGED SAMPLE] #{sample_index}")

    for i, value in enumerate(sample_16, start=1):
        print(f"Ch{i:02d}: {value}")

    print("-" * 50)


def print_window_summary(window_buffer, flattened):
    print("\n" + "=" * 60)
    print("[WINDOW COMPLETE]")
    print(f"Window samples: {len(window_buffer)}")
    print(f"Channels per sample after padding: {len(window_buffer[0])}")
    print(f"Flattened length: {len(flattened)}")
    print("First 10 flattened values:")
    print(flattened[:10])
    print("=" * 60 + "\n")


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():
    cyton_ser = open_serial_connection(CYTON_PORT, BAUD, "Cyton Dongle")
    portenta_ser = open_serial_connection(PORTENTA_PORT, BAUD, "Portenta")

    start_cyton_streaming(cyton_ser)
    wait_for_portenta_ready(portenta_ser)

    window_buffer = []
    first_half = None
    merged_sample_count = 0
    window_id = 0
    skipped_samples = 0

    window_start_time = None
    window_start_perf = None

    try:
        while True:
            packet = read_synced_packet(cyton_ser)
            channels_8 = extract_8_channels(packet)

            if is_first_half_packet(packet):
                first_half = channels_8

            else:
                if first_half is None:
                    print("[WARN] Second-half packet received without first half. Skipping sample.")
                    skipped_samples += 1
                    continue

                sample_16 = merge_packets(first_half, channels_8)
                first_half = None

                merged_sample_count += 1

                if merged_sample_count <= 3:
                    print_merged_sample(sample_16, merged_sample_count)

                if len(window_buffer) == 0:
                    window_start_time = get_timestamp()
                    window_start_perf = time.perf_counter()

                add_sample_to_window(window_buffer, sample_16)

                print(f"[WINDOW] Progress: {len(window_buffer)} / {WINDOW_SIZE}")

                if is_window_complete(window_buffer):
                    window_id += 1

                    window_end_time = get_timestamp()
                    build_time_ms = (time.perf_counter() - window_start_perf) * 1000

                    flattened = flatten_window_time_major(window_buffer)

                    print_window_summary(window_buffer, flattened)

                    send_start = time.perf_counter()
                    send_window_to_portenta(portenta_ser, flattened)
                    send_time_ms = (time.perf_counter() - send_start) * 1000

                    portenta_lines = read_portenta_response(portenta_ser)

                    log_window_metadata(
                        LOG_FILE,
                        window_id,
                        window_start_time,
                        window_end_time,
                        flattened,
                        skipped_samples,
                        build_time_ms,
                        send_time_ms,
                        portenta_lines
                    )

                    print(f"[INFO] Window {window_id} logged to {LOG_FILE}\n")

                    # save_windows_to_binary(SAVE_FILE, [flattened])

                    window_buffer = []
                    skipped_samples = 0
                    window_start_time = None
                    window_start_perf = None

                    if window_id >= 288:
                        print("[INFO] Collected 5 windows. Stopping.")
                        final_outcome_log()
                        break

    except KeyboardInterrupt:
        print("\n[INFO] Stopping stream...")

        cyton_ser.write(b"s")
        cyton_ser.close()
        portenta_ser.close()

        print("[INFO] Serial connections closed.")

        final_outcome_log()

if __name__ == "__main__":
    main()