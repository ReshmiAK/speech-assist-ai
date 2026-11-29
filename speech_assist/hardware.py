"""Buzzer / LED feedback over serial (Arduino/ESP32) with a mock fallback."""
import time

# Protocol (1 byte): G=green(listening) Y=yellow(stammer) R=red+buzzer(emergency) O=all off

LABELS = {"G": "GREEN (listening)", "Y": "YELLOW (stammer)",
          "R": "RED + BUZZER (EMERGENCY)", "O": "OFF"}


class NullDevice:
    """Does nothing (used by the web demo, which has no LEDs or buzzer)."""

    def send(self, cmd: str):
        pass

    def close(self):
        pass


class MockDevice:
    def send(self, cmd: str):
        print(f"   [device] {LABELS.get(cmd, cmd)}")

    def close(self):
        pass


class SerialDevice:
    def __init__(self, port: str, baud: int):
        import serial
        self.ser = serial.Serial(port, baud, timeout=1)
        time.sleep(2)  # Arduino resets on connect

    def send(self, cmd: str):
        self.ser.write(cmd.encode())

    def close(self):
        try:
            self.send("O")
            self.ser.close()
        except Exception:
            pass


def open_device(port: str, baud: int):
    if port == "mock":
        return MockDevice()
    try:
        import serial.tools.list_ports as lp
        if port == "auto":
            ports = [p.device for p in lp.comports()]
            if not ports:
                print("No serial device found, using mock device.")
                return MockDevice()
            port = ports[0]
        dev = SerialDevice(port, baud)
        print(f"Connected to hardware on {port}")
        return dev
    except Exception as e:
        print(f"Could not open hardware ({e}); using mock device.")
        return MockDevice()
