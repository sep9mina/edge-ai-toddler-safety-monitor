"""
溫度感測器（電腦端）：讀一個或多個 ESP32 + DHT11 送來的溫度，各自判斷是否「高溫」。

ESP32 每 2 秒送一行 JSON（韌體見 esp32/heat_monitor）：
  {"id":"5F0FF0","t":25.0,"h":60.0}   id = 晶片 MAC 末 6 碼，用來分辨不同感測器
  {"id":"5F0FF0","err":"read"}        DHT11 讀取失敗
  舊版韌體沒有 id：USB 來的當成 "USB"，Wi-Fi 來的以來源 IP 當 id。
感測器的顯示名稱（例如「電鍋」）由主程式在 UI 上設定，這裡只管 id。

兩種來源同時監聽，哪邊收到都可以：
  - USB 序列埠（自動尋找）
  - Wi-Fi：ESP32 在同一個 Wi-Fi 以 UDP 廣播到 4210 埠

每個感測器各自判斷高溫
  - 先收 BASELINE_SAMPLES 筆當作「平常溫度」
  - 比平常高 HOT_RISE °C 以上，或超過 HOT_ABSOLUTE °C → 高溫
  - 降回門檻以下 HOT_HYSTERESIS °C 才解除，避免在門檻附近來回閃爍
  - 超過 STALE_SECONDS 沒收到資料 → 狀態不明，不判定為高溫
"""
import json
import socket
import statistics
import threading
import time

try:
    import serial
    from serial.tools import list_ports
except ImportError:  # 沒裝 pyserial 時只用 Wi-Fi
    serial = None
    list_ports = None

BAUD = 115200
BASELINE_SAMPLES = 5
HOT_RISE = 5.0
HOT_ABSOLUTE = 45.0
HOT_HYSTERESIS = 1.0
STALE_SECONDS = 10.0
PROBE_SECONDS = 4.0      # 每個序列埠最多試幾秒，看會不會送出溫度資料
RECONNECT_SECONDS = 3.0
UDP_PORT = 4210          # 與 ESP32 韌體相同


class Sensor:
    """單一感測器的狀態與高溫判斷"""

    def __init__(self, sid):
        self.id = sid
        self.temp = None
        self.humidity = None
        self.baseline = None
        self.hot = False
        self.error = None
        self.via = None          # "USB" 或 "Wi-Fi"
        self._samples = []
        self._last_data = 0.0

    @property
    def fresh(self):
        return self.temp is not None and time.monotonic() - self._last_data < STALE_SECONDS

    @property
    def is_hot(self):
        """高溫中（資料過舊時一律回 False，不誤判）"""
        return self.hot and self.fresh

    def threshold(self):
        if self.baseline is None:
            return HOT_ABSOLUTE
        return min(self.baseline + HOT_RISE, HOT_ABSOLUTE)

    def update(self, t, h, via, now):
        self.temp, self.humidity, self.error, self.via = t, h, None, via
        self._last_data = now
        if self.baseline is None:
            self._samples.append(t)
            if len(self._samples) >= BASELINE_SAMPLES:
                self.baseline = statistics.median(self._samples)
        limit = self.threshold()
        self.hot = t >= (limit - HOT_HYSTERESIS if self.hot else limit)


class StoveMonitor:
    def __init__(self, port=None):
        self.port = port            # 指定序列埠；None = 自動尋找
        self.connected_port = None
        self.sensors = {}           # id → Sensor（依第一次出現的順序）
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None

    # ---- 對外狀態 ----
    def sensor_list(self):
        with self._lock:
            return list(self.sensors.values())

    def active_sensors(self):
        """最近有送資料的感測器"""
        return [s for s in self.sensor_list() if s.fresh]

    def hot_sensors(self):
        return [s for s in self.sensor_list() if s.is_hot]

    @property
    def any_hot(self):
        return bool(self.hot_sensors())

    # ---- 資料處理（不碰硬體，方便測試）----
    def feed_line(self, line, now=None, via="USB", peer=None):
        """處理一行資料；回傳有效溫度所屬的 Sensor，否則 None。"""
        now = time.monotonic() if now is None else now
        try:
            data = json.loads(line)
        except (ValueError, TypeError):
            return None
        if not isinstance(data, dict) or not ("t" in data or "err" in data):
            return None
        sid = str(data.get("id") or (peer if via == "Wi-Fi" and peer else "USB"))
        with self._lock:
            sensor = self.sensors.get(sid)
            if sensor is None:
                sensor = self.sensors[sid] = Sensor(sid)
        if "err" in data:
            sensor.error = str(data["err"])
            return None
        try:
            t, h = float(data["t"]), float(data["h"])
        except (KeyError, TypeError, ValueError):
            return None
        sensor.update(t, h, via, now)
        return sensor

    # ---- 背景接收 ----
    def start(self):
        if self._thread is None:
            if serial is not None:
                self._thread = threading.Thread(target=self._run_serial, daemon=True)
                self._thread.start()
            threading.Thread(target=self._run_udp, daemon=True).start()
        return self

    def stop(self):
        self._stop.set()

    def _run_udp(self):
        """Wi-Fi：收 ESP32 在同網段廣播的溫度 JSON。"""
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("", UDP_PORT))
        except OSError:
            return  # 埠被占用（例如開了兩個主程式）：只用 USB
        sock.settimeout(1.0)
        while not self._stop.is_set():
            try:
                data, addr = sock.recvfrom(256)
            except socket.timeout:
                continue
            except OSError:
                break
            self.feed_line(data.decode("utf-8", "ignore").strip(), via="Wi-Fi", peer=addr[0])
        sock.close()

    def _candidate_ports(self):
        if self.port:
            return [self.port]
        # USB 轉序列晶片（CP210x、CH340、FTDI 等）都有 VID；藍牙虛擬序列埠沒有，跳過
        return [p.device for p in list_ports.comports() if p.vid is not None]

    def _open_probe(self, device):
        """打開序列埠並等它送出溫度資料；不是 ESP32 溫度計就關掉回傳 None。"""
        try:
            ser = serial.Serial(device, BAUD, timeout=1)
        except (serial.SerialException, OSError):
            return None
        deadline = time.monotonic() + PROBE_SECONDS
        while time.monotonic() < deadline and not self._stop.is_set():
            try:
                line = ser.readline().decode("utf-8", "ignore").strip()
            except (serial.SerialException, OSError):
                break
            if line.startswith("{") and ('"t"' in line or '"err"' in line):
                self.feed_line(line, via="USB")
                return ser
        ser.close()
        return None

    def _run_serial(self):
        while not self._stop.is_set():
            ser = None
            for device in self._candidate_ports():
                ser = self._open_probe(device)
                if ser is not None:
                    self.connected_port = device
                    break
            if ser is None:
                self.connected_port = None
                self._stop.wait(RECONNECT_SECONDS)
                continue
            try:
                while not self._stop.is_set():
                    line = ser.readline().decode("utf-8", "ignore").strip()
                    if line:
                        self.feed_line(line, via="USB")
            except (serial.SerialException, OSError):
                pass  # 拔線：回到外圈重新尋找
            finally:
                ser.close()
                self.connected_port = None
