"""
PyQt5 圖形介面整合版 － 操作者面板版 + 目標顏色特徵自動重連（Re-ID）
功能：
  - YOLO11n + ByteTrack 人物追蹤
  - 滑鼠鎖定目標幼童
  - HSV 顏色特徵萃取（小孩出鏡再進來時，自動比對衣服顏色重連目標 ID）
  - 矩形 / 多邊形危險警戒區與腳點判定
  - 區域類型可切換：危險區（進入就警報）/ 安全區（離開就警報）
  - 支援實體 Webcam 與 IP 串流來源
  - 媽媽預錄語音防抖動警報
  - 可同時鎖定多位幼童
  - 家長視訊回撥：警報附通話連結，家長點開後媽媽的臉出現在家中螢幕
"""

import html
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from urllib.parse import quote

import requests

import cv2
import numpy as np
from ultralytics import YOLO

from stream_reader import LatestFrameReader, open_capture

from PyQt5.QtCore import QSettings, Qt, QTimer, QUrl
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtMultimedia import QMediaContent, QMediaPlayer
from PyQt5.QtWidgets import (
    QAction,
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

# ---- 物件類別常數 ----
PERSON_CLASS_ID = 0
TEDDY_CLASS_ID = 77             # COCO：teddy bear（比賽展示用泰迪熊代替幼童）
DEMO_CLASS_IDS = [PERSON_CLASS_ID, TEDDY_CLASS_ID]  # 展示模式偵測的類別（玩偶若被辨識成別類，把編號加進來）

COLOR_TARGET = (0, 0, 255)      # 紅色：鎖定的目標(幼童/玩偶)
# 多位幼童時每位用不同顏色（BGR）：紅、橘、紫、粉紅、深藍
TARGET_COLORS = [(0, 0, 255), (0, 140, 255), (200, 0, 160), (180, 105, 255), (160, 60, 0)]
TARGET_NAMES = "ABCDEFGHIJ"
COLOR_OTHER = (0, 255, 0)       # 綠色：其他被偵測到的人
COLOR_OBJECT = (160, 160, 160)  # 灰色：展示模式下的其他物體
COLOR_ZONE = (0, 255, 255)      # 黃色：警戒區（危險區模式）
COLOR_SAFE_ZONE = (255, 200, 0) # 淺藍色：安全區模式
COLOR_FOOT = (255, 0, 255)      # 洋紅色：腳點標記

# ---- 區域類型 ----
ZONE_MODE_DANGER = "danger"     # 危險區：幼童「進入」區域就警報
ZONE_MODE_SAFE = "safe"         # 安全區：幼童「離開」區域就警報

MODEL_NAME = "yolo11n.pt"
# 推論輸入尺寸：本機無 CUDA 只能用 CPU，640 每幀約 78ms 會拖慢介面；416 約 52ms，辨識幼童仍足夠
INFER_IMGSZ = 416
DETECT_CONF = 0.25              # 一般模式信心門檻（YOLO 預設值）
DEMO_DETECT_CONF = 0.15         # 展示模式：娃娃的信心分數通常偏低，放寬才抓得到
TRACKER_CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bytetrack_custom.yaml")

# ---- 語音警報參數 ----
ALERT_ENTER_FRAMES = 4          # 連續幾幀在警戒區內才觸發語音
ALERT_LEAVE_FRAMES = 10         # 連續幾幀不在警戒區才算離開
ALERT_REPLAY_SECONDS = 1.0      # 重複播放間隔
DEFAULT_AUDIO_NAMES = ("mom_voice.wav", "mom_voice.mp3")

# ---------------------------------------------------------------------------
# 家長端 Discord 推播模組
# ---------------------------------------------------------------------------
# 預設網址（Demo 用）；使用者可從選單「設定 → Discord 通知網址」改成自己的，存在本機不進程式碼
DISCORD_WEBHOOK_URL = "https://discord.com/api/webhooks/1557385801170559076/MUWJ4qb4wzEyAyrr9KsT_QIFDzsv2psQu2vUCYro1axcxTWv7Xzo8DoFn4XFPd2HQQCV"
DISCORD_NOTIFY_COOLDOWN = 30.0  # 預設：危險持續時，每 30 秒提醒家長一次（原本 5 秒太頻繁），可從「設定」調整
DISCORD_COOLDOWN_RANGE = (5, 600)
_notify_cooldown = DISCORD_NOTIFY_COOLDOWN
_last_discord_notify_time = 0.0
_active_webhook_url = DISCORD_WEBHOOK_URL  # 目前實際使用的網址


def set_webhook_url(url):
  global _active_webhook_url
  _active_webhook_url = url or DISCORD_WEBHOOK_URL


def set_notify_cooldown(seconds):
  global _notify_cooldown
  _notify_cooldown = float(seconds)


def send_discord_test(url):
  """送一則純文字測試訊息，回傳 (成功與否, 說明)"""
  try:
    r = requests.post(url, data={"content": "✅ 寶寶守護系統：Discord 通知連線測試成功"}, timeout=5)
    if r.status_code in (200, 204):
      return True, "測試訊息已送出，請到 Discord 頻道確認"
    return False, f"Discord 回應錯誤（HTTP {r.status_code}），請確認網址是否正確"
  except Exception as e:
    return False, f"無法連線至 Discord：{e}"


def _discord_worker(img_path, child_desc, zone_mode, call_url, event_time):
  """在背景執行緒中傳送，保證主畫面完全不掉幀。"""
  try:
    event = "已離開安全區" if zone_mode == ZONE_MODE_SAFE else "已進入危險警戒區"
    # 標上事件發生時間，家長才分得出是新的還是舊的警報
    content = (f"🚨 **【即時危險警報】**\n🕒 發生時間：{event_time}\n"
               f"偵測到{child_desc}{event}！請立即確認現場狀況！")
    if call_url:
      content += f"\n📞 點此與家中視訊，親自把寶寶叫回來：{call_url}"
    payload = {"content": content}
    with open(img_path, "rb") as f:
      files = {"file": (os.path.basename(img_path), f, "image/jpeg")}
      r = requests.post(_active_webhook_url, data=payload, files=files, timeout=5)
    if r.status_code not in (200, 204):
      print(f"⚠️ [通知失敗] Discord 回應 HTTP {r.status_code}：{r.text[:100]}")
      return
    print(f"[通知成功] 已發送即時危險截圖至 Discord ({child_desc})")
  except Exception as e:
    print(f"⚠️ [通知失敗] 無法連線至 Discord: {e}")


def send_parent_alert(frame, child_desc, zone_mode=ZONE_MODE_DANGER, call_url=None):
  """觸發推播：儲存標記當下的現場截圖並啟動背景發送。有實際送出回傳 True（冷卻中回傳 False）。"""
  global _last_discord_notify_time
  now = time.monotonic()
  if now - _last_discord_notify_time < _notify_cooldown:
    return False

  _last_discord_notify_time = now
  os.makedirs("snapshots", exist_ok=True)
  img_filename = f"snapshots/alert_{int(time.time())}.jpg"
  cv2.imwrite(img_filename, frame)

  # 開啟背景執行緒發送
  weekday = "一二三四五六日"[time.localtime().tm_wday]
  event_time = time.strftime(f"%Y/%m/%d（{weekday}）%H:%M:%S")  # 警報觸發當下的時間，不是送達時間
  t = threading.Thread(
      target=_discord_worker, args=(img_filename, child_desc, zone_mode, call_url, event_time), daemon=True
  )
  t.start()
  return True


# ---------------------------------------------------------------------------
# 家長視訊回撥模組（Jitsi Meet）
# ---------------------------------------------------------------------------
# 流程：警報觸發 → Discord 訊息附上通話連結，同時家中電腦自動全螢幕開啟同一個通話房間
#       → 家長在手機點連結加入 → 媽媽的臉與聲音出現在家中螢幕，直接把小孩叫回來
# meet.jit.si 自 2026 起要求有人登入當主持人才能開會，家中端會卡在「等待主持人」；
# meet.ffmuc.net（慕尼黑 Freifunk 社群伺服器）不需登入，實測家中端與手機可直接接通
DEFAULT_CALL_SERVER = "https://meet.ffmuc.net"
# 警報自動開啟的通話：所有幼童都在畫面上且連續這麼多秒沒有危險，才自動關閉（避免一閃而過就關掉）
CALL_AUTO_CLOSE_SAFE_SECONDS = 3.0
# 家中通話視窗開 Chrome 除錯介面（只限本機 127.0.0.1），每秒讀 Jitsi 的「其他參與者人數」，
# 用來判斷媽媽加入了沒：沒加入前預錄語音持續重播，加入後立刻停
CALL_DEBUG_PORT = 9235
_HAS_WEBSOCKET = importlib.util.find_spec("websocket") is not None
_JITSI_REMOTE_COUNT_JS = """(() => {
  try {
    const s = APP.store.getState()['features/base/participants'];
    if (s && s.remote) return s.remote.size;
  } catch (e) {}
  return -1;
})()"""


def jitsi_remote_count(room, page_id_holder):
  """回傳家中通話頁面上「其他參與者」人數；讀不到回傳 None。page_id_holder 用來記住家中端分頁
  （Jitsi 載入後會清掉網址參數，只能靠第一次看到的分頁 ID 認）。"""
  import urllib.request
  import websocket  # websocket-client
  pages = json.load(urllib.request.urlopen(f"http://127.0.0.1:{CALL_DEBUG_PORT}/json", timeout=2))
  pages = [p for p in pages if p.get("type") == "page" and room.lower() in p.get("url", "").lower()]
  if page_id_holder[0] is None and pages:
    page_id_holder[0] = pages[0]["id"]
  page = next((p for p in pages if p["id"] == page_id_holder[0]), None)
  if page is None:
    return None
  ws = websocket.create_connection(page["webSocketDebuggerUrl"], timeout=3, suppress_origin=True)
  try:
    ws.send(json.dumps({"id": 1, "method": "Runtime.evaluate",
                        "params": {"expression": _JITSI_REMOTE_COUNT_JS, "returnByValue": True}}))
    while True:
      msg = json.loads(ws.recv())
      if msg.get("id") == 1:
        value = msg.get("result", {}).get("result", {}).get("value")
        return value if isinstance(value, int) and value >= 0 else None
  finally:
    ws.close()


def new_call_room():
  # 房間名稱帶亂數，避免被陌生人猜到
  return "BaoBaoHome-" + uuid.uuid4().hex[:16]


def _jitsi_url(server, room, display_name, extra):
  name = quote(json.dumps(display_name, ensure_ascii=False))
  return f"{server.rstrip('/')}/{room}#userInfo.displayName={name}&" + "&".join(extra)


def call_url_for_parent(server, room):
  # disableDeepLinking：手機直接用瀏覽器加入，不強制下載 App
  return _jitsi_url(server, room, "媽媽", ["config.disableDeepLinking=true"])


def call_url_for_home(server, room):
  # 家中端：跳過進入前的確認頁，一開就有畫面與聲音
  return _jitsi_url(server, room, "寶寶家", [
      "config.prejoinConfig.enabled=false",
      "config.prejoinPageEnabled=false",
      "config.startWithAudioMuted=false",
      "config.startWithVideoMuted=false",
  ])


def find_chromium_browser():
  """找 Chrome / Edge，用來開無邊框全螢幕通話視窗；找不到回傳 None。"""
  for env in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
    base = os.environ.get(env)
    if not base:
      continue
    for rel in (("Google", "Chrome", "Application", "chrome.exe"),
                ("Microsoft", "Edge", "Application", "msedge.exe")):
      path = os.path.join(base, *rel)
      if os.path.isfile(path):
        return path
  for name in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge"):
    path = shutil.which(name)
    if path:
      return path
  return None


# ---- 左右分割視窗（Windows）：通話視窗放左半、操作介面放右半 ----
# Chrome 的 --window-size 在高 DPI 螢幕上換算不準（實測 125% 縮放下 600x400 變成 946x631），
# 所以改成視窗出現後，用 Win32 以實體像素直接擺放，並扣掉 Windows 10 看不見的邊框陰影。
def _win_find_window(pid):
  """找某個程序的可見主視窗；找不到回傳 None。"""
  if sys.platform != "win32":
    return None
  import ctypes
  import ctypes.wintypes as wt
  user32 = ctypes.windll.user32
  found = []

  @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
  def _cb(hwnd, _):
    owner = wt.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
    if owner.value == pid and user32.IsWindowVisible(hwnd) and user32.GetWindowTextLengthW(hwnd) > 0:
      found.append(hwnd)
    return True

  user32.EnumWindows(_cb, 0)
  return found[0] if found else None


def _win_split_rects(hwnd):
  """回傳視窗所在螢幕工作區（扣掉工作列）的左半、右半 (x, y, w, h)，實體像素。"""
  import ctypes
  import ctypes.wintypes as wt

  class MONITORINFO(ctypes.Structure):
    _fields_ = [("cbSize", wt.DWORD), ("rcMonitor", wt.RECT), ("rcWork", wt.RECT), ("dwFlags", wt.DWORD)]

  info = MONITORINFO()
  info.cbSize = ctypes.sizeof(MONITORINFO)
  monitor = ctypes.windll.user32.MonitorFromWindow(hwnd, 2)  # 2 = 最接近的螢幕
  ctypes.windll.user32.GetMonitorInfoW(monitor, ctypes.byref(info))
  r = info.rcWork
  half = (r.right - r.left) // 2
  height = r.bottom - r.top
  return (r.left, r.top, half, height), (r.left + half, r.top, (r.right - r.left) - half, height)


def _win_place(hwnd, x, y, w, h):
  """把視窗「看得到的外框」精確擺到指定位置與大小（實體像素）。"""
  import ctypes
  import ctypes.wintypes as wt
  user32 = ctypes.windll.user32
  user32.ShowWindow(hwnd, 9)  # SW_RESTORE：最大化或全螢幕時先還原，否則擺不動
  outer, visible = wt.RECT(), wt.RECT()
  user32.GetWindowRect(hwnd, ctypes.byref(outer))
  # DWMWA_EXTENDED_FRAME_BOUNDS = 9：實際看得到的外框，差值就是隱形邊框
  if ctypes.windll.dwmapi.DwmGetWindowAttribute(hwnd, 9, ctypes.byref(visible), ctypes.sizeof(visible)) != 0:
    visible = outer
  left, top = visible.left - outer.left, visible.top - outer.top
  right, bottom = outer.right - visible.right, outer.bottom - visible.bottom
  # SWP_NOZORDER | SWP_NOACTIVATE
  user32.SetWindowPos(hwnd, 0, x - left, y - top, w + left + right, h + top + bottom, 0x0004 | 0x0010)

# ---- Re-ID 顏色比對門檻 ----
REID_SIMILARITY_THRESHOLD = 0.6   # 相似度高於此值（滿分 1.0）才算候選
REID_CONFIRM_FRAMES = 3           # 同一個候選連續幾幀都最像，才真的接續（避免一閃而過就鎖錯）

PANEL_STYLE = """
QWidget#panel { background: #f8fafc; }
QGroupBox {
    font-size: 14px; font-weight: bold; color: #111827;
    border: 1px solid #e2e8f0; border-radius: 10px;
    margin-top: 20px; padding: 16px 8px 8px 8px; background: #ffffff;
}
QGroupBox::title {
    subcontrol-origin: margin; subcontrol-position: top left;
    left: 10px; top: 0px; padding: 1px 6px;
    background: #f8fafc; color: #111827;
}
QPushButton {
    background: #f1f5f9; color: #0f172a; border: 1px solid #cbd5e1;
    border-radius: 8px; padding: 4px 8px; font-size: 14px; font-weight: bold;
}
QPushButton:hover { background: #e2e8f0; }
QPushButton:pressed { background: #cbd5e1; }
QPushButton:checked { background: #2563eb; color: #ffffff; border: 1px solid #1d4ed8; }
QPushButton#primary { background: #16a34a; color: #ffffff; border: 1px solid #15803d; }
QPushButton#primary:hover { background: #15803d; }
QPushButton#danger { background: #fee2e2; color: #b91c1c; border: 1px solid #fca5a5; }
QPushButton#danger:hover { background: #fecaca; }
QComboBox {
    background: #ffffff; color: #0f172a; border: 1px solid #cbd5e1;
    border-radius: 6px; padding: 4px 8px; font-size: 14px;
}
"""

ALERT_STYLES = {
    "idle": ("待機中\n尚未鎖定目標", "#e5e7eb", "#374151"),
    "nozone": ("目標已鎖定\n尚未設定警戒區", "#dbeafe", "#1e40af"),
    "lost": ("有幼童短暫離開畫面\n正在自動比對特徵...", "#fed7aa", "#9a3412"),
    "safe": ("安全\n幼童在警戒區外", "#bbf7d0", "#166534"),
    "danger_on": ("危險！\n幼童進入警戒區", "#dc2626", "#ffffff"),
    "danger_off": ("危險！\n幼童進入警戒區", "#fecaca", "#991b1b"),
    "safe_in": ("安全\n幼童在安全區內", "#bbf7d0", "#166534"),
    "left_on": ("危險！\n幼童離開安全區", "#dc2626", "#ffffff"),
    "left_off": ("危險！\n幼童離開安全區", "#fecaca", "#991b1b"),
}


def get_foot_point(x1, y1, x2, y2):
    return (x1 + x2) // 2, y2


def is_inside_zone(zone_points, point):
    if len(zone_points) < 3:
        return False
    contour = np.array(zone_points, dtype=np.int32).reshape((-1, 1, 2))
    return cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False) >= 0


def extract_color_hist(frame, x1, y1, x2, y2):
    """擷取人體軀幹區域並計算 HSV 色彩直方圖。"""
    # YOLO 的框可能超出畫面（例如出現負座標），先裁回畫面範圍，否則切片會取錯區域
    fh, fw = frame.shape[:2]
    x1, x2 = max(0, x1), min(fw, x2)
    y1, y2 = max(0, y1), min(fh, y2)

    h_box = y2 - y1
    w_box = x2 - x1
    if h_box <= 10 or w_box <= 10:
        return None

    # 取人體軀幹中心區塊（避開背景與頭部邊界）
    crop_y1 = int(y1 + h_box * 0.2)
    crop_y2 = int(y1 + h_box * 0.8)
    crop_x1 = int(x1 + w_box * 0.15)
    crop_x2 = int(x2 - w_box * 0.15)

    crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # 計算 H 與 S 維度直方圖
    hist = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def find_available_cameras(max_index=5):
    available = []
    for i in range(max_index + 1):
        # Windows 用 DirectShow 探測：預設的 MSMF 對不存在的編號要等很久，掃描會卡住
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            available.append(i)
            cap.release()
    return available


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("寶寶不可以喔！幼童危險區域邊緣視覺偵測與主動干預系統")
        self.resize(1280, 760)

        # ---- 狀態變數 ----
        # 鎖定的幼童清單，每位：{"id", "name", "color", "hist"(衣服顏色特徵), "found",
        #   "others"(曾與他同框的別人), "cand"/"streak"(Re-ID 候選)}
        self.targets = []
        self.boxes = []
        self.drawing_zone = False
        self.zone_points = []
        self.zone_closed = False
        self.setting_target_mode = True
        self._last_frame_size = None

        self.drawing_rect = False
        self.rect_start = None
        self.rect_cur = None
        self.mirror = False  # 使用外接/手機鏡頭時預設關閉鏡像

        self._alert_key = None
        self._in_zone_frames = 0
        self._out_zone_frames = 0
        self._last_voice_time = 0.0
        self.audio_path = None
        self.settings = QSettings("BaoBao", "GuiApp")
        # 手機倒著架在支架上時畫面會轉 180 度；固定架法通常不會變，所以記住設定
        self.rotate_180 = str(self.settings.value("rotate_180", "false")) == "true"
        # 家長自訂的小朋友名字，跟著編號 A/B/C… 存：例如 A=小明，之後鎖定的第一位都叫小明
        try:
            self.kid_names = json.loads(str(self.settings.value("kid_names", "{}")))
        except ValueError:
            self.kid_names = {}
        saved_mode = str(self.settings.value("zone_mode", ZONE_MODE_DANGER))
        self.zone_mode = ZONE_MODE_SAFE if saved_mode == ZONE_MODE_SAFE else ZONE_MODE_DANGER
        # 上次存的警戒區（比例座標），等第一幀拿到畫面尺寸後再換算成像素
        self._pending_zone_ratios = self._load_saved_zone()
        self.player = QMediaPlayer(self)
        self.player.setVolume(80)
        self.player.error.connect(self._on_player_error)

        # ---- 視訊回撥 ----
        self.call_server = str(self.settings.value("call_server", DEFAULT_CALL_SERVER)) or DEFAULT_CALL_SERVER
        self.call_room = str(self.settings.value("call_room", ""))
        if not self.call_room:
            self.call_room = new_call_room()
            self.settings.setValue("call_room", self.call_room)
        self._call_proc = None
        self._call_auto = False          # 這通是警報自動開的（警報解除時要自動關）
        self._call_safe_since = None     # 開始連續安全的時間點
        self._geom_before_call = None    # 分割畫面前操作介面的位置大小，通話結束後還原
        self._split_tries = 0
        self._call_suppressed = False    # 危險中被手動掛斷：等脫離危險前不再自動重開
        self._parent_joined = False      # 媽媽是否已加入通話（背景執行緒每秒更新）
        self._parent_watch_ok = False    # 偵測是否可用（缺套件或讀不到時退回舊行為）
        self._parent_announced = False

        self.model = YOLO(MODEL_NAME)

        # ---- 攝影機來源解析 ----
        default_src = 0
        if "--source" in sys.argv:
            idx = sys.argv.index("--source")
            if idx + 1 < len(sys.argv):
                val = sys.argv[idx + 1]
                default_src = int(val) if val.isdigit() else val

        self.camera_index = default_src
        self.cap = None
        self.open_camera(self.camera_index)

        self.video_label = QLabel("尚未開啟攝影機")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.video_label.setStyleSheet("background: #111827; color: #9ca3af; font-size: 16px; border-radius: 12px;")
        self.video_label.mousePressEvent = self.on_video_click
        self.video_label.mouseMoveEvent = self.on_video_move
        self.video_label.mouseReleaseEvent = self.on_video_release

        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("就緒")
        self.discord_label = QLabel()
        self.status.addPermanentWidget(self.discord_label)
        self._apply_discord_url(str(self.settings.value("discord_url", "")))
        try:
            cooldown = int(self.settings.value("discord_cooldown", int(DISCORD_NOTIFY_COOLDOWN)))
        except (TypeError, ValueError):
            cooldown = int(DISCORD_NOTIFY_COOLDOWN)
        set_notify_cooldown(min(max(cooldown, DISCORD_COOLDOWN_RANGE[0]), DISCORD_COOLDOWN_RANGE[1]))
        self.demo_label = QLabel()
        self.status.addPermanentWidget(self.demo_label)

        self._build_menu()
        self._update_demo_label()
        self._build_central()
        self._load_saved_audio()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

        # 每秒檢查通話視窗是否還開著，更新按鈕文字
        self.call_timer = QTimer(self)
        self.call_timer.timeout.connect(self._poll_call)
        self.call_timer.start(1000)
        self._refresh_call_ui()

    def _build_menu(self):
        menubar = self.menuBar()

        file_menu = menubar.addMenu("檔案(&F)")
        exit_action = QAction("離開程式", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        camera_menu = menubar.addMenu("相機(&C)")
        select_camera_action = QAction("選擇攝影機...", self)
        select_camera_action.triggered.connect(self.on_select_camera)
        camera_menu.addAction(select_camera_action)

        view_menu = menubar.addMenu("顯示(&V)")
        self.mirror_action = QAction("鏡像畫面", self, checkable=True)
        self.mirror_action.setChecked(self.mirror)
        self.mirror_action.triggered.connect(self.on_toggle_mirror)
        view_menu.addAction(self.mirror_action)
        self.rotate_action = QAction("畫面旋轉 180°（上下顛倒）", self, checkable=True)
        self.rotate_action.setChecked(self.rotate_180)
        self.rotate_action.triggered.connect(self.on_toggle_rotate)
        view_menu.addAction(self.rotate_action)

        target_menu = menubar.addMenu("目標(&T)")
        self.set_target_action = QAction("設定目標模式（點擊畫面鎖定幼童，可多位）", self, checkable=True)
        self.set_target_action.setChecked(True)
        self.set_target_action.triggered.connect(self.on_toggle_target_mode)
        target_menu.addAction(self.set_target_action)

        self.demo_mode_action = QAction("展示模式（用泰迪熊代替幼童）", self, checkable=True)
        self.demo_mode_action.setChecked(self.settings.value("demo_mode", "false") == "true")
        self.demo_mode_action.triggered.connect(self.on_toggle_demo_mode)
        target_menu.addAction(self.demo_mode_action)

        self.clear_target_action = QAction("解除全部目標鎖定", self)
        self.clear_target_action.triggered.connect(self.on_clear_target)
        target_menu.addAction(self.clear_target_action)

        self.edit_names_action = QAction("編輯幼童名字...", self)
        self.edit_names_action.triggered.connect(self.on_edit_kid_names)
        target_menu.addAction(self.edit_names_action)

        zone_menu = menubar.addMenu("警戒區(&Z)")
        self.draw_zone_action = QAction("開始畫警戒區", self, checkable=True)
        self.draw_zone_action.triggered.connect(self.on_toggle_draw_zone)
        zone_menu.addAction(self.draw_zone_action)

        self.draw_rect_action = QAction("矩形框選警戒區", self, checkable=True)
        self.draw_rect_action.triggered.connect(self.on_toggle_draw_rect)
        zone_menu.addAction(self.draw_rect_action)

        self.close_zone_action = QAction("封閉警戒區", self)
        self.close_zone_action.triggered.connect(self.on_close_zone)
        zone_menu.addAction(self.close_zone_action)

        self.clear_zone_action = QAction("清除警戒區", self)
        self.clear_zone_action.triggered.connect(self.on_clear_zone)
        zone_menu.addAction(self.clear_zone_action)

        alarm_menu = menubar.addMenu("語音警報(&A)")
        self.alarm_enable_action = QAction("啟用語音警報", self, checkable=True)
        self.alarm_enable_action.setChecked(True)
        self.alarm_enable_action.triggered.connect(self.on_toggle_alarm)
        alarm_menu.addAction(self.alarm_enable_action)

        self.choose_audio_action = QAction("選擇語音檔...", self)
        self.choose_audio_action.triggered.connect(self.on_choose_audio)
        alarm_menu.addAction(self.choose_audio_action)

        self.test_audio_action = QAction("試播語音", self)
        self.test_audio_action.triggered.connect(self.on_test_audio)
        alarm_menu.addAction(self.test_audio_action)

        call_menu = menubar.addMenu("視訊通話(&P)")
        self.call_action = QAction("開啟通話畫面", self)
        self.call_action.triggered.connect(self.on_toggle_call)
        call_menu.addAction(self.call_action)

        self.copy_call_link_action = QAction("複製家長通話連結", self)
        self.copy_call_link_action.triggered.connect(self.on_copy_call_link)
        call_menu.addAction(self.copy_call_link_action)

        self.call_auto_action = QAction("警報時自動開啟通話畫面", self, checkable=True)
        self.call_auto_action.setChecked(self.settings.value("call_auto_open", "true") == "true")
        self.call_auto_action.triggered.connect(
            lambda on: self.settings.setValue("call_auto_open", "true" if on else "false")
        )
        call_menu.addAction(self.call_auto_action)

        settings_menu = menubar.addMenu("設定(&S)")
        discord_action = QAction("Discord 通知網址...", self)
        discord_action.triggered.connect(self.on_discord_settings)
        settings_menu.addAction(discord_action)
        cooldown_action = QAction("Discord 通知間隔...", self)
        cooldown_action.triggered.connect(self.on_cooldown_settings)
        settings_menu.addAction(cooldown_action)

        call_server_action = QAction("視訊通話伺服器...", self)
        call_server_action.triggered.connect(self.on_call_server_settings)
        settings_menu.addAction(call_server_action)

        new_room_action = QAction("重新產生通話房間（舊連結失效）", self)
        new_room_action.triggered.connect(self.on_new_call_room)
        settings_menu.addAction(new_room_action)

        help_menu = menubar.addMenu("說明(&H)")
        about_action = QAction("關於本系統", self)
        about_action.triggered.connect(self.on_about)
        help_menu.addAction(about_action)

    # ------------------------------------------------------------------
    # 視訊回撥
    # ------------------------------------------------------------------
    def parent_call_url(self):
        return call_url_for_parent(self.call_server, self.call_room)

    def _call_active(self):
        return self._call_proc is not None and self._call_proc.poll() is None

    def start_call(self, auto=False):
        """在家中電腦開啟通話房間（左半螢幕，操作介面移到右半），等家長加入。已開著就不重複開。"""
        if self._call_active():
            return
        self._call_auto = auto
        self._call_safe_since = None
        self._parent_joined = False
        self._parent_watch_ok = False
        self._parent_announced = False
        url = call_url_for_home(self.call_server, self.call_room)
        browser = find_chromium_browser()
        if browser:
            # 獨立的瀏覽器設定檔：自動允許鏡頭/麥克風，且能追蹤、關閉這個視窗
            profile = os.path.join(
                os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "BaoBao", "call_profile"
            )
            os.makedirs(profile, exist_ok=True)
            self._call_proc = subprocess.Popen([
                browser,
                f"--user-data-dir={profile}",
                "--no-first-run",
                "--no-default-browser-check",
                "--use-fake-ui-for-media-stream",
                "--autoplay-policy=no-user-gesture-required",
                f"--remote-debugging-port={CALL_DEBUG_PORT}",  # 只供本機讀取通話人數
                f"--app={url}",
            ])
            threading.Thread(
                target=self._watch_parent, args=(self._call_proc, self.call_room), daemon=True
            ).start()
            # Chrome 視窗要等一下才會出現，出現後再排成左右分割
            if sys.platform == "win32":
                self._geom_before_call = (self.saveGeometry(), self.isMaximized())
                self._split_tries = 0
                QTimer.singleShot(300, self._apply_split_layout)
        else:
            webbrowser.open(url)
        if not auto:
            # 手動開通話 = 家裡有人要讓媽媽直接講話，停掉預錄語音。
            # 警報自動開的通話不停：媽媽可能還沒加入，預錄語音要先完整播完，孩子第一時間才聽得到
            self.player.stop()
        self._refresh_call_ui()
        self.status.showMessage(
            "警報觸發：已開啟通話畫面，等待家長加入" if auto else "已開啟通話畫面，等待家長加入", 5000
        )

    def _watch_parent(self, proc, room):
        """背景執行緒：通話視窗開著時每秒讀一次參與人數，更新「媽媽是否已加入」。"""
        page_id = [None]
        while proc.poll() is None and proc is self._call_proc:
            try:
                count = jitsi_remote_count(room, page_id)
            except Exception:
                count = None  # 頁面還在載入、或缺 websocket-client 套件
            if count is not None:
                self._parent_watch_ok = True
                self._parent_joined = count >= 1
            time.sleep(1)

    def _apply_split_layout(self):
        if not self._call_active():
            return
        hwnd = _win_find_window(self._call_proc.pid)
        if hwnd is None:
            self._split_tries += 1
            if self._split_tries < 40:  # 最多等約 12 秒
                QTimer.singleShot(300, self._apply_split_layout)
            return
        if self.isMaximized() or self.isFullScreen():
            self.showNormal()
        left, right = _win_split_rects(int(self.winId()))
        _win_place(hwnd, *left)
        _win_place(int(self.winId()), *right)

    def _restore_layout(self):
        if self._geom_before_call is None:
            return
        geom, was_max = self._geom_before_call
        self._geom_before_call = None
        self.restoreGeometry(geom)
        if was_max:
            self.showMaximized()

    def end_call(self, message="通話已結束"):
        if self._call_active():
            self._call_proc.terminate()
        self._call_proc = None
        self._call_auto = False
        self._call_safe_since = None
        self._parent_joined = False
        self._parent_watch_ok = False
        self._parent_announced = False
        self._restore_layout()
        self._refresh_call_ui()
        self.status.showMessage(message, 5000)

    def _poll_call(self):
        # 使用者直接關掉通話視窗時，也要把操作介面還原
        if self._call_proc is not None and not self._call_active():
            self._call_suppressed = True
            self.end_call()
            return
        self._refresh_call_ui()

    def _check_call_auto_close(self, target_danger):
        """警報自動開的通話：所有幼童都在畫面上、且連續數秒沒有危險，就自動關閉。家長沒加入不影響。"""
        if not (self._call_auto and self._call_active()):
            return
        all_safe = bool(self.targets) and all(t["found"] for t in self.targets) and not target_danger
        if not all_safe:
            self._call_safe_since = None  # 還在危險、或有孩子被擋住看不到，都不關
            return
        now = time.monotonic()
        if self._call_safe_since is None:
            self._call_safe_since = now
        elif now - self._call_safe_since >= CALL_AUTO_CLOSE_SAFE_SECONDS:
            self.end_call("孩子回到安全位置，通話已自動關閉")

    def on_toggle_call(self):
        if self._call_active():
            self._call_suppressed = True  # 手動掛斷：危險還在也不要馬上被自動重開
            self.end_call()
        else:
            self.start_call()

    def _refresh_call_ui(self):
        text = "結束通話" if self._call_active() else "開啟通話畫面"
        self.call_action.setText(text)
        if hasattr(self, "btn_call"):
            self.btn_call.setText(("📴 " if self._call_active() else "📞 ") + text)

    def on_copy_call_link(self):
        QApplication.clipboard().setText(self.parent_call_url())
        self.status.showMessage("家長通話連結已複製，可加入手機書籤，隨時撥回家", 4000)

    def on_call_server_settings(self):
        url, ok = QInputDialog.getText(
            self, "視訊通話伺服器",
            "Jitsi Meet 伺服器網址（留空 = 預設 https://meet.jit.si）：",
            text=self.call_server,
        )
        if not ok:
            return
        url = url.strip().rstrip("/") or DEFAULT_CALL_SERVER
        if not url.startswith("https://"):
            QMessageBox.warning(self, "網址格式不對", "伺服器網址需以 https:// 開頭（手機鏡頭只能在 https 下使用）")
            return
        self.call_server = url
        self.settings.setValue("call_server", url)
        self.status.showMessage(f"視訊通話伺服器已設為 {url}", 3000)

    def on_new_call_room(self):
        self.call_room = new_call_room()
        self.settings.setValue("call_room", self.call_room)
        self.status.showMessage("已產生新的通話房間，舊連結不再使用", 3000)

    def on_toggle_demo_mode(self, on):
        self.settings.setValue("demo_mode", "true" if on else "false")
        self._update_demo_label()
        self.status.showMessage("展示模式開啟：點選泰迪熊即可鎖定" if on else "展示模式關閉：只偵測人", 3000)

    def _update_demo_label(self):
        self.demo_label.setText("偵測：展示模式（人＋泰迪熊）" if self.demo_mode_action.isChecked() else "偵測：只偵測人")

    def _apply_discord_url(self, url):
        url = url.strip()
        set_webhook_url(url)
        self.discord_label.setText("Discord：自訂" if url else "Discord：預設（Demo）")

    def on_cooldown_settings(self):
        lo, hi = DISCORD_COOLDOWN_RANGE
        current = int(self.settings.value("discord_cooldown", int(DISCORD_NOTIFY_COOLDOWN)))
        seconds, ok = QInputDialog.getInt(
            self, "Discord 通知間隔",
            f"幼童持續處於危險時，每隔幾秒再通知家長一次（{lo}～{hi} 秒，建議 30～60）：",
            current, lo, hi, 5,
        )
        if not ok:
            return
        self.settings.setValue("discord_cooldown", seconds)
        set_notify_cooldown(seconds)
        self.status.showMessage(f"Discord 通知間隔已設為 {seconds} 秒", 3000)

    def on_discord_settings(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("Discord 通知網址")
        dlg.resize(560, 150)
        layout = QVBoxLayout(dlg)
        layout.addWidget(QLabel("貼上你的 Discord Webhook 網址（留空 = 使用預設 Demo 頻道）："))
        edit = QLineEdit(str(self.settings.value("discord_url", "")))
        edit.setPlaceholderText("https://discord.com/api/webhooks/...")
        layout.addWidget(edit)

        row = QHBoxLayout()
        test_btn = QPushButton("測試發送")
        reset_btn = QPushButton("恢復預設")
        save_btn = QPushButton("儲存")
        cancel_btn = QPushButton("取消")
        for b in (test_btn, reset_btn, save_btn, cancel_btn):
            row.addWidget(b)
        layout.addLayout(row)

        def on_test():
            url = edit.text().strip() or DISCORD_WEBHOOK_URL
            ok, msg = send_discord_test(url)
            (QMessageBox.information if ok else QMessageBox.warning)(dlg, "測試結果", msg)

        def on_save():
            url = edit.text().strip()
            if url and not url.startswith("https://discord.com/api/webhooks/"):
                QMessageBox.warning(dlg, "網址格式不對", "Webhook 網址應以 https://discord.com/api/webhooks/ 開頭")
                return
            dlg.accept()

        test_btn.clicked.connect(on_test)
        reset_btn.clicked.connect(lambda: edit.setText(""))
        save_btn.clicked.connect(on_save)
        cancel_btn.clicked.connect(dlg.reject)

        if dlg.exec_() == QDialog.Accepted:
            url = edit.text().strip()
            if url:
                self.settings.setValue("discord_url", url)
            else:
                self.settings.remove("discord_url")
            self._apply_discord_url(url)
            self.status.showMessage("Discord 通知網址已更新", 3000)

    def _make_button(self, text, action, checkable=False, name=None, tip=None):
        btn = QPushButton(text)
        btn.setCursor(Qt.PointingHandCursor)
        btn.setMinimumHeight(36)
        btn.setCheckable(checkable)
        if name:
            btn.setObjectName(name)
        if tip:
            btn.setToolTip(tip)
        btn.clicked.connect(lambda _checked=False, a=action: a.trigger())
        return btn

    def _build_central(self):
        panel = QWidget()
        panel.setObjectName("panel")
        panel.setStyleSheet(PANEL_STYLE)
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(8, 8, 8, 8)
        panel_layout.setSpacing(6)

        self.alert_label = QLabel()
        self.alert_label.setAlignment(Qt.AlignCenter)
        self.alert_label.setWordWrap(True)
        self.alert_label.setMinimumHeight(90)
        panel_layout.addWidget(self.alert_label)

        self.mode_label = QLabel()
        self.mode_label.setWordWrap(True)
        self.mode_label.setStyleSheet(
            "color: #1e3a8a; background: #eff6ff; border-radius: 8px; padding: 6px 8px; font-size: 13px; font-weight: bold;"
        )
        panel_layout.addWidget(self.mode_label)

        # 1. 目標管理
        target_box = QGroupBox("目標設定")
        target_layout = QVBoxLayout(target_box)
        self.btn_target = self._make_button(
            "鎖定目標（可點選多位）", self.set_target_action, checkable=True,
            tip="點畫面上的小朋友或玩偶加入，再點一次同一位即可取消",
        )
        self.btn_clear_target = self._make_button("解除全部鎖定", self.clear_target_action, name="danger")
        target_layout.addWidget(self.btn_target)
        self.targets_label = QLabel()
        self.targets_label.setWordWrap(True)
        self.targets_label.setTextFormat(Qt.RichText)
        self.targets_label.setStyleSheet("font-size: 13px; padding: 2px 4px;")
        target_layout.addWidget(self.targets_label)
        self.btn_edit_names = self._make_button("編輯幼童名字", self.edit_names_action,
                                                tip="幫 A、B… 取小朋友的名字，Discord 通知會顯示名字")
        target_layout.addWidget(self.btn_edit_names)
        target_layout.addWidget(self.btn_clear_target)
        panel_layout.addWidget(target_box)

        # 2. 家長視訊通話
        call_box = QGroupBox("家長視訊通話")
        call_layout = QVBoxLayout(call_box)
        self.btn_call = self._make_button("📞 開啟通話畫面", self.call_action, name="primary",
                                          tip="在這台電腦全螢幕開啟通話，家長加入後媽媽的臉會出現在畫面上")
        self.btn_copy_call = self._make_button("複製家長通話連結", self.copy_call_link_action)
        self.btn_call_auto = self._make_button("警報時自動開啟", self.call_auto_action, checkable=True)
        call_layout.addWidget(self.btn_call)
        call_layout.addWidget(self.btn_copy_call)
        call_layout.addWidget(self.btn_call_auto)
        panel_layout.addWidget(call_box)

        # 3. 警戒區（危險區/安全區雙模式）
        zone_box = QGroupBox("警戒區防護")
        zone_layout = QVBoxLayout(zone_box)
        self.zone_mode_combo = QComboBox()
        self.zone_mode_combo.addItem("危險區（進入就警報）", ZONE_MODE_DANGER)
        self.zone_mode_combo.addItem("安全區（離開就警報）", ZONE_MODE_SAFE)
        self.zone_mode_combo.setCurrentIndex(self.zone_mode_combo.findData(self.zone_mode))
        self.zone_mode_combo.activated.connect(self.on_zone_mode_changed)
        zone_layout.addWidget(self.zone_mode_combo)

        self.btn_rect = self._make_button("矩形框選（拖曳）", self.draw_rect_action, checkable=True)
        self.btn_poly = self._make_button("多邊形（逐點點擊）", self.draw_zone_action, checkable=True)
        zone_layout.addWidget(self.btn_rect)
        zone_layout.addWidget(self.btn_poly)

        zone_row = QHBoxLayout()
        self.btn_close_zone = self._make_button("封閉區域", self.close_zone_action, name="primary")
        self.btn_clear_zone = self._make_button("清除區域", self.clear_zone_action, name="danger")
        zone_row.addWidget(self.btn_close_zone)
        zone_row.addWidget(self.btn_clear_zone)
        zone_layout.addLayout(zone_row)
        panel_layout.addWidget(zone_box)

        # 4. 語音警報
        voice_box = QGroupBox("語音警報干預")
        voice_layout = QVBoxLayout(voice_box)
        self.btn_alarm = self._make_button("啟用語音警報", self.alarm_enable_action, checkable=True)
        voice_layout.addWidget(self.btn_alarm)
        self.audio_label = QLabel("語音檔：未設定")
        self.audio_label.setWordWrap(True)
        self.audio_label.setStyleSheet("color: #475569; font-size: 12px;")
        voice_layout.addWidget(self.audio_label)

        voice_row = QHBoxLayout()
        self.btn_choose_audio = self._make_button("選擇語音檔", self.choose_audio_action)
        self.btn_test_audio = self._make_button("試播", self.test_audio_action)
        voice_row.addWidget(self.btn_choose_audio, 2)
        voice_row.addWidget(self.btn_test_audio, 1)
        voice_layout.addLayout(voice_row)

        volume_row = QHBoxLayout()
        volume_label = QLabel("音量")
        volume_label.setStyleSheet("color: #0f172a; font-size: 13px; font-weight: bold;")
        self.volume_slider = QSlider(Qt.Horizontal)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(self.player.volume())
        self.volume_slider.valueChanged.connect(self.player.setVolume)
        volume_row.addWidget(volume_label)
        volume_row.addWidget(self.volume_slider, 1)
        voice_layout.addLayout(volume_row)
        panel_layout.addWidget(voice_box)

        # 5. 視訊來源與顯示
        cam_box = QGroupBox("視訊來源")
        cam_layout = QVBoxLayout(cam_box)
        self.camera_combo = QComboBox()
        self.camera_combo.addItem(f"攝影機 {self.camera_index}", self.camera_index)
        self.camera_combo.activated.connect(self.on_camera_combo_activated)
        cam_layout.addWidget(self.camera_combo)

        cam_btn_row = QHBoxLayout()
        self.btn_scan = QPushButton("重新掃描")
        self.btn_scan.setCursor(Qt.PointingHandCursor)
        self.btn_scan.setMinimumHeight(36)
        self.btn_scan.clicked.connect(self.on_scan_cameras)
        cam_btn_row.addWidget(self.btn_scan)
        cam_layout.addLayout(cam_btn_row)

        view_row = QHBoxLayout()
        self.btn_mirror = self._make_button("鏡像畫面", self.mirror_action, checkable=True)
        self.btn_rotate = self._make_button("上下顛倒", self.rotate_action, checkable=True,
                                            tip="手機倒著架時，把畫面旋轉 180 度轉正")
        view_row.addWidget(self.btn_mirror)
        view_row.addWidget(self.btn_rotate)
        cam_layout.addLayout(view_row)
        panel_layout.addWidget(cam_box)

        panel_layout.addStretch(1)

        container = QWidget()
        root = QHBoxLayout(container)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        scroll.setMinimumWidth(275)
        scroll.setStyleSheet("QScrollArea { background: #f8fafc; border: none; }")
        root.addWidget(self.video_label, 3)
        root.addWidget(scroll, 1)
        self.setCentralWidget(container)

        for act in (
            self.set_target_action,
            self.draw_zone_action,
            self.draw_rect_action,
            self.mirror_action,
            self.rotate_action,
            self.alarm_enable_action,
            self.call_auto_action,
        ):
            act.toggled.connect(self._sync_buttons)

        self._sync_buttons()
        self._update_targets_label()
        self._set_alert("idle")

    def _sync_buttons(self, *_):
        pairs = [
            (self.btn_target, self.set_target_action),
            (self.btn_poly, self.draw_zone_action),
            (self.btn_rect, self.draw_rect_action),
            (self.btn_mirror, self.mirror_action),
            (self.btn_rotate, self.rotate_action),
            (self.btn_alarm, self.alarm_enable_action),
            (self.btn_call_auto, self.call_auto_action),
        ]
        for btn, act in pairs:
            btn.setChecked(act.isChecked())

        if self.set_target_action.isChecked():
            mode = "目前模式：鎖定目標\n點選幼童或玩偶加入，再點一次取消"
        elif self.draw_rect_action.isChecked():
            mode = "目前模式：矩形框選\n在畫面上按住左鍵拖曳"
        elif self.draw_zone_action.isChecked():
            mode = "目前模式：多邊形\n逐點點擊，完成後按「封閉區域」"
        else:
            mode = "目前模式：待機"
        self.mode_label.setText(mode)

    def _set_alert(self, key):
        if key == self._alert_key:
            return
        self._alert_key = key
        text, bg, fg = ALERT_STYLES[key]
        self.alert_label.setText(text)
        self.alert_label.setStyleSheet(
            f"background: {bg}; color: {fg}; border-radius: 14px; padding: 8px; font-size: 20px; font-weight: bold;"
        )

    def _kid_label(self, t):
        """面板與 Discord 用的稱呼：有取名字就是「小明（幼童 A）」，沒取就是「幼童 A」"""
        name = self.kid_names.get(t["name"], "").strip()
        return f"{name}（幼童 {t['name']}）" if name else f"幼童 {t['name']}"

    def on_edit_kid_names(self):
        # 已鎖定的幼童就編他們；還沒鎖定時先讓家長預先設定 A、B、C
        letters = [t["name"] for t in self.targets] or list(TARGET_NAMES[:3])
        dlg = QDialog(self)
        dlg.setWindowTitle("編輯幼童名字")
        layout = QVBoxLayout(dlg)
        layout.addWidget(QLabel("幫小朋友取名字，Discord 通知會顯示名字（留空 = 只顯示編號）：\n"
                                "名字跟著編號記住，例如 A＝小明，之後鎖定的第一位都會叫小明。"))
        edits = {}
        for letter in letters:
            row = QHBoxLayout()
            row.addWidget(QLabel(f"幼童 {letter}："))
            edit = QLineEdit(self.kid_names.get(letter, ""))
            edit.setMaxLength(12)
            edit.setPlaceholderText("例如：小明")
            row.addWidget(edit, 1)
            layout.addLayout(row)
            edits[letter] = edit
        btn_row = QHBoxLayout()
        save_btn = QPushButton("儲存")
        cancel_btn = QPushButton("取消")
        btn_row.addStretch(1)
        btn_row.addWidget(save_btn)
        btn_row.addWidget(cancel_btn)
        layout.addLayout(btn_row)
        save_btn.clicked.connect(dlg.accept)
        cancel_btn.clicked.connect(dlg.reject)
        if dlg.exec_() != QDialog.Accepted:
            return
        for letter, edit in edits.items():
            name = edit.text().strip()
            if name:
                self.kid_names[letter] = name
            else:
                self.kid_names.pop(letter, None)
        self.settings.setValue("kid_names", json.dumps(self.kid_names, ensure_ascii=False))
        self._update_targets_label()
        self.status.showMessage("幼童名字已更新", 3000)

    def _update_targets_label(self):
        if not self.targets:
            self.targets_label.setText("<span style='color:#64748b'>尚未鎖定任何幼童</span>")
            return
        parts = []
        for t in self.targets:
            b, g, r = t["color"]
            state = "" if t.get("found", True) else "（離開畫面）"
            parts.append(
                f"<span style='color:rgb({r},{g},{b}); font-weight:bold'>●</span> "
                f"{html.escape(self._kid_label(t))}（ID {t['id']}）{state}"
            )
        self.targets_label.setText(f"已鎖定 {len(self.targets)} 位：<br>" + "<br>".join(parts))

    def _update_alert_indicator(self, any_lost, target_danger):
        safe_mode = self.zone_mode == ZONE_MODE_SAFE
        if not self.targets:
            key = "idle"
        elif not self.zone_closed:
            key = "nozone"
        elif target_danger:
            blink_on = int(time.monotonic() * 3) % 2 == 0
            if safe_mode:
                key = "left_on" if blink_on else "left_off"
            else:
                key = "danger_on" if blink_on else "danger_off"
        elif any_lost:
            key = "lost"
        else:
            key = "safe_in" if safe_mode else "safe"
        self._set_alert(key)

    def on_zone_mode_changed(self, idx):
        mode = self.zone_mode_combo.itemData(idx)
        if mode == self.zone_mode:
            return
        self.zone_mode = mode
        self.settings.setValue("zone_mode", mode)
        # 切換模式時重新計算防抖動，避免沿用舊模式的計數直接觸發警報
        self._in_zone_frames = 0
        self._out_zone_frames = 0
        name = "安全區：離開區域警報" if mode == ZONE_MODE_SAFE else "危險區：進入區域警報"
        self.status.showMessage(f"區域類型已切換為【{name}】", 3000)

    # ------------------------------------------------------------------
    # 警戒區存檔：以比例座標（0~1）存進 QSettings，換解析度也能對上
    # ------------------------------------------------------------------
    def _save_zone(self):
        if self.zone_closed and self._last_frame_size is not None:
            w, h = self._last_frame_size
            ratios = [[round(x / w, 4), round(y / h, 4)] for x, y in self.zone_points]
            self.settings.setValue("zone_points", json.dumps(ratios))
        else:
            self.settings.remove("zone_points")

    def _load_saved_zone(self):
        raw = self.settings.value("zone_points", "")
        if not raw:
            return None
        try:
            ratios = json.loads(str(raw))
        except ValueError:
            return None
        if not isinstance(ratios, list) or len(ratios) < 3:
            return None
        return ratios

    def _restore_pending_zone(self):
        w, h = self._last_frame_size
        self.zone_points = [(int(rx * w), int(ry * h)) for rx, ry in self._pending_zone_ratios]
        self.zone_closed = True
        self._pending_zone_ratios = None
        self.status.showMessage(f"已自動載入上次儲存之警戒區（{len(self.zone_points)} 頂點）", 3000)

    def open_camera(self, index):
        if self.cap is not None:
            self.cap.stop()
            self.cap = None

        src = int(index) if isinstance(index, str) and index.isdigit() else index
        first_cap = open_capture(src)
        if not first_cap.isOpened():
            first_cap.release()
            QMessageBox.warning(self, "錯誤", f"無法開啟影像來源：{index}")
            return False

        # 背景執行緒一直讀、只留最新一幀，網路串流才不會越跑越延遲；斷線會自動重連
        caps = [first_cap]
        self.cap = LatestFrameReader(src, opener=lambda s: caps.pop() if caps else open_capture(s)).start()
        self.camera_index = index
        return True

    def on_select_camera(self):
        available = find_available_cameras()
        items = [f"實體攝影機 {i}" for i in available]
        items.append("自訂 IP 串流網址...")

        choice, ok = QInputDialog.getItem(
            self,
            "選擇影像來源",
            "請選擇實體攝影機或輸入網路串流：",
            items,
            0,
            False,
        )
        if not ok or not choice:
            return

        if choice == "自訂 IP 串流網址...":
            url, ok_input = QInputDialog.getText(
                self,
                "輸入 IP 網址",
                "請輸入 RTSP 或 HTTP 串流網址：",
                text=str(self.camera_index) if isinstance(self.camera_index, str) else "http://",
            )
            if ok_input and url.strip():
                target = url.strip()
                if self.open_camera(target):
                    self._reset_targets()
                    self._select_combo(target)
                    self.status.showMessage(f"已切換至串流：{target}", 3000)
        else:
            cam_idx = int(choice.split()[-1])
            if self.open_camera(cam_idx):
                self._reset_targets()
                self._select_combo(cam_idx)
                self.status.showMessage(f"已切換至攝影機 {cam_idx}", 3000)

    def _select_combo(self, cam_index):
        idx = self.camera_combo.findData(cam_index)
        if idx < 0:
            self.camera_combo.addItem(f"來源: {cam_index}", cam_index)
            idx = self.camera_combo.findData(cam_index)
        self.camera_combo.setCurrentIndex(idx)

    def on_camera_combo_activated(self, idx):
        cam = self.camera_combo.itemData(idx)
        if cam is None or cam == self.camera_index:
            return
        old = self.camera_index
        if self.open_camera(cam):
            self._reset_targets()
            self.zone_points = []
            self.zone_closed = False
            self._pending_zone_ratios = None
            self._save_zone()
            self.status.showMessage("已切換攝影機，目標與區域已重置", 3000)
        else:
            self.open_camera(old)
            self._select_combo(old)

    def on_scan_cameras(self):
        self.timer.stop()
        current = self.camera_index
        if self.cap is not None:
            self.cap.stop()
            self.cap = None

        self.status.showMessage("掃描攝影機中...")
        QApplication.processEvents()
        available = find_available_cameras()

        self.camera_combo.clear()
        for i in available:
            self.camera_combo.addItem(f"攝影機 {i}", i)

        if available:
            target = current if current in available else available[0]
            self.open_camera(target)
            self._select_combo(self.camera_index)
            self.status.showMessage(f"找到 {len(available)} 支可用攝影機", 3000)
        else:
            QMessageBox.warning(self, "錯誤", "找不到可用的攝影機")

        self.timer.start(30)

    def on_toggle_mirror(self, checked):
        self.mirror = checked
        self.zone_points = []
        self.zone_closed = False
        self._pending_zone_ratios = None
        self._save_zone()
        self.status.showMessage("鏡像狀態已變更，警戒區已清除", 3000)

    def on_toggle_rotate(self, checked):
        self.rotate_180 = checked
        self.settings.setValue("rotate_180", "true" if checked else "false")
        # 畫面轉了，原本畫的警戒區和鎖定目標的位置都對不上，一併清除
        self.zone_points = []
        self.zone_closed = False
        self._pending_zone_ratios = None
        self._save_zone()
        self._reset_targets()
        self.status.showMessage("畫面方向已變更（旋轉 180°），警戒區與鎖定目標已清除", 3000)

    def on_toggle_target_mode(self, checked):
        self.setting_target_mode = checked
        if checked:
            self.draw_zone_action.setChecked(False)
            self.drawing_zone = False
            self.draw_rect_action.setChecked(False)
            self.drawing_rect = False

    def on_clear_target(self):
        self._reset_targets()
        self.status.showMessage("已解除全部目標鎖定與特徵記憶", 3000)

    def _reset_targets(self):
        # 換影像來源後追蹤 ID 會重新編號，舊的鎖定對不上新畫面，必須清掉
        self.targets = []
        self._update_targets_label()

    def _add_target(self, track_id, x1, y1, x2, y2, cls_id=PERSON_CLASS_ID):
        used = {t["name"] for t in self.targets}
        idx = next(i for i in range(len(TARGET_NAMES)) if TARGET_NAMES[i] not in used)
        hist = None
        if hasattr(self, "_current_raw_frame"):
            hist = extract_color_hist(self._current_raw_frame, x1, y1, x2, y2)
        self.targets.append({
            "id": track_id,
            "name": TARGET_NAMES[idx],
            "color": TARGET_COLORS[idx % len(TARGET_COLORS)],
            "cls": cls_id,           # 類別（人 / 泰迪熊），Re-ID 只在同類別裡找
            "hist": hist,            # 鎖定當下的衣服顏色特徵
            "found": True,
            "others": set(),         # 曾和「這位」幼童同時出現的人，一定不是他（每位幼童各自記）
            "cand": None,            # 目前最像他的候選 ID
            "streak": 0,             # 該候選已連續幾幀最像
        })
        self.targets.sort(key=lambda t: t["name"])
        return TARGET_NAMES[idx]

    def on_toggle_draw_zone(self, checked):
        self.drawing_zone = checked
        if checked:
            self.set_target_action.setChecked(False)
            self.setting_target_mode = False
            self.draw_rect_action.setChecked(False)
            self.drawing_rect = False
            if self.zone_closed:
                self.zone_points = []
                self.zone_closed = False
            self.draw_zone_action.setText("停止畫警戒區")
        else:
            self.draw_zone_action.setText("開始畫警戒區")

    def on_close_zone(self):
        if len(self.zone_points) >= 3:
            self.zone_closed = True
            self.drawing_zone = False
            self.draw_zone_action.setChecked(False)
            self.draw_zone_action.setText("開始畫警戒區")
            self._save_zone()
            self.status.showMessage(f"警戒區已封閉並存檔（{len(self.zone_points)} 頂點）", 3000)
        else:
            QMessageBox.information(self, "提示", "至少要點 3 個點才能封閉警戒區")

    def on_clear_zone(self):
        self.zone_points = []
        self.zone_closed = False
        self.drawing_zone = False
        self.draw_zone_action.setChecked(False)
        self.draw_rect_action.setChecked(False)
        self.drawing_rect = False
        self.rect_start = self.rect_cur = None
        self._pending_zone_ratios = None
        self._save_zone()
        self.status.showMessage("已清除警戒區", 3000)

    def on_toggle_draw_rect(self, checked):
        self.drawing_rect = checked
        if checked:
            self.set_target_action.setChecked(False)
            self.setting_target_mode = False
            self.draw_zone_action.setChecked(False)
            self.drawing_zone = False
            self.zone_points = []
            self.zone_closed = False
            self.status.showMessage("請按住滑鼠左鍵拖曳框選警戒區", 3000)
        else:
            self.rect_start = self.rect_cur = None

    def on_about(self):
        QMessageBox.information(
            self,
            "關於",
            "「寶寶不可以喔！」\n幼童危險區域邊緣視覺偵測與主動干預系統\n\n萬潤2026創新創意競賽",
        )

    def on_video_click(self, event):
        x, y = self._label_pos_to_frame_pos(event.pos().x(), event.pos().y())
        if x is None:
            return

        if self.drawing_rect:
            self.rect_start = (x, y)
            self.rect_cur = (x, y)
            return

        if self.drawing_zone:
            self.zone_points.append((x, y))
            self.status.showMessage(f"新增警戒點：({x},{y})", 2000)
            return

        if self.setting_target_mode:
            # 小朋友靠很近時框會重疊，取包含點擊位置的「最小」框
            hits = [b for b in self.boxes if b[1] <= x <= b[3] and b[2] <= y <= b[4]]
            if not hits:
                return
            track_id, x1, y1, x2, y2, cls_id = min(hits, key=lambda b: (b[3] - b[1]) * (b[4] - b[2]))
            existing = next((t for t in self.targets if t["id"] == track_id), None)
            if existing is not None:
                # 再點一次已鎖定的幼童 = 取消這一位
                self.targets.remove(existing)
                self.status.showMessage(f"已取消鎖定{self._kid_label(existing)}（ID {track_id}）", 3000)
            elif len(self.targets) >= len(TARGET_NAMES):
                self.status.showMessage(f"最多只能鎖定 {len(TARGET_NAMES)} 位", 3000)
                return
            else:
                name = self._add_target(track_id, x1, y1, x2, y2, cls_id)
                self.status.showMessage(
                    f"已鎖定{self._kid_label({'name': name})}（{self.model.names.get(cls_id, '目標')} ID {track_id}），"
                    f"目前共 {len(self.targets)} 位；可繼續點選其他目標，特徵記憶完成", 3000
                )
            self._update_targets_label()

    def on_video_move(self, event):
        if self.drawing_rect and self.rect_start is not None:
            x, y = self._label_pos_to_frame_pos(event.pos().x(), event.pos().y())
            if x is not None:
                self.rect_cur = (x, y)

    def on_video_release(self, event):
        if self.drawing_rect and self.rect_start is not None and self.rect_cur is not None:
            (x1, y1), (x2, y2) = self.rect_start, self.rect_cur
            left, right = min(x1, x2), max(x1, x2)
            top, bottom = min(y1, y2), max(y1, y2)
            if right - left > 10 and bottom - top > 10:
                self.zone_points = [(left, top), (right, top), (right, bottom), (left, bottom)]
                self.zone_closed = True
                self._save_zone()
                self.status.showMessage("矩形警戒區已設定並存檔", 3000)
            self.rect_start = self.rect_cur = None
            self.drawing_rect = False
            self.draw_rect_action.setChecked(False)

    def _label_pos_to_frame_pos(self, lx, ly):
        if self._last_frame_size is None:
            return None, None
        frame_w, frame_h = self._last_frame_size
        label_w, label_h = self.video_label.width(), self.video_label.height()
        if label_w == 0 or label_h == 0:
            return None, None

        scale = min(label_w / frame_w, label_h / frame_h)
        shown_w, shown_h = frame_w * scale, frame_h * scale
        offset_x = (label_w - shown_w) / 2
        offset_y = (label_h - shown_h) / 2

        fx = (lx - offset_x) / scale
        fy = (ly - offset_y) / scale
        if 0 <= fx < frame_w and 0 <= fy < frame_h:
            return int(fx), int(fy)
        return None, None

    def on_toggle_alarm(self, checked):
        if not checked:
            self.player.stop()
        self.status.showMessage("語音警報已" + ("啟用" if checked else "停用"), 3000)

    def on_choose_audio(self):
        start_dir = os.path.dirname(self.audio_path) if self.audio_path else ""
        path, _ = QFileDialog.getOpenFileName(
            self, "選擇語音檔", start_dir, "音訊檔 (*.wav *.mp3 *.m4a *.ogg);;所有檔案 (*)"
        )
        if path and self._set_audio(path):
            self.status.showMessage(f"已設定語音檔：{os.path.basename(path)}", 3000)

    def _set_audio(self, path):
        if not os.path.isfile(path):
            return False
        self.audio_path = path
        self.player.setMedia(QMediaContent(QUrl.fromLocalFile(os.path.abspath(path))))
        self.audio_label.setText(f"語音檔：{os.path.basename(path)}")
        self.settings.setValue("audio_path", path)
        return True

    def _load_saved_audio(self):
        saved = self.settings.value("audio_path", "")
        if saved and self._set_audio(str(saved)):
            return
        base = os.path.dirname(os.path.abspath(__file__))
        for name in DEFAULT_AUDIO_NAMES:
            if self._set_audio(os.path.join(base, name)):
                return

    def on_test_audio(self):
        self._play_voice()

    def _play_voice(self):
        self._last_voice_time = time.monotonic()
        if self.audio_path is None:
            self.status.showMessage("尚未設定語音檔", 3000)
            return False
        self.player.stop()
        self.player.setPosition(0)
        self.player.play()
        return True

    def _on_player_error(self, *_):
        self.status.showMessage(f"語音播放失敗：{self.player.errorString()}", 6000)

    def _check_voice_alert(self, target_danger):
        # 媽媽已加入通話：立刻停掉預錄語音，由媽媽本人喊話（不論危險是否還在）
        if self._call_active() and self._parent_joined:
            if self.player.state() == QMediaPlayer.PlayingState:
                self.player.stop()
            if not self._parent_announced:
                self._parent_announced = True
                self.status.showMessage("媽媽已加入通話，停止預錄語音", 5000)
        elif self._parent_announced:
            self._parent_announced = False  # 媽媽中途離開：危險還在的話語音會恢復重播

        # 計數器沿用原名稱：_in_zone_frames 代表「連續處於危險狀態」的幀數
        if target_danger:
            self._in_zone_frames += 1
            self._out_zone_frames = 0
        else:
            self._out_zone_frames += 1
            if self._out_zone_frames >= ALERT_LEAVE_FRAMES:
                self._in_zone_frames = 0
            return

        if not self.alarm_enable_action.isChecked():
            return
        if self._call_active() and (self._parent_joined or not _HAS_WEBSOCKET):
            # 媽媽已在通話中，不播預錄語音以免蓋過；
            # 沒裝 websocket-client 無法偵測時，退回舊做法：通話開著就不重播
            return
        if self._in_zone_frames < ALERT_ENTER_FRAMES:
            return
        if self.player.state() == QMediaPlayer.PlayingState:
            return
        if time.monotonic() - self._last_voice_time < ALERT_REPLAY_SECONDS:
            return
        self._play_voice()

    # ------------------------------------------------------------------
    # 影像主迴圈
    # ------------------------------------------------------------------
    def update_frame(self):
        if self.cap is None:
            return
        ok, frame = self.cap.read(timeout=0)
        if not ok:
            return

        if self.rotate_180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        if self.mirror:
            frame = cv2.flip(frame, 1)

        self._current_raw_frame = frame.copy()
        self._last_frame_size = (frame.shape[1], frame.shape[0])
        if self._pending_zone_ratios is not None:
            self._restore_pending_zone()

        results = self.model.track(
            frame,
            persist=True,
            tracker=TRACKER_CFG,
            imgsz=INFER_IMGSZ,
            # 展示模式：用泰迪熊代替幼童，只偵測人與泰迪熊，避免椅子、杯子等雜物被框出來或被誤接續
            classes=DEMO_CLASS_IDS if self.demo_mode_action.isChecked() else [PERSON_CLASS_ID],
            conf=DEMO_DETECT_CONF if self.demo_mode_action.isChecked() else DETECT_CONF,
            verbose=False,
        )

        annotated = frame.copy()
        current_boxes = []
        danger_targets = []   # 這一幀處於危險狀態的幼童
        prev_found = [t["found"] for t in self.targets]
        for t in self.targets:
            t["found"] = False

        boxes = results[0].boxes
        if boxes.id is not None:
            xyxy = boxes.xyxy.cpu().numpy()
            track_ids = [int(t) for t in boxes.id.cpu().numpy().astype(int)]
            class_ids = boxes.cls.cpu().numpy().astype(int)
            id_to_box = dict(zip(track_ids, xyxy))
            id_to_cls = dict(zip(track_ids, (int(c) for c in class_ids)))

            # 檢查每位鎖定的幼童是否還在視野中
            for t in self.targets:
                t["found"] = t["id"] in id_to_box

            # 幼童還在：記住和「他」同框的其他人（例如大人），之後他不見時不會被拿來接續
            # 和他的框大幅重疊的是 YOLO 在他身上多框出來的重複框，不能算「別人」
            # 每位幼童各自記，否則 A 在畫面上時 B 換新 ID 回來，會被誤記成「別人」而永遠接不回去
            for t in self.targets:
                if not t["found"]:
                    continue
                tbox = id_to_box[t["id"]]
                for tid, box in id_to_box.items():
                    if tid != t["id"] and box_iou(box, tbox) < 0.3:
                        t["others"].add(tid)
                t["cand"] = None
                t["streak"] = 0

            # ---- 核心 Re-ID：有幼童遺失時，用衣服顏色在「新出現的人」裡找回來 ----
            claimed = {t["id"] for t in self.targets if t["found"]}  # 已屬於某位幼童的 ID 不能再被搶
            hist_cache = {}
            for t in self.targets:
                if t["found"] or t["hist"] is None:
                    continue
                best_score = -1.0
                best_id = None
                for tid, (x1, y1, x2, y2) in id_to_box.items():
                    if tid in claimed or tid in t["others"]:
                        continue
                    # 只在同類別裡找回：泰迪熊不見時不能接續到人身上，反之亦然
                    if id_to_cls[tid] != t["cls"]:
                        continue
                    if tid not in hist_cache:
                        hist_cache[tid] = extract_color_hist(frame, int(x1), int(y1), int(x2), int(y2))
                    hist = hist_cache[tid]
                    if hist is not None:
                        score = cv2.compareHist(t["hist"], hist, cv2.HISTCMP_CORREL)
                        if score > best_score:
                            best_score = score
                            best_id = tid

                if best_score >= REID_SIMILARITY_THRESHOLD:
                    if best_id == t["cand"]:
                        t["streak"] += 1
                    else:
                        t["cand"] = best_id
                        t["streak"] = 1
                    if t["streak"] >= REID_CONFIRM_FRAMES:
                        t["id"] = best_id
                        t["found"] = True
                        t["cand"] = None
                        t["streak"] = 0
                        claimed.add(best_id)
                        self.status.showMessage(
                            f"特徵比對成功！{self._kid_label(t)} 自動接續為 ID {best_id} (相似度: {best_score:.2f})", 3000
                        )
                else:
                    t["cand"] = None
                    t["streak"] = 0

            # 繪製標記框與判定警戒區
            by_id = {t["id"]: t for t in self.targets if t["found"]}
            for (x1, y1, x2, y2), track_id, cls_id in zip(xyxy, track_ids, class_ids):
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                current_boxes.append((track_id, x1, y1, x2, y2, int(cls_id)))

                target = by_id.get(track_id)
                is_person = (cls_id == PERSON_CLASS_ID)
                if target is not None:
                    color = target["color"]
                else:
                    color = COLOR_OTHER if is_person else COLOR_OBJECT
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3 if target else (2 if is_person else 1))

                cls_name = self.model.names.get(int(cls_id), "obj")
                label = f"KID {target['name']} {cls_name} id={track_id}" if target else f"{cls_name} id={track_id}"
                cv2.putText(annotated, label, (x1, max(y1 - 10, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

                foot_x, foot_y = get_foot_point(x1, y1, x2, y2)
                cv2.circle(annotated, (foot_x, foot_y), 5, COLOR_FOOT, -1)

                # 危險區模式：在區域內 = 危險；安全區模式：離開區域 = 危險
                if target is not None and self.zone_closed:
                    in_zone = is_inside_zone(self.zone_points, (foot_x, foot_y))
                    if in_zone != (self.zone_mode == ZONE_MODE_SAFE):
                        danger_targets.append(target)

        target_danger = bool(danger_targets)
        any_lost = any(not t["found"] for t in self.targets)
        if prev_found != [t["found"] for t in self.targets]:
            self._update_targets_label()

        self.boxes = current_boxes
        self._draw_zone(annotated)
        self._draw_status_overlay(annotated, danger_targets)
        self._show_frame(annotated)

        # 更新右側面板的大型狀態燈
        self._update_alert_indicator(any_lost, target_danger)

        # 語音警報：任一位幼童進入危險區 / 離開安全區 -> 播放媽媽預錄語音
        self._check_voice_alert(target_danger)

        # ---- 家長推播：有幼童處於危險狀態且語音已達觸發條件時，背景發送 Discord 截圖 ----
        if target_danger and self._in_zone_frames >= ALERT_ENTER_FRAMES:
            desc = "、".join(self._kid_label(t) for t in danger_targets)
            send_parent_alert(annotated, desc, self.zone_mode, self.parent_call_url())
            # 同時把家中通話畫面開好，家長一點連結媽媽的臉就會出現。
            # 不跟 Discord 冷卻綁在一起：通話自動關閉後孩子又回到危險時，即使 Discord 還在冷卻也要重新開
            if self.call_auto_action.isChecked() and not self._call_suppressed:
                self.start_call(auto=True)
        if not target_danger:
            self._call_suppressed = False  # 孩子脫離危險後，下次危險才能再自動開

        # 警報解除（孩子回到安全位置）時，自動關閉警報開啟的通話
        self._check_call_auto_close(target_danger)

    def _draw_zone(self, annotated):
        if self.drawing_rect and self.rect_start and self.rect_cur:
            cv2.rectangle(annotated, self.rect_start, self.rect_cur, COLOR_ZONE, 2)

        if not self.zone_points:
            return
        zone_color = COLOR_SAFE_ZONE if self.zone_mode == ZONE_MODE_SAFE else COLOR_ZONE
        pts = np.array(self.zone_points, dtype=np.int32)
        if self.zone_closed and len(pts) >= 3:
            overlay = annotated.copy()
            cv2.fillPoly(overlay, [pts], zone_color)
            cv2.addWeighted(overlay, 0.25, annotated, 0.75, 0, dst=annotated)
            cv2.polylines(annotated, [pts], isClosed=True, color=zone_color, thickness=2)
        else:
            cv2.polylines(annotated, [pts], isClosed=False, color=zone_color, thickness=2)
        for px, py in self.zone_points:
            cv2.circle(annotated, (px, py), 4, zone_color, -1)

    def _draw_status_overlay(self, annotated, danger_targets):
        safe_mode = self.zone_mode == ZONE_MODE_SAFE
        if self.drawing_rect:
            mode_text = "Drag to draw rect zone"
        elif self.drawing_zone:
            mode_text = f"Drawing zone... points={len(self.zone_points)}"
        elif self.zone_closed:
            mode_text = "Safe zone ready" if safe_mode else "Danger zone ready"
        else:
            mode_text = "No zone yet"
        cv2.putText(annotated, mode_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        if not self.targets:
            target_text = "No target locked"
        else:
            target_text = "Kids: " + "  ".join(
                f"{t['name']}:id{t['id']}" + ("" if t["found"] else "(searching)") for t in self.targets
            )
        cv2.putText(annotated, target_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        if self.zone_closed and any(t["found"] for t in self.targets):
            if danger_targets:
                who = ",".join(t["name"] for t in danger_targets)
                danger_text = f"DANGER: KID {who} LEFT SAFE ZONE!" if safe_mode else f"DANGER: KID {who} IN ZONE!"
                cv2.putText(annotated, danger_text, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            else:
                cv2.putText(annotated, "Safe", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    def _show_frame(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB) 
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg).scaled(
            self.video_label.width(),
            self.video_label.height(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.video_label.setPixmap(pixmap)

    def closeEvent(self, event):
        self.timer.stop()
        self.player.stop()
        if self.cap is not None:
            self.cap.stop()
        event.accept()


def main():
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
