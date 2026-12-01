"""
Week 5 串流讀取：背景執行緒不斷讀影像，「只保留最新一幀」。

為什麼需要：
  舊手機(IP Webcam App)經 Wi-Fi 傳來的影像，OpenCV 會先排隊放在緩衝區。
  YOLO 一幀要算幾十毫秒，比影像進來的速度慢，直接用 cap.read() 會越讀越舊，
  畫面延遲從 0.5 秒慢慢變成好幾秒，警報也跟著慢。
  這裡用一條背景執行緒一直讀，把舊的丟掉，主程式永遠拿到「現在」的畫面。

另外處理斷線：讀不到畫面時會自動釋放並重新連線(Wi-Fi 不穩、手機 App 被切到背景時很常見)。

這個檔案不碰 YOLO、不碰網頁，可以單獨測試(見 tests/test_stream_reader.py)。
"""

import threading
import time

import cv2


TIMEOUT_MS = 5000   # 網路串流開啟 / 讀取的逾時


def open_capture(source):
    """
    網路串流要設逾時：線被拔掉或 Wi-Fi 斷掉時，OpenCV 預設會卡在讀取約 30 秒才發現，
    這段時間不會重連。設成 5 秒，斷線後很快就能接回來。
    """
    if isinstance(source, str):
        return cv2.VideoCapture(source, cv2.CAP_FFMPEG,
                                [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, TIMEOUT_MS,
                                 cv2.CAP_PROP_READ_TIMEOUT_MSEC, TIMEOUT_MS])
    return cv2.VideoCapture(source)


class LatestFrameReader:
    def __init__(self, source, reconnect_seconds=2.0, opener=open_capture):
        self.source = source
        self.reconnect_seconds = reconnect_seconds
        self._opener = opener          # 測試時可以換成假的攝影機
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0                  # 每讀到一幀 +1
        self._taken = 0                # 主程式已經拿走到第幾幀
        self._stop = False
        self.connected = False
        self.reconnects = 0
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()
        return self

    def _run(self):
        cap = None
        while not self._stop:
            if cap is None:
                cap = self._opener(self.source)
                if not cap.isOpened():
                    cap.release()
                    cap = None
                    self._wait(self.reconnect_seconds)
                    continue
            ok, frame = cap.read()
            if not ok:
                # 斷線：釋放後等一下再重連
                self.connected = False
                self.reconnects += 1
                cap.release()
                cap = None
                self._wait(self.reconnect_seconds)
                continue
            with self._cond:
                self._frame = frame
                self._seq += 1
                self.connected = True
                self._cond.notify_all()
        if cap is not None:
            cap.release()

    def _wait(self, seconds):
        """可被 stop() 提早打斷的 sleep"""
        end = time.monotonic() + seconds
        while not self._stop and time.monotonic() < end:
            time.sleep(0.05)

    def read(self, timeout=1.0):
        """
        回傳 (ok, frame)。會等到有「還沒拿過的新畫面」才回傳，同一幀不會給兩次；
        等超過 timeout 秒還沒有新畫面(斷線中)就回傳 (False, None)。
        """
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq != self._taken or self._stop, timeout):
                return False, None
            if self._stop:
                return False, None
            self._taken = self._seq
            return True, self._frame

    @property
    def frames_read(self):
        return self._seq

    def stop(self):
        self._stop = True
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=3)
