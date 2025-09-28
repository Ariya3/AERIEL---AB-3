import cv2

def _open_any(idx):
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, 0):
        cap = cv2.VideoCapture(idx, backend)
        if cap.isOpened():
            return cap, backend
        cap.release()
    return None, None

class Camera:
    def __init__(self, src=1, width=640, height=360, fps=30, fourcc=None):
        self.cap, self.backend = _open_any(src)
        if not self.cap:
            raise RuntimeError("Camera open failed")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        self.cap.set(cv2.CAP_PROP_FPS, float(fps))


    def read(self):
        ok, f = self.cap.read()
        return f if ok else None

    def set_resolution(self, w, h):
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(w))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(h))

    def set_fps(self, fps):
        self.cap.set(cv2.CAP_PROP_FPS, float(fps))

    def try_fourcc(self, code):
        try:
            c = cv2.VideoWriter_fourcc(*code)
            self.cap.set(cv2.CAP_PROP_FOURCC, c)
            got = int(self.cap.get(cv2.CAP_PROP_FOURCC))
            return got != 0
        except Exception:
            return False

    def release(self):
        if getattr(self, "cap", None):
            self.cap.release()
