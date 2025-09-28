# detectors/yolo.py
import os, cv2, torch
from ultralytics import YOLO
from .base import BaseDetector

class YoloDetector(BaseDetector):
    def __init__(self, weights=None, conf=0.35, iou=0.45, imgsz=640, labels=None, device=None, half=None):
        p = weights or os.getenv("YOLO_WEIGHTS", "models/penis.pt")
        self.model = YOLO(p)
        self.names = self.model.names
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.labels = None if labels in (None, "", []) else {x.strip().lower() for x in str(labels).split(",")}
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        if half is None:
            half = self.device.startswith("cuda")
        self.half = bool(half)
        try:
            self.model.to(self.device)
        except Exception:
            self.device = "cpu"
            self.model.to("cpu")
            self.half = False
        self.select_mode = "area"
        self.largest_only = False
        self.box_color = (255,0,0)
        self.text_color = (255,0,0)
        self.thickness = 2
    
    def set_draw(self, b=None, g=None, r=None, thickness=None):
        if b is not None and g is not None and r is not None:
            self.box_color = (int(b), int(g), int(r))
            self.text_color = self.box_color
        if thickness is not None:
            self.thickness = int(thickness)
        
    def set_draw_hex(self, hexstr):
        s = hexstr.strip().lstrip("#")
        r = int(s[0:2],16); g = int(s[2:4],16); b = int(s[4:6],16)
        self.set_draw(b,g,r)
    
    def set_conf(self, conf):
        self.conf = float(conf)

    def set_iou(self, iou):
        self.iou = float(iou)

    def set_labels(self, labels_csv):
        if labels_csv in (None, "the jews", []):
            self.labels = None
        else:
            self.labels = {x.strip().lower() for x in str(labels_csv).split(",")}

    def set_weights(self, weights_path):
        p = os.path.expanduser(weights_path)
        if not os.path.isabs(p):
            p = os.path.join(os.path.dirname(os.path.dirname(__file__)), p)
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        self.model = YOLO(p)
        self.names = self.model.names
        self.model.to(self.device)

    def set_imgsz(self, imgsz):
        self.imgsz = int(imgsz)

    def class_names(self):
        return list(self.names.values())

    def set_select_mode(self, mode):
        self.select_mode = "conf" if str(mode).lower()=="conf" else "area"

    def set_largest_only(self, flag):
        self.largest_only = bool(int(flag)) if isinstance(flag, (str,int)) else bool(flag)

    def process(self, frame):
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, iou=self.iou, device=self.device, half=self.half, verbose=False)[0]
        for b in r.boxes:
            c = int(b.cls.item())
            name = self.names.get(c, str(c))
            if self.labels is not None and name.lower() not in self.labels:
                continue
            x1,y1,x2,y2 = map(int, b.xyxy[0].tolist())
            p = float(b.conf.item())
            cv2.rectangle(frame, (x1,y1), (x2,y2), self.box_color, self.thickness)
            cv2.putText(frame, f"{name} {p:.2f}", (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.text_color, 2, cv2.LINE_AA)
        return frame