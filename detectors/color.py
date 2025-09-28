import cv2, numpy as np
from .base import BaseDetector

class ColorDetector(BaseDetector):
    def __init__(self, hsv=(38,220,200), tol=(30,120,120), min_area=20, s_floor=40, v_floor=40, merge_gap=10):
        self.hsv = list(hsv)
        self.tol = list(tol)
        self.kernel = np.ones((5,5), np.uint8)
        self.min_area = int(min_area)
        self.s_floor = int(s_floor)
        self.v_floor = int(v_floor)
        self.merge_gap = int(merge_gap)
        self.box_color = (0,255,0)
        self.text_color = (0,255,0)
        self.thickness = 2

    def set_draw(self, b=None, g=None, r=None, thickness=None):
        if b is not None and g is not None and r is not None:
            self.box_color = (int(b), int(g), int(r))
            self.text_color = self.box_color
        if thickness is not None:
            self.thickness = int(thickness)

    def set_draw_hex(self, hexstr):
        s = hexstr.lstrip("#")
        r = int(s[0:2],16); g = int(s[2:4],16); b = int(s[4:6],16)
        self.set_draw(b,g,r)

    def set_hsv(self, h, s, v, dh, ds, dv):
        self.hsv = [max(0, min(179, int(h))), max(0, min(255, int(s))), max(0, min(255, int(v)))]
        self.tol = [max(0, min(90, int(dh))), max(0, min(255, int(ds))), max(0, min(255, int(dv)))]

    def set_min_area(self, a):
        self.min_area = int(max(1, a))

    def set_merge_gap(self, g):
        self.merge_gap = int(max(0, g))

    def _mask(self, frame):
        hsv_img = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h,s,v = self.hsv
        dh,ds,dv = self.tol
        h_lo = (h - dh) % 180
        h_hi = (h + dh) % 180
        s_lo = max(self.s_floor, s - ds); s_hi = min(255, s + ds)
        v_lo = max(self.v_floor, v - dv); v_hi = min(255, v + dv)
        if h_lo <= h_hi:
            m = cv2.inRange(hsv_img, (h_lo,s_lo,v_lo), (h_hi,s_hi,v_hi))
        else:
            m = cv2.inRange(hsv_img, (0,s_lo,v_lo), (h_hi,s_hi,v_hi)) | cv2.inRange(hsv_img, (h_lo,s_lo,v_lo), (179,s_hi,v_hi))
        m = cv2.medianBlur(m, 3)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.kernel, iterations=1)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self.kernel, iterations=1)
        if self.merge_gap > 0:
            k = np.ones((self.merge_gap, self.merge_gap), np.uint8)
            m = cv2.dilate(m, k, iterations=1)
        return m

    def process(self, frame):
        m = self._mask(frame)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < self.min_area:
                continue
            cv2.rectangle(frame, (x,y), (x+w,y+h), self.box_color, self.thickness)
            cv2.putText(frame, f"Defect {area}", (x, y-6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.text_color, 2, cv2.LINE_AA)
        return frame

    def mask_frame(self, frame):
        m = self._mask(frame)
        return cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
