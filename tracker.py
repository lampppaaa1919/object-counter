"""
Едноставно следење на повеќе објекти со најблизок центроид.

Секоја трага го памети центроидот на објектот од последната рамка во која
бил детектиран. Во секоја рамка:
  1. За секој пар (трага, детекција) се пресметува трошок:
       Евклидово растојание меѓу центроидите
       + тежина x Bhattacharyya растојание меѓу HSV хистограмите на бојата
     Хистограмите (cv2.calcHist со маска, histogram_mask_opencv.py) и
     cv2.compareHist се од предавањето CBIR-global-descriptors.pdf: два
     објекти блиску еден до друг, но со различна боја, полесно се разликуваат.
  2. Паровите се поврзуваат „алчно": прво парот со најмал трошок, па
     следниот најмал меѓу преостанатите траги и детекции, итн. Пар подалечен
     од max_distance не се поврзува.
  3. Поврзаните траги ја земаат новата позиција; неповрзаните детекции
     стануваат нови траги; трага без детекција повеќе од max_missed рамки
     по ред се брише (стои на последната позната позиција додека чека).
Трагата се прикажува и брои дури откако е поврзана min_hits рамки
(„потврдена"), за краткотраен шум да не стане објект.
"""
from collections import deque

import cv2


def color_histogram(frame, bbox, mask=None):
    """Нормализиран 2D HSV хистограм (H, S) на регионот на објектот
    (како RGBHistogram.describe од image_search_engine, но во HSV)."""
    x, y, w, h = bbox
    roi = frame[y:y + h, x:x + w]
    if roi.size == 0:
        return None
    m = mask[y:y + h, x:x + w] if mask is not None else None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], m, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist


class Track:
    def __init__(self, track_id, detection, trail_len=40):
        self.id = track_id
        self.position = detection.centroid
        self.bbox = detection.bbox
        self.hist = detection.hist
        self.hits = 1           # број рамки со успешна асоцијација
        self.missed = 0         # последователни рамки без детекција
        self.age = 1
        self.trail = deque([self.position], maxlen=trail_len)
        self.counted = False    # дали е изброена при минување на линијата

    def update(self, detection):
        self.position = detection.centroid
        self.bbox = detection.bbox
        if detection.hist is not None:
            self.hist = detection.hist
        self.hits += 1
        self.missed = 0
        self.age += 1
        self.trail.append(self.position)

    def mark_missed(self):
        self.missed += 1
        self.age += 1


class MultiObjectTracker:
    def __init__(self, max_distance=80, max_missed=25, min_hits=3, hist_weight=40.0,
                 border_margin=40):
        self.max_distance = max_distance
        self.max_missed = max_missed
        self.min_hits = min_hits
        self.hist_weight = hist_weight
        self.border_margin = border_margin
        self.tracks = []
        self._next_id = 1

    def _cost(self, track, det):
        tx, ty = track.position
        dx, dy = det.centroid
        dist = ((tx - dx) ** 2 + (ty - dy) ** 2) ** 0.5   # Евклидово растојание
        if dist > self.max_distance:
            return None
        cost = dist
        if self.hist_weight and track.hist is not None and det.hist is not None:
            cost += self.hist_weight * cv2.compareHist(track.hist, det.hist, cv2.HISTCMP_BHATTACHARYYA)
        return cost

    def update(self, detections, frame_shape=None):
        pairs = []
        for i, t in enumerate(self.tracks):
            for j, d in enumerate(detections):
                c = self._cost(t, d)
                if c is not None:
                    pairs.append((c, i, j))
        pairs.sort()
        used_t, used_d = set(), set()
        for c, i, j in pairs:                       # алчно: најмал трошок прв
            if i in used_t or j in used_d:
                continue
            self.tracks[i].update(detections[j])
            used_t.add(i); used_d.add(j)
        for i, t in enumerate(self.tracks):
            if i not in used_t:
                t.mark_missed()
        for j, d in enumerate(detections):
            if j not in used_d:
                self.tracks.append(Track(self._next_id, d))
                self._next_id += 1

        keep = [t for t in self.tracks if t.missed <= self.max_missed]
        if frame_shape is not None:
            # трага изгубена блиску до работ на кадарот (објектот излегол) веднаш
            # се брише, за да не ја преземе нов објект што влегува на истото место
            h, w = frame_shape[:2]
            m = self.border_margin
            inside = lambda t: m <= t.position[0] < w - m and m <= t.position[1] < h - m
            keep = [t for t in keep if t.missed == 0 or inside(t)]
        self.tracks = keep
        return self.confirmed_tracks()

    def confirmed_tracks(self):
        return [t for t in self.tracks if t.hits >= self.min_hits]
