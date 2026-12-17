"""
Евиденција и извештај за секој следен објект.

ObjectLog се повикува во секоја рамка со потврдените траги и за секој ID
памети:
  - рамка и време на појавување, центроид и граничен правоаголник тогаш,
  - рамка и време на исчезнување (последна рамка со вистинска детекција),
    центроид и правоаголник тогаш,
  - низ кој раб на кадарот излегол објектот (или „на крај на видеото"),
  - поминат пат во пиксели, дали е изброен на линијата и во која насока,

Од ова се прават:
  objekti.csv     - една редица по објект (за Excel / понатамошна анализа),
  trajektorii.png - позадина со траекторијата на секој објект.
"""
import csv
import math

import cv2


def fmt_time(sec):
    m, s = divmod(sec, 60)
    return f"{int(m):02d}:{s:05.2f}"


# бои за ID на објектите (BGR)
PALETA = [(255, 128, 0), (0, 200, 255), (255, 0, 255), (0, 255, 128), (255, 255, 0), (128, 0, 255),
          (0, 128, 255), (255, 0, 128), (128, 255, 0), (0, 255, 255), (200, 200, 255), (255, 200, 128)]


def color_for(object_id):
    return PALETA[object_id % len(PALETA)]


class ObjectLog:
    def __init__(self, fps, width, height, border_margin=40):
        self.fps = fps
        self.width, self.height = width, height
        self.margin = border_margin
        self.objects = {}        # id -> dict
        self.frames = 0

    def update(self, tracks, frame_idx):
        self.frames = frame_idx + 1
        for t in tracks:
            if t.missed > 0:      # само рамки со вистинска детекција
                continue
            cx, cy = t.trail[-1]
            o = self.objects.get(t.id)
            if o is None:
                # трагата се потврдува по min_hits рамки; појавувањето е
                # рамката кога е родена (age-1 рамки порано), на позиција trail[0]
                born = max(0, frame_idx - (t.age - 1))
                fx, fy = t.trail[0] if len(t.trail) >= t.hits else (cx, cy)
                o = self.objects[t.id] = dict(
                    id=t.id, first_frame=born, first_pos=(fx, fy), first_bbox=t.bbox,
                    path=[(fx, fy)], length=0.0,
                    direction="", cross_frame=None)
            px, py = o["path"][-1]
            o["length"] += math.hypot(cx - px, cy - py)
            o["path"].append((cx, cy))
            o["last_frame"] = frame_idx
            o["last_pos"] = (cx, cy)
            o["last_bbox"] = t.bbox

    def add_crossings(self, events):
        for fr, tid, d in events:
            if tid in self.objects:
                o = self.objects[tid]
                name = "влез" if d == "in" else "излез"
                # објект што се вратил назад ја поминал линијата повеќе пати
                o["direction"] = o["direction"] + ", " + name if o["direction"] else name
                if o["cross_frame"] is None:
                    o["cross_frame"] = fr

    def _exit_edge(self, o):
        if o["last_frame"] >= self.frames - 2:
            return "крај на видеото"
        x, y, w, h = o["last_bbox"]
        m = self.margin
        d = {"лево": x, "десно": self.width - (x + w), "горе": y, "долу": self.height - (y + h)}
        edge = min(d, key=d.get)
        return edge + " раб" if d[edge] <= m else "во кадарот (изгубен)"

    def rows(self, min_frames=1):
        out = []
        for o in sorted(self.objects.values(), key=lambda o: o["id"]):
            n = o["last_frame"] - o["first_frame"] + 1
            if n < min_frames:
                continue
            t1, t2 = o["first_frame"] / self.fps, o["last_frame"] / self.fps
            fx, fy = o["first_pos"]; lx, ly = o["last_pos"]
            out.append(dict(
                id=o["id"],
                pojava_ramka=o["first_frame"], pojava_s=round(t1, 2), pojava_vreme=fmt_time(t1),
                pojava_x=round(fx), pojava_y=round(fy), pojava_bbox="{} {} {} {}".format(*o["first_bbox"]),
                ischeznuva_ramka=o["last_frame"], ischeznuva_s=round(t2, 2), ischeznuva_vreme=fmt_time(t2),
                ischeznuva_x=round(lx), ischeznuva_y=round(ly), ischeznuva_bbox="{} {} {} {}".format(*o["last_bbox"]),
                vremetraenje_s=round(t2 - t1, 2), pat_px=round(o["length"]),
                izlez_niz=self._exit_edge(o), izbroen=o["direction"] or "не",
                premin_s=round(o["cross_frame"] / self.fps, 2) if o["cross_frame"] is not None else ""))
        return out

    def write_csv(self, path, min_frames=1):
        rows = self.rows(min_frames)
        with open(path, "w", newline="", encoding="utf-8-sig") as f:   # utf-8-sig -> Excel ја чита кирилицата
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["id"])
            w.writeheader()
            w.writerows(rows)
        return rows

    def trajectory_image(self, background, line=None, min_frames=1):
        img = background.copy()
        keep = {r["id"] for r in self.rows(min_frames)}
        for o in self.objects.values():
            if o["id"] not in keep:
                continue
            col = color_for(o["id"])
            pts = [(int(x), int(y)) for x, y in o["path"]]
            for p, q in zip(pts, pts[1:]):
                cv2.line(img, p, q, col, 2)
            cv2.circle(img, pts[0], 5, (0, 255, 0), -1)        # појава = зелено
            cv2.circle(img, pts[-1], 5, (0, 0, 255), -1)       # исчезнување = црвено
            cv2.putText(img, str(o["id"]), (pts[0][0] + 6, pts[0][1] + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        if line is not None:
            cv2.line(img, tuple(map(int, line[0])), tuple(map(int, line[1])), (0, 255, 255), 2)
        return img
