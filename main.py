"""
Апликација за броење и следење на објекти во видео.

Вградени примери (резултатите се во izlez/<пример>/):
    python main.py --primer lugje
    python main.py --primer sliki
    python main.py --primer preklop

Свое видео:
    python main.py --video video.mp4 --fps 25 --line 0,300,768,300 --show
    python main.py --video 0 --show                  # веб-камера

Копчиња (со --show): q / Esc = излез, p = пауза, m = прикажи/скриј маска.
"""
import argparse
import csv
import json
import os
import time

import cv2

from counter import LineCounter
from detector import OBJECT_TYPES, BackgroundDetector
from report import ObjectLog, color_for
from tracker import MultiObjectTracker


HERE = os.path.dirname(os.path.abspath(__file__))
VIDEA = os.path.join(HERE, "primeri", "videa")
PRIMERI = {
    # vtest.avi од примерите на OpenCV, 10 рамки во секунда
    "lugje": dict(video=os.path.join(VIDEA, "lugje.avi"), fps=10.0, line="384,0,384,576", objekt="lugje"),
    # синтетичко видео со облици, позната точна бројка (sliki_tocno.csv)
    "sliki": dict(video=os.path.join(VIDEA, "sliki.mp4"), fps=25.0, line=None, objekt="site"),
    # синтетичко, потешко: патеките се сечат и столб ги покрива објектите (preklop_tocno.csv)
    "preklop": dict(video=os.path.join(VIDEA, "preklop.mp4"), fps=25.0, line=None, objekt="site"),
}


def draw(frame, tracks, counter, mask=None, fps=None, show_mask=True):
    out = frame.copy()
    a = tuple(map(int, counter.a)); b = tuple(map(int, counter.b))
    cv2.line(out, a, b, (0, 255, 255), 2)
    for t in tracks:
        if t.missed > 0:
            continue          # трага што чека (без детекција во оваа рамка) не се црта
        col = color_for(t.id)
        x, y, w, h = t.bbox
        cv2.rectangle(out, (x, y), (x + w, y + h), col, 2)
        pts = [(int(px), int(py)) for px, py in t.trail]
        for p, q in zip(pts, pts[1:]):
            cv2.line(out, p, q, col, 2)
        cx, cy = map(int, t.position)
        cv2.circle(out, (cx, cy), 4, (0, 255, 0) if t.counted else (0, 0, 255), -1)
        cv2.putText(out, f"ID {t.id}", (x, max(15, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    # панел со резултати
    cv2.rectangle(out, (0, 0), (260, 85), (0, 0, 0), -1)
    cv2.putText(out, f"Vkupno: {counter.total}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(out, f"Vlez: {counter.count_in}  Izlez: {counter.count_out}", (10, 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if fps is not None:
        cv2.putText(out, f"Aktivni: {sum(t.missed == 0 for t in tracks)}  FPS: {fps:.1f}", (10, 76),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    if show_mask and mask is not None:
        h, w = out.shape[:2]
        small = cv2.resize(mask, (w // 4, h // 4))
        out[h - small.shape[0]:h, w - small.shape[1]:w] = cv2.merge([small, small, small])
    return out


def parse_line(s, width, height):
    if not s:
        return (0, height // 2), (width, height // 2)   # хоризонтална линија на средина
    vals = [int(v) for v in s.split(",")]
    if len(vals) != 4:
        raise ValueError("--line очекува x1,y1,x2,y2")
    return (vals[0], vals[1]), (vals[2], vals[3])


def process_video(video, line=None, min_area=400, max_distance=80, max_missed=25, min_hits=3,
                  hist_weight=40.0, output=None, csv_path=None, show=False, max_frames=None,
                  snapshot_frames=(), snapshot_prefix="snapshot", verbose=True,
                  report_dir=None, min_report_frames=5, aspect=(0.0, 99.0), upright=False,
                  threshold="otsu", alpha=0.95, clahe=False, regions="konturi", fps=25.0):
    src = int(video) if str(video).isdigit() else video
    cap = cv2.VideoCapture(src)
    ok, frame = cap.read()
    if not ok:
        raise IOError(f"Не може да се отвори видеото: {video}")
    height, width = frame.shape[:2]

    a, b = parse_line(line, width, height)
    detector = BackgroundDetector(min_area=min_area, aspect=aspect, upright=upright, alpha=alpha,
                                  threshold=threshold, clahe=clahe, regions=regions,
                                  use_histograms=hist_weight > 0)
    tracker = MultiObjectTracker(max_distance=max_distance, max_missed=max_missed, min_hits=min_hits,
                                 hist_weight=hist_weight)
    counter = LineCounter(a, b)
    log = ObjectLog(fps, width, height, border_margin=tracker.border_margin)

    writer = None
    if output:
        # исто како во вежбата Background_Subtraction.py: MJPG во .avi
        writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'), fps, (width, height), True)

    frame_idx, show_mask, t0, speed = 0, True, time.time(), 0.0
    try:
        while ok:
            t_start = time.time()
            detections = detector.detect(frame)
            tracks = tracker.update(detections, frame.shape)
            counter.update(tracks, frame_idx)
            log.update(tracks, frame_idx)
            dt = time.time() - t_start
            speed = 0.9 * speed + 0.1 * (1.0 / dt if dt > 0 else 0)

            vis = draw(frame, tracks, counter, detector.last_mask, speed, show_mask)
            if writer is not None:
                writer.write(vis)
            if frame_idx in snapshot_frames:
                cv2.imwrite(f"{snapshot_prefix}_{frame_idx:04d}.png", vis)
                cv2.imwrite(f"{snapshot_prefix}_{frame_idx:04d}_mask.png", detector.last_mask)
            if show:
                cv2.imshow("Broenje i sledenje na objekti", vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("p"):
                    cv2.waitKey(0)
                if key == ord("m"):
                    show_mask = not show_mask
            frame_idx += 1
            if max_frames and frame_idx >= max_frames:
                break
            ok, frame = cap.read()
    except KeyboardInterrupt:
        print("Прекинато, зачувувам резултати...")

    cap.release()
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()

    if csv_path:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["frame", "time_s", "track_id", "direction"])
            for fr, tid, d in counter.events:
                w.writerow([fr, round(fr / fps, 2), tid, d])

    log.add_crossings(counter.events)
    stats = {
        "frames": frame_idx,
        "total": counter.total,
        "in": counter.count_in,
        "out": counter.count_out,
        "unique_tracks": tracker._next_id - 1,
        "processing_fps": round(frame_idx / max(time.time() - t0, 1e-6), 1),
        "line": [list(a), list(b)],
    }
    if report_dir:
        os.makedirs(report_dir, exist_ok=True)
        rows = log.write_csv(os.path.join(report_dir, "objekti.csv"), min_report_frames)
        traj = log.trajectory_image(detector.background_color, (a, b), min_report_frames)
        cv2.imwrite(os.path.join(report_dir, "trajektorii.png"), traj)
        stats["objects_in_report"] = len(rows)
    if verbose:
        print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


def main():
    p = argparse.ArgumentParser(description="Броење и следење на објекти во видео (OpenCV)")
    p.add_argument("--primer", choices=sorted(PRIMERI), help="вграден пример: lugje, sliki или preklop")
    p.add_argument("--video", help="видео фајл или број на камера (0)")
    p.add_argument("--fps", type=float, default=None, help="рамки во секунда на видеото (за времињата во CSV), стандардно 25")
    p.add_argument("--objekt", choices=sorted(OBJECT_TYPES), default=None,
                   help="тип на објект: lugje, vozila или site (сите подвижни)")
    p.add_argument("--line", default=None, help="линија за броење x1,y1,x2,y2 (стандардно: хоризонтална на средина)")
    p.add_argument("--prag", default="otsu", help="праг на разликата од позадината: otsu или број 0-255")
    p.add_argument("--alpha", type=float, default=0.95, help="тежина на старата позадина во тековниот просек")
    p.add_argument("--clahe", action="store_true", help="CLAHE пред одземањето позадина")
    p.add_argument("--regioni", default="konturi", choices=["konturi", "oznacuvanje"],
                   help="наоѓање објекти во маската: konturi (findContours) или oznacuvanje (skimage measure.label)")
    p.add_argument("--min-area", type=int, default=None, help="најмала површина на објект (пиксели)")
    p.add_argument("--max-distance", type=float, default=None, help="најголемо поместување меѓу рамки (пиксели)")
    p.add_argument("--max-missed", type=int, default=25, help="колку рамки трага може да биде без детекција")
    p.add_argument("--min-hits", type=int, default=3, help="погодоци за потврда на трага")
    p.add_argument("--hist-weight", type=float, default=40.0, help="тежина на хистограмот на бои (0 = исклучено)")
    p.add_argument("--izlez", default=None, help="папка за резултати (стандардно izlez/<име>)")
    p.add_argument("--show", action="store_true", help="прикажи го видеото во живо")
    p.add_argument("--min-report-frames", type=int, default=5, help="најкратка трага (рамки) во objekti.csv")
    p.add_argument("--max-frames", type=int, default=None)
    args = p.parse_args()

    if args.primer:
        cfg = PRIMERI[args.primer]
        video, line, objekt, name = cfg["video"], args.line or cfg["line"], args.objekt or cfg["objekt"], args.primer
        fps = args.fps or cfg["fps"]
    elif args.video:
        video, line, objekt = args.video, args.line, args.objekt or "site"
        name = "kamera" if str(video).isdigit() else os.path.splitext(os.path.basename(video))[0]
        fps = args.fps or 25.0
    else:
        p.error("задај --primer lugje|sliki|preklop или --video <фајл>")

    tip = OBJECT_TYPES[objekt]
    izlez = args.izlez or os.path.join(HERE, "izlez", name)
    os.makedirs(izlez, exist_ok=True)
    print(f"Видео: {video} | тип на објект: {tip['ime']} | излез: {izlez}")
    process_video(video, line, args.min_area or tip["min_area"], args.max_distance or tip["max_distance"],
                  args.max_missed, args.min_hits, args.hist_weight,
                  output=os.path.join(izlez, "rezultat.avi"), csv_path=os.path.join(izlez, "nastani.csv"),
                  show=args.show, max_frames=args.max_frames, report_dir=izlez,
                  min_report_frames=args.min_report_frames, aspect=tip["aspect"], upright=tip["upright"],
                  threshold=args.prag if args.prag == "otsu" else float(args.prag), alpha=args.alpha,
                  clahe=args.clahe, regions=args.regioni, fps=fps)
    print(f"Резултати во: {izlez}  (rezultat.avi, objekti.csv, nastani.csv, trajektorii.png)")


if __name__ == "__main__":
    main()
