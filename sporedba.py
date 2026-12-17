"""
Споредба на техниките за детекција на вградените примери.

Ги пушта истите видеа со различни поставки (праг, CLAHE, означување
региони, хистограм на бои) и печати табела: изброени премини, точен број
(кај синтетичките примери), следени објекти и брзина на обработка.

    python sporedba.py                  # сите примери
    python sporedba.py --primeri sliki  # само еден
    python sporedba.py --md sporedba.md # табела и во Markdown фајл
"""
import argparse
import csv
import os
import tempfile

from detector import OBJECT_TYPES
from main import PRIMERI, process_video

# (име, поставки за process_video)
POSTAVKI = [
    ("Otsu (стандардно)",               dict()),
    ("фиксен праг 30",                  dict(threshold=30.0)),
    ("Otsu + CLAHE",                    dict(clahe=True)),
    ("Otsu + означување региони",       dict(regions="oznacuvanje")),
    ("Otsu, без хистограм на бои",      dict(hist_weight=0.0)),
]


def tocen_broj(video):
    gt = os.path.splitext(video)[0] + "_tocno.csv"
    if not os.path.exists(gt):
        return None
    with open(gt, encoding="utf-8") as f:
        return sum(1 for r in csv.DictReader(f) if r["nasoka"] in ("in", "out"))


def main():
    p = argparse.ArgumentParser(description="Споредба на техники за детекција")
    p.add_argument("--primeri", nargs="+", default=["sliki", "preklop", "lugje"], choices=sorted(PRIMERI))
    p.add_argument("--md", default=None, help="зачувај ја табелата во Markdown фајл")
    args = p.parse_args()

    redovi = []
    for primer in args.primeri:
        cfg = PRIMERI[primer]
        video = cfg["video"]
        if not os.path.exists(video):
            print(f"Го нема {video}")
            continue
        tip = OBJECT_TYPES[cfg["objekt"]]
        tocno = tocen_broj(video)
        for ime, kw in POSTAVKI:
            with tempfile.TemporaryDirectory() as tmp:
                st = process_video(video, cfg["line"], min_area=tip["min_area"],
                                   max_distance=tip["max_distance"], aspect=tip["aspect"],
                                   upright=tip["upright"],
                                   report_dir=tmp, verbose=False, fps=cfg["fps"], **kw)
            red = dict(primer=primer, postavka=ime, izbroeni=st["total"],
                       tocno="" if tocno is None else tocno,
                       objekti=st["objects_in_report"], fps=st["processing_fps"])
            redovi.append(red)
            print(f"{primer:8s} {ime:34s} изброени {red['izbroeni']:3d}  точно {str(red['tocno']):>3s}  "
                  f"објекти {red['objekti']:3d}  {red['fps']:6.1f} fps")

    tabela = ["| Пример | Поставка | Изброени | Точно | Следени објекти | Брзина (fps) |",
              "| --- | --- | --- | --- | --- | --- |"]
    tabela += [f"| {r['primer']} | {r['postavka']} | {r['izbroeni']} | {r['tocno'] or '-'} | "
               f"{r['objekti']} | {r['fps']} |" for r in redovi]
    print("\n" + "\n".join(tabela))
    if args.md:
        with open(args.md, "w", encoding="utf-8") as f:
            f.write("\n".join(tabela) + "\n")


if __name__ == "__main__":
    main()
