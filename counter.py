"""
Броење објекти кои минуваат преку виртуелна линија.

Линијата е зададена со две точки A и B. Знакот на векторскиот производ
(B - A) x (P - A) кажува на која страна од линијата е центроидот P; поделен
со |B - A|, тоа е растојанието (со знак) од точката до линијата.

За секоја трага се памети страната на која била. Кога страната ќе се
промени, тоа е премин: од негативна кон позитивна страна е „влез", обратно
„излез". Точките поблиску од `margin` пиксели до линијата не ја менуваат
страната, за објект што стои на самата линија и малку се ниша да не се
брои повеќе пати. Ако објектот се врати назад, тоа е нов премин.
"""
import math


def _side(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


class LineCounter:
    def __init__(self, a, b, margin=10.0):
        self.a = tuple(map(float, a))
        self.b = tuple(map(float, b))
        self.margin = margin
        self.count_in = 0     # од негативна кон позитивна страна
        self.count_out = 0    # од позитивна кон негативна страна
        self.events = []      # (рамка, id, насока)
        self._state = {}      # трага id -> последна страна (+1 / -1)
        dx, dy = self.b[0] - self.a[0], self.b[1] - self.a[1]
        self._len2 = max(dx * dx + dy * dy, 1e-9)

    @property
    def total(self):
        return self.count_in + self.count_out

    def _measure(self, p):
        """Растојание (со знак) до линијата и дали точката е наспроти отсечката."""
        dist = _side(self.a, self.b, p) / math.sqrt(self._len2)
        t = ((p[0] - self.a[0]) * (self.b[0] - self.a[0]) +
             (p[1] - self.a[1]) * (self.b[1] - self.a[1])) / self._len2
        return dist, 0.0 <= t <= 1.0

    def update(self, tracks, frame_idx):
        for t in tracks:
            if t.missed > 0:
                continue          # само вистински детекции
            dist, on_segment = self._measure(t.position)
            if not on_segment or abs(dist) < self.margin:
                continue
            side = 1 if dist > 0 else -1
            prev = self._state.get(t.id)
            self._state[t.id] = side
            if prev is None or prev == side:
                continue
            # за линија од лево кон десно: „in" = движење надолу, „out" = нагоре
            direction = "in" if prev < 0 else "out"
            if direction == "in":
                self.count_in += 1
            else:
                self.count_out += 1
            t.counted = True
            self.events.append((frame_idx, t.id, direction))
