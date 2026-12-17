"""
Детекција на подвижни објекти со одземање на позадина.

Секој чекор е од материјалите на предметот (во заградите е фајлот од зипот):
  1. Сиви нијанси (cv2.cvtColor) и Гаусово замаглување (Filters/gaussian.py).
  2. Опционално CLAHE (Histograms/adaptive_hist_equalization.py).
  3. Позадина како тековен просек со cv2.addWeighted и разлика со cv2.absdiff
     (Examples/Video Background Subtraction/Background_Subtraction.py).
  4. Праг на разликата: Otsu (Examples (2)/otsu_thresholding.py) или фиксен.
  5. Морфологија: отворање, затворање, дилатација
     (Examples (3)/small_hole_removal.py, binary_dilation.py).
  6. Пополнување дупки: контурите се цртаат полни (drawContours со -1).
  7. Региони: контури (Examples (5)/detect_bright_spots.py) или означување
     региони со skimage measure.label (истиот пример, RegionlabelingAndCounting.pdf).
  8. Граничен правоаголник, површина и сооднос висина/ширина.
"""
import cv2
import numpy as np

from tracker import color_histogram


# Тип на објект: се одвојува по големина и по обликот на граничниот
# правоаголник (сооднос висина/ширина). upright = издолжен структурен
# елемент за затворање (глава, труп и нозе на човек се спојуваат).
OBJECT_TYPES = {
    "site":   dict(ime="сите подвижни објекти", min_area=400,  aspect=(0.0, 99.0), max_distance=80,
                   upright=False),
    "lugje":  dict(ime="луѓе (пешаци)",          min_area=600,  aspect=(1.0, 5.0),  max_distance=80,
                   upright=True),
    "vozila": dict(ime="возила",                 min_area=1500, aspect=(0.2, 1.3),  max_distance=120,
                   upright=False),
}


class Detection:
    def __init__(self, x, y, w, h, area, hist=None):
        self.x, self.y, self.w, self.h = int(x), int(y), int(w), int(h)
        self.area = area
        self.hist = hist          # HSV хистограм на бојата (за следењето)

    @property
    def centroid(self):
        return (self.x + self.w / 2.0, self.y + self.h / 2.0)

    @property
    def bbox(self):
        return (self.x, self.y, self.w, self.h)


class BackgroundDetector:
    def __init__(self, min_area=400, aspect=(0.0, 99.0), upright=False, alpha=0.95,
                 threshold="otsu", min_threshold=25, clahe=False, regions="konturi",
                 use_histograms=True, blur=5, kernel=3, dilate_iter=2):
        if regions not in ("konturi", "oznacuvanje"):
            raise ValueError("Непознат начин за региони: " + regions)
        self.min_area = min_area
        self.aspect = aspect
        self.alpha = alpha                  # тежина на старата позадина (0.95 како во вежбата)
        self.threshold = threshold          # "otsu" или број
        self.min_threshold = min_threshold  # Otsu никогаш под ова (кога нема движење)
        self.regions = regions
        self.use_histograms = use_histograms
        self.blur = blur
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if clahe else None
        self.kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
        if upright:
            self.kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel * 3, kernel * 7))
        else:
            self.kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel * 3, kernel * 3))
        self.dilate_iter = dilate_iter
        self.background = None              # позадина во сиви нијанси
        self.background_color = None        # позадина во боја (за сликата со траектории)
        self.last_mask = None

    def foreground_mask(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.clahe is not None:
            gray = self.clahe.apply(gray)
        gray = cv2.GaussianBlur(gray, (self.blur, self.blur), 0)

        if self.background is None:
            self.background = gray
            self.background_color = frame.copy()
            self.last_mask = np.zeros(gray.shape, np.uint8)
            return self.last_mask

        diff = cv2.absdiff(gray, self.background)

        if self.threshold == "otsu":
            t, fg = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            if t < self.min_threshold:
                # без движење хистограмот не е бимодален и Otsu дава премал праг
                t, fg = cv2.threshold(diff, self.min_threshold, 255, cv2.THRESH_BINARY)
        else:
            t, fg = cv2.threshold(diff, float(self.threshold), 255, cv2.THRESH_BINARY)

        # тековен просек: B = alpha * B + (1 - alpha) * F, како во вежбата, но само
        # каде нема објект (маска со bitwise_and), за објектот што стои или оди
        # бавно да не „влезе" во позадината и да остави лажна трага
        self._update_background(gray, frame, fg)

        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.kernel_open)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.kernel_close)
        fg = cv2.dilate(fg, self.kernel_open, iterations=self.dilate_iter)

        # пополнување дупки: секоја надворешна контура се црта полна
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fg = np.zeros(fg.shape, np.uint8)
        cv2.drawContours(fg, contours, -1, 255, -1)
        self.last_mask = fg
        return fg

    def _update_background(self, gray, frame, fg):
        bg_mask = cv2.bitwise_not(cv2.dilate(fg, self.kernel_close))
        new_bg = cv2.addWeighted(self.background, self.alpha, gray, 1 - self.alpha, 0)
        self.background = cv2.add(cv2.bitwise_and(new_bg, new_bg, mask=bg_mask),
                                  cv2.bitwise_and(self.background, self.background, mask=cv2.bitwise_not(bg_mask)))
        new_col = cv2.addWeighted(self.background_color, self.alpha, frame, 1 - self.alpha, 0)
        self.background_color = cv2.add(cv2.bitwise_and(new_col, new_col, mask=bg_mask),
                                        cv2.bitwise_and(self.background_color, self.background_color,
                                                        mask=cv2.bitwise_not(bg_mask)))

    def regions_of(self, fg):
        """Листа (контура, површина) за секој регион доволно голем за објект."""
        out = []
        if self.regions == "oznacuvanje":
            # означување региони како во detect_bright_spots.py
            from skimage import measure
            labels = measure.label(fg, background=0)
            for label in np.unique(labels):
                if label == 0:
                    continue
                label_mask = np.zeros(fg.shape, np.uint8)
                label_mask[labels == label] = 255
                num_pixels = cv2.countNonZero(label_mask)
                if num_pixels < self.min_area:
                    continue
                cnts, _ = cv2.findContours(label_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                out.append((max(cnts, key=cv2.contourArea), num_pixels))
        else:
            contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                area = cv2.contourArea(c)
                if area >= self.min_area:
                    out.append((c, area))
        return out

    def detect(self, frame):
        fg = self.foreground_mask(frame)
        detections = []
        for c, area in self.regions_of(fg):
            x, y, w, h = cv2.boundingRect(c)
            if not (self.aspect[0] <= h / max(w, 1) <= self.aspect[1]):
                continue   # облик што не одговара на бараниот тип објект
            det = Detection(x, y, w, h, area)
            if self.use_histograms:
                mask = np.zeros(fg.shape, np.uint8)
                cv2.drawContours(mask, [c], -1, 255, -1)
                det.hist = color_histogram(frame, det.bbox, mask)
            detections.append(det)
        return detections
