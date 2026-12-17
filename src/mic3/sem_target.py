"""SEM target proposals for RGB screenshots. Run with a screenshot path or call propose(screen.screenshot())."""
import cv2
import numpy as np


def propose(rgb):
    """Yield a field box and ranked (x, y, radius) circles in screenshot pixels for each candidate field."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # The live SEM field is textured gray, in contrast to the dark blue UI.
    mask = ((np.ptp(rgb, axis=2) < 5) & (gray > 55) & (gray < 180)).astype("uint8")
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), "uint8"))
    for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if w < 200 or abs(w / h - 4 / 3) > 0.06 or area < 0.65 * w * h:
            continue
        bright = (gray[y:y+h, x:x+w] > 149).astype("uint8")
        circles = []
        for contour in cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            (u, v), r = cv2.minEnclosingCircle(contour)
            if not (0.008*w < r < 0.035*w and 0.05*w < u < 0.95*w and 0.1*h < v < 0.9*h):
                continue
            if cv2.contourArea(contour) > 0.63 * np.pi * r**2:
                circles.append((float(x + u), float(y + v), r))
        # Prefer large round features near the centre, limiting the stage travel required.
        def rank(circle):
            cx, cy, radius = circle
            return radius / (1 + np.hypot((cx-x)/w - 0.5, (cy-y)/h - 0.5))
        if circles:
            yield tuple(map(int, (x, y, w, h))), sorted(circles, key=rank, reverse=True)


if __name__ == "__main__":
    import sys
    from PIL import Image
    for field, targets in propose(np.asarray(Image.open(sys.argv[1]).convert("RGB"))):
        print(field, len(targets), "candidates, top (x, y, radius)", tuple(round(v, 1) for v in targets[0]))
