import cv2
import numpy as np
import time
print("script started")
# ================== CONFIG ==================
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

LOWER_HSV = np.array([0, 30, 60])
UPPER_HSV = np.array([25, 200, 255])

RECT_W_FRAC = 0.35
RECT_H_FRAC = 0.25

DANGER_EDGE_DIST = 12     
WARNING_EDGE_DIST = 30    

# Fingertip smoothing
SMOOTHING_ALPHA = 0.7

KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
# ============================================

prev_fingertip = None


# ---------- Vision utilities ----------
def get_skin_mask(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER_HSV, UPPER_HSV)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL, 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL, 2)
    return mask


def largest_contour(mask):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(cnts, key=cv2.contourArea) if cnts else None


def normalize_contour(cnt):
    return cnt.reshape(-1, 2)


def find_fingertip(cnt):
    # Fingertip = top-most point
    cnt = normalize_contour(cnt)
    return tuple(cnt[np.argmin(cnt[:, 1])])


def smooth_point(prev, curr, alpha):
    if prev is None:
        return curr
    return (
        int(alpha * prev[0] + (1 - alpha) * curr[0]),
        int(alpha * prev[1] + (1 - alpha) * curr[1])
    )


# ---------- Geometry ----------
def point_inside_rect(pt, rect):
    x, y = pt
    x1, y1, x2, y2 = rect
    return x1 <= x <= x2 and y1 <= y <= y2


def point_to_rect_edge_distance(pt, rect):
    x, y = pt
    x1, y1, x2, y2 = rect
    return min(
        abs(x - x1),
        abs(x - x2),
        abs(y - y1),
        abs(y - y2)
    )


# ---------- Drawing ----------
def draw_overlay(frame, rect, fingertip, state, fps):
    x1, y1, x2, y2 = rect

    color = (
        (0, 255, 0) if state == "SAFE"
        else (0, 255, 255) if state == "WARNING"
        else (0, 0, 255)
    )

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

    if fingertip:
        cv2.circle(frame, fingertip, 8, (255, 0, 0), -1)

    cv2.putText(frame, f"State: {state}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

    if state == "DANGER":
        h, w = frame.shape[:2]
        cv2.putText(frame, "DANGER DANGER",
                    (w // 6, h // 2),
                    cv2.FONT_HERSHEY_DUPLEX, 2.0,
                    (0, 0, 255), 4)


# ---------- MAIN ----------
def main():
    global prev_fingertip

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print("❌ Cannot open camera")
        return

    # Virtual rectangle (centered)
    rw = int(FRAME_WIDTH * RECT_W_FRAC)
    rh = int(FRAME_HEIGHT * RECT_H_FRAC)
    rect = (
        (FRAME_WIDTH - rw) // 2,
        (FRAME_HEIGHT - rh) // 2,
        (FRAME_WIDTH + rw) // 2,
        (FRAME_HEIGHT + rh) // 2
    )

    prev_time = time.time()
    print("✅ Press 'q' to quit")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

            mask = get_skin_mask(frame)
            cnt = largest_contour(mask)

            fingertip = None

            if cnt is not None and cv2.contourArea(cnt) > 3000:
                cnt_norm = normalize_contour(cnt)
                x, y, w, h = cv2.boundingRect(cnt)

                # Ignore wrist → only upper part of hand
                upper_cnt = cnt_norm[cnt_norm[:, 1] < y + h * 0.6]

                if len(upper_cnt) > 0:
                    fingertip = find_fingertip(upper_cnt)
                    fingertip = smooth_point(prev_fingertip, fingertip, SMOOTHING_ALPHA)
                    prev_fingertip = fingertip

                cv2.drawContours(frame, [cnt], -1, (100, 255, 100), 2)

            state = "SAFE"

            if fingertip:
                inside = point_inside_rect(fingertip, rect)
                edge_dist = point_to_rect_edge_distance(fingertip, rect)

                if inside:
                    if edge_dist <= DANGER_EDGE_DIST:
                        state = "DANGER"
                    elif edge_dist <= WARNING_EDGE_DIST:
                        state = "WARNING"
                else:
                    if edge_dist <= WARNING_EDGE_DIST:
                        state = "WARNING"

            # -------- FPS --------
            now = time.time()
            fps = 1.0 / (now - prev_time) if now != prev_time else 0
            prev_time = now

            draw_overlay(frame, rect, fingertip, state, fps)
            cv2.imshow("Hand Boundary Demo", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("✅ Camera released safely")


if __name__ == "__main__":
    main()
