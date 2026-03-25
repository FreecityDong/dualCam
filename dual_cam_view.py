import cv2
import numpy as np


def open_camera(index: int, width: int = 640, height: int = 480):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def fit_to_vga(frame, target_w: int = 640, target_h: int = 480):
    h, w = frame.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((target_h, target_w, 3), dtype=np.uint8)

    scale = min(target_w / w, target_h / h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    x0 = (target_w - new_w) // 2
    y0 = (target_h - new_h) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def main():
    vga_w, vga_h = 640, 480
    cam0 = open_camera(0, vga_w, vga_h)
    cam1 = open_camera(1, vga_w, vga_h)

    if cam0 is None or cam1 is None:
        print("Cannot open both cameras. Check connections or camera indices (0/1).")
        if cam0 is not None:
            cam0.release()
        if cam1 is not None:
            cam1.release()
        return

    window_name = "Dual USB Camera (Press q to quit)"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    while True:
        ok0, frame0 = cam0.read()
        ok1, frame1 = cam1.read()

        if not ok0 or not ok1:
            print("Failed to read camera frame. Exit.")
            break

        frame0 = fit_to_vga(frame0, vga_w, vga_h)
        frame1 = fit_to_vga(frame1, vga_w, vga_h)

        merged = np.hstack((frame0, frame1))
        cv2.imshow(window_name, merged)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cam0.release()
    cam1.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
