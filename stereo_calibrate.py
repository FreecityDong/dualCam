import argparse

import cv2
import numpy as np


def open_camera(index: int, width: int, height: int):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def find_corners(gray: np.ndarray, board_size):
    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
        | cv2.CALIB_CB_FAST_CHECK
    )
    ok, corners = cv2.findChessboardCorners(gray, board_size, flags)
    if not ok:
        return ok, None
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return ok, corners


def main():
    parser = argparse.ArgumentParser(
        description="Stereo calibration tool. Press c to capture, q to finish."
    )
    parser.add_argument("--left", type=int, default=0, help="Left camera index.")
    parser.add_argument("--right", type=int, default=1, help="Right camera index.")
    parser.add_argument("--width", type=int, default=640, help="Frame width.")
    parser.add_argument("--height", type=int, default=480, help="Frame height.")
    parser.add_argument(
        "--board-cols",
        type=int,
        default=8,
        help="Inner corners horizontally. 9 squares means 8 inner corners.",
    )
    parser.add_argument(
        "--board-rows",
        type=int,
        default=11,
        help="Inner corners vertically. 12 squares means 11 inner corners.",
    )
    parser.add_argument(
        "--square-size-m",
        type=float,
        default=0.025,
        help="Real square size in meters, for example 0.02 for 20 mm.",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=15,
        help="Minimum captured pairs before calibration.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="stereo_params.npz",
        help="Output calibration .npz file.",
    )
    args = parser.parse_args()

    cap_l = open_camera(args.left, args.width, args.height)
    cap_r = open_camera(args.right, args.width, args.height)
    if cap_l is None or cap_r is None:
        print("Cannot open both cameras.")
        if cap_l is not None:
            cap_l.release()
        if cap_r is not None:
            cap_r.release()
        return

    board_size = (args.board_cols, args.board_rows)
    objp = np.zeros((args.board_cols * args.board_rows, 3), np.float32)
    grid = np.mgrid[0 : args.board_cols, 0 : args.board_rows].T.reshape(-1, 2)
    objp[:, :2] = grid
    objp *= args.square_size_m

    obj_points = []
    img_points_l = []
    img_points_r = []

    print("Chessboard expected: 9x12 squares -> 8x11 inner corners.")
    print("Press 'c' to capture when both corners are found. Press 'q' to finish.")
    while True:
        ok_l, frame_l = cap_l.read()
        ok_r, frame_r = cap_r.read()
        if not ok_l or not ok_r:
            print("Failed to read camera frames.")
            break

        frame_l = cv2.resize(frame_l, (args.width, args.height), interpolation=cv2.INTER_LINEAR)
        frame_r = cv2.resize(frame_r, (args.width, args.height), interpolation=cv2.INTER_LINEAR)

        gray_l = cv2.cvtColor(frame_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(frame_r, cv2.COLOR_BGR2GRAY)

        ok_c_l, corners_l = find_corners(gray_l, board_size)
        ok_c_r, corners_r = find_corners(gray_r, board_size)

        vis_l = frame_l.copy()
        vis_r = frame_r.copy()
        if ok_c_l:
            cv2.drawChessboardCorners(vis_l, board_size, corners_l, ok_c_l)
        if ok_c_r:
            cv2.drawChessboardCorners(vis_r, board_size, corners_r, ok_c_r)

        merged = np.hstack((vis_l, vis_r))
        cv2.putText(
            merged,
            f"Samples: {len(obj_points)}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        status_text = (
            f"L:{'OK' if ok_c_l else '--'}  R:{'OK' if ok_c_r else '--'}  "
            f"Board:{args.board_cols}x{args.board_rows} inner corners"
        )
        cv2.putText(
            merged,
            status_text,
            (20, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow("Stereo Calibration (c capture, q finish)", merged)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("c"):
            if ok_c_l and ok_c_r:
                obj_points.append(objp.copy())
                img_points_l.append(corners_l)
                img_points_r.append(corners_r)
                print(f"Captured pair #{len(obj_points)}")
            else:
                print("Corners not found in both cameras. Move board and try again.")
        elif key == ord("q"):
            break

    cap_l.release()
    cap_r.release()
    cv2.destroyAllWindows()

    if len(obj_points) < args.min_samples:
        print(
            f"Not enough samples: {len(obj_points)} < {args.min_samples}. Calibration aborted."
        )
        return

    image_size = (args.width, args.height)
    rms1, k1, d1, _, _ = cv2.calibrateCamera(
        obj_points, img_points_l, image_size, None, None
    )
    rms2, k2, d2, _, _ = cv2.calibrateCamera(
        obj_points, img_points_r, image_size, None, None
    )

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
    flags = cv2.CALIB_FIX_INTRINSIC
    rms_stereo, k1, d1, k2, d2, r, t, e, f = cv2.stereoCalibrate(
        obj_points,
        img_points_l,
        img_points_r,
        k1,
        d1,
        k2,
        d2,
        image_size,
        criteria=criteria,
        flags=flags,
    )

    r1, r2, p1, p2, q, _, _ = cv2.stereoRectify(
        k1, d1, k2, d2, image_size, r, t, flags=cv2.CALIB_ZERO_DISPARITY
    )

    np.savez(
        args.output,
        K1=k1,
        D1=d1,
        K2=k2,
        D2=d2,
        R=r,
        T=t,
        E=e,
        F=f,
        R1=r1,
        R2=r2,
        P1=p1,
        P2=p2,
        Q=q,
        image_width=args.width,
        image_height=args.height,
        baseline_m=float(np.linalg.norm(t)),
    )

    print(f"Saved stereo parameters to: {args.output}")
    print(f"Mono RMS L/R: {rms1:.4f} / {rms2:.4f}")
    print(f"Stereo RMS: {rms_stereo:.4f}")
    print(f"Estimated baseline: {float(np.linalg.norm(t)):.6f} m")


if __name__ == "__main__":
    main()
