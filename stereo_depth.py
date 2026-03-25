import argparse
import os

import cv2
import numpy as np


def open_camera(index: int, width: int, height: int):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def preprocess_gray(frame: np.ndarray):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    return gray


def build_rectify_maps(params_path: str, width: int, height: int):
    if not params_path or not os.path.exists(params_path):
        return None

    data = np.load(params_path)
    required = {"K1", "D1", "K2", "D2", "R", "T"}
    if not required.issubset(set(data.files)):
        raise ValueError(
            f"Calibration file missing keys: {required - set(data.files)}"
        )

    k1, d1 = data["K1"], data["D1"]
    k2, d2 = data["K2"], data["D2"]
    r, t = data["R"], data["T"]

    if {"R1", "R2", "P1", "P2"}.issubset(set(data.files)):
        r1, r2, p1, p2 = data["R1"], data["R2"], data["P1"], data["P2"]
    else:
        r1, r2, p1, p2, _, _, _ = cv2.stereoRectify(
            k1, d1, k2, d2, (width, height), r, t, flags=cv2.CALIB_ZERO_DISPARITY
        )

    m1x, m1y = cv2.initUndistortRectifyMap(
        k1, d1, r1, p1, (width, height), cv2.CV_32FC1
    )
    m2x, m2y = cv2.initUndistortRectifyMap(
        k2, d2, r2, p2, (width, height), cv2.CV_32FC1
    )
    fx_rectified = float(p1[0, 0])
    if "baseline_m" in data.files:
        baseline_m = float(data["baseline_m"])
    else:
        baseline_m = float(np.linalg.norm(t))
    return (m1x, m1y, m2x, m2y, fx_rectified, baseline_m)


def sanitize_sgbm(num_disparities: int, block_size: int):
    num_disparities = max(16, (num_disparities // 16) * 16)
    block_size = max(3, block_size | 1)
    return num_disparities, block_size


def create_matchers(min_disp: int, num_disp: int, block_size: int):
    p1 = 8 * 1 * block_size * block_size
    p2 = 32 * 1 * block_size * block_size
    left_matcher = cv2.StereoSGBM_create(
        minDisparity=min_disp,
        numDisparities=num_disp,
        blockSize=block_size,
        P1=p1,
        P2=p2,
        disp12MaxDiff=1,
        uniquenessRatio=8,
        speckleWindowSize=80,
        speckleRange=2,
        preFilterCap=31,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )

    right_matcher = None
    wls_filter = None
    if hasattr(cv2, "ximgproc"):
        right_matcher = cv2.ximgproc.createRightMatcher(left_matcher)
        wls_filter = cv2.ximgproc.createDisparityWLSFilter(left_matcher)

    return left_matcher, right_matcher, wls_filter


def maybe_update_warp(gray_l: np.ndarray, gray_r: np.ndarray, warp: np.ndarray):
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-4)
    try:
        _, new_warp = cv2.findTransformECC(
            gray_l,
            gray_r,
            warp,
            cv2.MOTION_AFFINE,
            criteria,
            None,
            1,
        )
    except cv2.error:
        return warp, False

    a, b, tx = new_warp[0]
    c, d, ty = new_warp[1]
    rot_deg = np.degrees(np.arctan2(c, a))
    if abs(rot_deg) > 3.0 or abs(tx) > 80.0 or abs(ty) > 30.0:
        return warp, False
    if abs(b) > 0.15 or abs(c) > 0.15 or abs(a - 1.0) > 0.2 or abs(d - 1.0) > 0.2:
        return warp, False

    return new_warp.astype(np.float32), True


def to_depth_meters(
    disparity: np.ndarray,
    fx: float,
    baseline_m: float,
    valid_mask: np.ndarray,
):
    depth = np.zeros_like(disparity, dtype=np.float32)
    depth[valid_mask] = (fx * baseline_m) / disparity[valid_mask]
    return depth


def depth_to_colormap(depth_m: np.ndarray, max_depth_m: float):
    clipped = np.clip(depth_m, 0.0, max_depth_m)
    norm = (clipped / max_depth_m * 255.0).astype(np.uint8)
    color = cv2.applyColorMap(255 - norm, cv2.COLORMAP_TURBO)
    color[depth_m <= 0.0] = 0
    return color


def main():
    parser = argparse.ArgumentParser(
        description="Dual-camera depth map using stereo disparity."
    )
    parser.add_argument("--left", type=int, default=0, help="Left camera index.")
    parser.add_argument("--right", type=int, default=1, help="Right camera index.")
    parser.add_argument("--width", type=int, default=640, help="VGA width.")
    parser.add_argument("--height", type=int, default=480, help="VGA height.")
    parser.add_argument(
        "--baseline-m",
        type=float,
        default=0.05,
        help="Camera baseline in meters. 5 cm = 0.05.",
    )
    parser.add_argument(
        "--fx",
        type=float,
        default=700.0,
        help="Focal length in pixels when calibration file is not provided.",
    )
    parser.add_argument(
        "--max-depth-m",
        type=float,
        default=5.0,
        help="Max depth for visualization in meters.",
    )
    parser.add_argument("--min-disparity", type=int, default=0, help="SGBM min disparity.")
    parser.add_argument(
        "--num-disparities",
        type=int,
        default=16 * 6,
        help="SGBM num disparities (multiple of 16).",
    )
    parser.add_argument("--block-size", type=int, default=5, help="SGBM block size (odd).")
    parser.add_argument(
        "--auto-align",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Auto affine align right frame to left frame when no calibration is provided.",
    )
    parser.add_argument(
        "--align-every",
        type=int,
        default=15,
        help="Update alignment warp every N frames.",
    )
    parser.add_argument(
        "--temporal-alpha",
        type=float,
        default=0.55,
        help="Temporal smoothing factor for disparity [0..1], higher is smoother.",
    )
    parser.add_argument(
        "--min-texture",
        type=float,
        default=1.8,
        help="Texture threshold to suppress unreliable depth in flat regions.",
    )
    parser.add_argument(
        "--wls-lambda",
        type=float,
        default=8000.0,
        help="WLS lambda when cv2.ximgproc is available.",
    )
    parser.add_argument(
        "--wls-sigma",
        type=float,
        default=1.5,
        help="WLS sigmaColor when cv2.ximgproc is available.",
    )
    parser.add_argument(
        "--calib",
        type=str,
        default="",
        help="Optional .npz stereo calibration file with K1,D1,K2,D2,R,T.",
    )
    args = parser.parse_args()

    cap_l = open_camera(args.left, args.width, args.height)
    cap_r = open_camera(args.right, args.width, args.height)
    if cap_l is None or cap_r is None:
        print("Cannot open both cameras. Check camera indices and USB connection.")
        if cap_l is not None:
            cap_l.release()
        if cap_r is not None:
            cap_r.release()
        return

    args.num_disparities, args.block_size = sanitize_sgbm(
        args.num_disparities, args.block_size
    )

    maps = None
    fx_for_depth = args.fx
    baseline_for_depth = args.baseline_m
    if args.calib:
        maps = build_rectify_maps(args.calib, args.width, args.height)
        fx_for_depth = maps[4]
        baseline_for_depth = maps[5]
        print(
            f"Loaded calibration: {args.calib}, rectified fx={fx_for_depth:.2f}px, baseline={baseline_for_depth:.4f}m"
        )
    else:
        print(
            f"No calibration file provided. Using fx={fx_for_depth:.2f}px as approximation."
        )

    matcher_l, matcher_r, wls_filter = create_matchers(
        args.min_disparity,
        args.num_disparities,
        args.block_size,
    )
    if wls_filter is not None:
        wls_filter.setLambda(args.wls_lambda)
        wls_filter.setSigmaColor(args.wls_sigma)
        print("ximgproc detected: WLS disparity filtering enabled.")
    else:
        print("ximgproc not found: running without WLS filter.")

    window_name = "Stereo View: Left | Right | Depth (q to quit)"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    frame_idx = 0
    warp_r2l = np.eye(2, 3, dtype=np.float32)
    prev_disp = None

    while True:
        ok_l, frame_l = cap_l.read()
        ok_r, frame_r = cap_r.read()
        if not ok_l or not ok_r:
            print("Failed to read frames.")
            break

        frame_l = cv2.resize(frame_l, (args.width, args.height), interpolation=cv2.INTER_LINEAR)
        frame_r = cv2.resize(frame_r, (args.width, args.height), interpolation=cv2.INTER_LINEAR)

        if maps is not None:
            m1x, m1y, m2x, m2y, _, _ = maps
            frame_l = cv2.remap(frame_l, m1x, m1y, cv2.INTER_LINEAR)
            frame_r = cv2.remap(frame_r, m2x, m2y, cv2.INTER_LINEAR)
        elif args.auto_align:
            gray_l_for_align = cv2.cvtColor(frame_l, cv2.COLOR_BGR2GRAY)
            gray_r_for_align = cv2.cvtColor(frame_r, cv2.COLOR_BGR2GRAY)
            if frame_idx % max(1, args.align_every) == 0:
                warp_r2l, _ = maybe_update_warp(
                    gray_l_for_align,
                    gray_r_for_align,
                    warp_r2l,
                )
            frame_r = cv2.warpAffine(
                frame_r,
                warp_r2l,
                (args.width, args.height),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )

        gray_l = preprocess_gray(frame_l)
        gray_r = preprocess_gray(frame_r)

        disp_l_raw = matcher_l.compute(gray_l, gray_r).astype(np.int16)
        if matcher_r is not None and wls_filter is not None:
            disp_r_raw = matcher_r.compute(gray_r, gray_l).astype(np.int16)
            disparity = wls_filter.filter(disp_l_raw, frame_l, None, disp_r_raw).astype(
                np.float32
            ) / 16.0
        else:
            disparity = disp_l_raw.astype(np.float32) / 16.0

        disparity = cv2.medianBlur(disparity, 5)
        if prev_disp is None:
            prev_disp = disparity.copy()
        else:
            alpha = float(np.clip(args.temporal_alpha, 0.0, 1.0))
            disparity = alpha * prev_disp + (1.0 - alpha) * disparity
            prev_disp = disparity.copy()

        max_disp = args.min_disparity + args.num_disparities - 1.0
        valid_mask = (disparity > (args.min_disparity + 0.5)) & (disparity < (max_disp - 0.5))

        if args.min_texture > 0.0:
            texture = cv2.Laplacian(gray_l, cv2.CV_32F)
            texture = cv2.GaussianBlur(np.abs(texture), (5, 5), 0)
            valid_mask &= texture > args.min_texture

        depth_m = to_depth_meters(disparity, fx_for_depth, baseline_for_depth, valid_mask)
        depth_color = depth_to_colormap(depth_m, args.max_depth_m)

        center_y, center_x = args.height // 2, args.width // 2
        y0 = max(0, center_y - 2)
        y1 = min(args.height, center_y + 3)
        x0 = max(0, center_x - 2)
        x1 = min(args.width, center_x + 3)
        patch = depth_m[y0:y1, x0:x1]
        valid_patch = patch[(patch > 0.0) & (patch < args.max_depth_m * 2.0)]
        center_depth = float(np.median(valid_patch)) if valid_patch.size else 0.0
        if center_depth > 0:
            cv2.putText(
                depth_color,
                f"Center: {center_depth:.2f} m",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        left_view = frame_l.copy()
        right_view = frame_r.copy()
        depth_view = depth_color.copy()

        cv2.putText(
            left_view,
            "Left",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            right_view,
            "Right",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            depth_view,
            "Depth",
            (20, args.height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        preview = np.hstack((left_view, right_view, depth_view))
        cv2.imshow(window_name, preview)
        frame_idx += 1

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap_l.release()
    cap_r.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
