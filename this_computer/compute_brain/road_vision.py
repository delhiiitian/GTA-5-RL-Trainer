"""Real-time SegFormer-B0 + 320x180 asphalt/sidewalk refinement + YOLO11n (OBS-safe)."""

from __future__ import annotations

import ctypes
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

TRAFFIC_CLASSES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_CLOSE_KERNEL = np.ones((5, 5), dtype=np.uint8)


def _has_cudnn9() -> bool:
    """Return True only if cuDNN 9 DLL is loadable so CUDAExecutionProvider won't fail mid-run."""
    try:
        ctypes.CDLL("cudnn64_9.dll")
        return True
    except OSError:
        return False


@dataclass
class DetectedBox:
    """Normalized bounding box [0..1] for an obstacle or own vehicle."""

    label: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float
    is_own_car: bool = False

    @property
    def x_center(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def y_center(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)


@dataclass
class DrivingPerception:
    """Combined real-time semantic + asphalt road patch + obstacle perception."""

    road_offset: float  # -1.0 (patch center is left) to +1.0 (patch center is right)
    road_confidence: float  # 0.0 to 1.0
    feet_on_road: bool
    road_mask: Optional[np.ndarray]  # (180, 320) bool mask of refined asphalt road
    front_danger: float
    dodge_bias: float
    left_hazard: float
    right_hazard: float
    motion_score: float
    closest_label: str
    inference_ms: float
    boxes: list[DetectedBox]
    front_wall_ratio: float = 0.0
    left_open_score: float = 0.5
    right_open_score: float = 0.5
    wall_mask: Optional[np.ndarray] = None
    road_path_points: list[tuple[float, float]] = None  # type: ignore[assignment]
    road_left_edge: float = 0.25
    road_right_edge: float = 0.75
    margin_left: float = 0.25
    margin_right: float = 0.25

    def __post_init__(self) -> None:
        if self.road_path_points is None:
            self.road_path_points = []


def mark_own_player_box(boxes: list[DetectedBox]) -> None:
    """Mark at most ONE person box (closest to third-person player anchor 0.50, 0.70) as own player."""
    best_idx = -1
    best_dist = 1e9
    for idx, b in enumerate(boxes):
        if b.label != "person":
            continue
        if 0.42 <= b.x_center <= 0.58 and b.y_center >= 0.54 and b.height >= 0.20:
            dist = abs(b.x_center - 0.50) + abs(b.y_center - 0.70)
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
    if best_idx >= 0:
        boxes[best_idx].is_own_car = True


class RoadVision:
    """SegFormer-B0 (256x448) + 320x180 asphalt-vs-sidewalk refinement + YOLO11n (OBS-safe)."""

    def __init__(
        self,
        model_path: str = "models/yolo11n_320.onnx",
        seg_model_path: str = "models/segformer_road_256x448.onnx",
        input_size: int = 320,
        conf_thresh: float = 0.35,
    ) -> None:
        self.model_path = Path(model_path)
        self.seg_model_path = Path(seg_model_path)
        self.input_size = input_size
        self.conf_thresh = conf_thresh
        self._yolo_session = None
        self._yolo_input_name: str = "images"
        self._seg_session = None
        self._seg_input_name: str = "pixel_values"
        self._seg_hw: tuple[int, int] = (256, 448)
        self._prev_gray: Optional[np.ndarray] = None
        self._init_models()

    def _init_models(self) -> None:
        import onnxruntime as ort

        avail = ort.get_available_providers()
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if ("CUDAExecutionProvider" in avail and _has_cudnn9()) else ["CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4

        if self.model_path.exists():
            try:
                self._yolo_session = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=providers)
                self._yolo_input_name = self._yolo_session.get_inputs()[0].name
                logger.info("Loaded YOLO11n ONNX (%s): %s", self._yolo_session.get_providers()[0], self.model_path)
            except Exception as exc:
                logger.warning("Failed to load YOLO ONNX (%s)", exc)

        if self.seg_model_path.exists():
            try:
                self._seg_session = ort.InferenceSession(str(self.seg_model_path), sess_options=opts, providers=providers)
                inp = self._seg_session.get_inputs()[0]
                self._seg_input_name = inp.name
                if len(inp.shape) == 4 and isinstance(inp.shape[2], int) and isinstance(inp.shape[3], int):
                    self._seg_hw = (inp.shape[2], inp.shape[3])
                logger.info(
                    "Loaded SegFormer-B0 ONNX (%s, %dx%d): %s",
                    self._seg_session.get_providers()[0],
                    self._seg_hw[1],
                    self._seg_hw[0],
                    self.seg_model_path,
                )
            except Exception as exc:
                logger.warning("Failed to load SegFormer ONNX (%s)", exc)

    def _detect_obstacles(self, bgr: np.ndarray, ignore_center_person: bool = False) -> list[DetectedBox]:
        if self._yolo_session is None:
            return []

        sz = self.input_size
        resized = cv2.resize(bgr, (sz, sz), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        chw = np.transpose(rgb, (2, 0, 1))[None, ...]

        raw_out = self._yolo_session.run(None, {self._yolo_input_name: chw})[0]
        preds = np.squeeze(raw_out, axis=0)
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T

        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        confs = class_scores[np.arange(len(class_ids)), class_ids]

        keep = np.where((confs >= self.conf_thresh) & np.isin(class_ids, list(TRAFFIC_CLASSES.keys())))[0]
        if len(keep) == 0:
            return []

        xyxy_list: list[list[int]] = []
        conf_list: list[float] = []
        cls_list: list[int] = []
        for idx in keep:
            cx, cy, w, h = boxes_xywh[idx]
            xyxy_list.append([int(cx - 0.5 * w), int(cy - 0.5 * h), int(w), int(h)])
            conf_list.append(float(confs[idx]))
            cls_list.append(int(class_ids[idx]))

        nms_indices = cv2.dnn.NMSBoxes(xyxy_list, conf_list, self.conf_thresh, 0.45)
        results: list[DetectedBox] = []
        if len(nms_indices) == 0:
            return results

        for i in np.asarray(nms_indices).flatten():
            x, y, w, h = xyxy_list[i]
            nx1, ny1 = max(0.0, min(1.0, x / sz)), max(0.0, min(1.0, y / sz))
            nx2, ny2 = max(0.0, min(1.0, (x + w) / sz)), max(0.0, min(1.0, (y + h) / sz))
            xc, yc = 0.5 * (nx1 + nx2), 0.5 * (ny1 + ny2)
            label = TRAFFIC_CLASSES[cls_list[i]]
            is_own_car = (not ignore_center_person) and yc >= 0.63 and 0.30 <= xc <= 0.70 and (nx2 - nx1) >= 0.16
            results.append(
                DetectedBox(
                    label=label,
                    conf=conf_list[i],
                    x1=nx1,
                    y1=ny1,
                    x2=nx2,
                    y2=ny2,
                    is_own_car=is_own_car,
                )
            )
        if ignore_center_person:
            mark_own_player_box(results)
        return results

    def _refine_asphalt_mask(
        self,
        bgr: np.ndarray,
        road_prob_low: np.ndarray,
        sidewalk_prob_low: np.ndarray,
        person_mask_low: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Upscale semantic probabilities to 320x180 and carve away bright concrete sidewalks."""
        out_w, out_h = 320, 180
        bgr_hi = cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        hsv = cv2.cvtColor(bgr_hi, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]

        road_p = cv2.resize(road_prob_low.astype(np.float32), (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        sw_p = cv2.resize(sidewalk_prob_low.astype(np.float32), (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        person_hi = cv2.resize(person_mask_low.astype(np.uint8), (out_w, out_h), interpolation=cv2.INTER_NEAREST) > 0

        horizon = int(out_h * 0.46)
        sem_road = (road_p >= 0.56) & (road_p >= sw_p * 1.25) & (~person_hi)
        sem_road[:horizon, :] = False

        asphalt_samples = val[sem_road & (sat < 48) & (val >= 20) & (val <= 155)]
        if asphalt_samples.size >= 40:
            v_asphalt = float(np.percentile(asphalt_samples, 30))
            v_ceiling = min(132.0, v_asphalt + 30.0)
            refined = sem_road & (sat <= 50) & (val >= 16) & (val <= v_ceiling)
        else:
            refined = sem_road & (sat <= 48) & (val >= 18) & (val <= 125)

        closed = cv2.morphologyEx(refined.astype(np.uint8), cv2.MORPH_CLOSE, _CLOSE_KERNEL)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        road_mask = np.zeros((out_h, out_w), dtype=bool)
        if num_labels > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            best_lbl = 1 + int(np.argmax(areas))
            if stats[best_lbl, cv2.CC_STAT_AREA] >= int(out_h * out_w * 0.012):
                road_mask = labels == best_lbl
        return road_mask, person_hi

    def _segment_road(
        self, bgr: np.ndarray
    ) -> tuple[
        float,
        float,
        bool,
        Optional[np.ndarray],
        Optional[np.ndarray],
        list[tuple[float, float]],
        float,
        float,
        float,
        float,
        float,
    ]:
        """Run SegFormer-B0 + 320x180 asphalt/sidewalk refinement and compute patch edges."""
        if self._seg_session is None:
            offset, conf = self._estimate_road_hsv(bgr)
            return offset, conf, conf >= 0.28, None, None, [], 0.0, 0.5, 0.5, 0.25, 0.75

        in_h, in_w = self._seg_hw
        resized = cv2.resize(bgr, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm = (rgb - _IMAGENET_MEAN) / _IMAGENET_STD
        chw = np.transpose(norm, (2, 0, 1))[None, ...]

        logits = self._seg_session.run(None, {self._seg_input_name: chw})[0][0]
        shifted = logits - np.max(logits, axis=0, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / np.sum(exp, axis=0, keepdims=True)
        pred = np.argmax(probs, axis=0)

        road_mask, person_hi = self._refine_asphalt_mask(bgr, probs[0], probs[1], pred == 11)
        mh, mw = road_mask.shape

        wall_low = np.isin(pred, (2, 3, 4)) & ((probs[2] + probs[3] + probs[4]) >= 0.48)
        wall_mask = cv2.resize(wall_low.astype(np.uint8), (mw, mh), interpolation=cv2.INTER_NEAREST) > 0
        sidewalk_hi = cv2.resize((pred == 1).astype(np.uint8), (mw, mh), interpolation=cv2.INTER_NEAREST) > 0
        walkable_mask = road_mask | sidewalk_hi

        front_wall_ratio = float(wall_mask[int(mh * 0.30) : int(mh * 0.72), int(mw * 0.31) : int(mw * 0.69)].mean())
        rl0, rl1 = int(mh * 0.42), int(mh * 0.88)
        left_open_score = float(walkable_mask[rl0:rl1, : int(mw * 0.34)].mean()) + float(road_mask[rl0:rl1, : int(mw * 0.34)].mean()) * 0.5
        right_open_score = float(walkable_mask[rl0:rl1, int(mw * 0.66) :].mean()) + float(road_mask[rl0:rl1, int(mw * 0.66) :].mean()) * 0.5

        path_points: list[tuple[float, float]] = []
        xs_cols = np.linspace(0.0, 1.0, mw, dtype=np.float32)
        for f0, f1 in ((0.78, 0.88), (0.68, 0.78), (0.58, 0.68), (0.48, 0.58)):
            strip = road_mask[int(mh * f0) : int(mh * f1), :].mean(axis=0)
            s = float(strip.sum())
            if s >= 0.5:
                path_points.append((float((strip * xs_cols).sum() / s), 0.5 * (f0 + f1)))

        patch_band = road_mask[int(mh * 0.56) : int(mh * 0.86), :]
        col_hits = np.where(patch_band.mean(axis=0) >= 0.18)[0]
        if len(col_hits) >= 4:
            left_edge = float(col_hits[0]) / mw
            right_edge = float(col_hits[-1]) / mw
            patch_center = 0.5 * (left_edge + right_edge)
            road_offset = max(-1.0, min(1.0, (patch_center - 0.50) * 2.2))
            road_conf = min(1.0, float(patch_band.mean()) * 3.0)
        else:
            left_edge, right_edge = 0.50, 0.50
            road_offset, road_conf = 0.0, 0.0

        fr0, fr1 = int(mh * 0.76), int(mh * 0.91)
        fc0, fc1 = int(mw * 0.40), int(mw * 0.60)
        feet_road = road_mask[fr0:fr1, fc0:fc1]
        feet_non_person = ~person_hi[fr0:fr1, fc0:fc1]
        if feet_non_person.sum() > 20:
            feet_road_ratio = float(feet_road[feet_non_person].mean())
        else:
            feet_road_ratio = float(feet_road.mean())
        feet_on_road = feet_road_ratio >= 0.30

        return (
            road_offset,
            road_conf,
            feet_on_road,
            road_mask,
            wall_mask,
            path_points,
            front_wall_ratio,
            left_open_score,
            right_open_score,
            left_edge,
            right_edge,
        )

    @staticmethod
    def _estimate_road_hsv(bgr: np.ndarray) -> tuple[float, float]:
        h, _w = bgr.shape[:2]
        roi = bgr[int(h * 0.52) : int(h * 0.82), :]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        asphalt = (hsv[:, :, 1] < 48) & (hsv[:, :, 2] >= 25) & (hsv[:, :, 2] <= 128)
        col_weights = asphalt.mean(axis=0).astype(np.float32)
        total = float(col_weights.sum())
        if total < 1e-3:
            return 0.0, 0.0
        xs = np.linspace(-1.0, 1.0, col_weights.shape[0], dtype=np.float32)
        return max(-1.0, min(1.0, float((col_weights * xs).sum() / total) * 1.4)), min(1.0, float(asphalt.mean()) * 2.5)

    def _compute_motion(self, bgr: np.ndarray) -> float:
        h, w = bgr.shape[:2]
        band = cv2.cvtColor(bgr[int(h * 0.22) : int(h * 0.62), int(w * 0.12) : int(w * 0.88)], cv2.COLOR_BGR2GRAY)
        small = cv2.resize(band, (48, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
        if self._prev_gray is None:
            self._prev_gray = small
            return 10.0
        diff = float(np.mean(np.abs(small - self._prev_gray)))
        self._prev_gray = small
        return diff

    def analyze(self, jpeg_bytes: bytes, on_foot: bool = True) -> Optional[DrivingPerception]:
        """Decode JPEG and run road segmentation + YOLO11n obstacles."""
        t0 = time.perf_counter()
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return None

        (
            road_offset,
            road_conf,
            feet_on_road,
            road_mask,
            wall_mask,
            path_pts,
            front_wall,
            left_open,
            right_open,
            left_edge,
            right_edge,
        ) = self._segment_road(bgr)
        motion = self._compute_motion(bgr)
        boxes = self._detect_obstacles(bgr, ignore_center_person=on_foot)

        front_danger = 0.0
        left_hazard = 0.0
        right_hazard = 0.0
        dodge_bias = 0.0
        closest_label = ""

        for box in boxes:
            if box.is_own_car:
                continue
            if box.y2 < 0.42 or box.height < 0.04:
                continue
            proximity = min(1.0, (box.width * box.height) * 16.0 + max(0.0, box.y2 - 0.45) * 1.1)
            xc = box.x_center

            if xc < 0.48:
                left_hazard = max(left_hazard, proximity)
            if xc > 0.52:
                right_hazard = max(right_hazard, proximity)

            if 0.30 <= xc <= 0.70 and proximity > front_danger:
                front_danger = proximity
                closest_label = box.label
                dodge_bias = min(1.0, 0.45 + proximity * 0.65) if xc < 0.50 else -min(1.0, 0.45 + proximity * 0.65)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return DrivingPerception(
            road_offset=road_offset,
            road_confidence=road_conf,
            feet_on_road=feet_on_road,
            road_mask=road_mask,
            front_danger=front_danger,
            dodge_bias=dodge_bias,
            left_hazard=left_hazard,
            right_hazard=right_hazard,
            motion_score=motion,
            closest_label=closest_label,
            inference_ms=elapsed_ms,
            boxes=boxes,
            front_wall_ratio=front_wall,
            left_open_score=left_open,
            right_open_score=right_open,
            wall_mask=wall_mask,
            road_path_points=path_pts,
            road_left_edge=left_edge,
            road_right_edge=right_edge,
            margin_left=max(0.0, 0.50 - left_edge),
            margin_right=max(0.0, right_edge - 0.50),
        )
