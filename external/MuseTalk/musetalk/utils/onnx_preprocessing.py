import torch
import cv2
import numpy as np
import onnxruntime as ort

from pathlib import Path
from functools import lru_cache
from tqdm import tqdm


# Model configuration
ROOT = Path(__file__).resolve().parents[2]

YOLOX_PATH = ROOT / "models/dwpose/yolox_l.onnx"
DWPOSE_PATH = ROOT / "models/dwpose/dw-ll_ucoco_384.onnx"

PROVIDERS = [
    "CUDAExecutionProvider",
    "CPUExecutionProvider"
]

MEAN = np.array(
    [123.675, 116.28, 103.53],
    dtype=np.float32
)

STD = np.array(
    [58.395, 57.12, 57.375],
    dtype=np.float32
)

POSE_WIDTH = 288
POSE_HEIGHT = 384
SIMCC_RATIO = 2.0

coord_placeholder = (0.0, 0.0, 0.0, 0.0)


@lru_cache(maxsize=1)
def load_models():

    print("Loading YOLOX ONNX model...")

    detector = ort.InferenceSession(
        str(YOLOX_PATH),
        providers=PROVIDERS
    )

    print("Loading DWPose ONNX model...")

    pose = ort.InferenceSession(
        str(DWPOSE_PATH),
        providers=PROVIDERS
    )

    print("ONNX models loaded successfully.")

    return detector, pose


def resize_landmark(landmark, w, h, new_w, new_h):

    landmark = np.asarray(landmark)

    return landmark * np.array(
        [new_w / w, new_h / h]
    )


def read_imgs(img_list):

    frames = []

    for item in img_list:

        if isinstance(item, np.ndarray):
            frame = item
        else:
            frame = cv2.imread(str(item))

        if frame is None:
            raise ValueError(
                f"Cannot read image: {item}"
            )

        frames.append(frame)

    return frames


def detect_person(frame, detector):

    height, width = frame.shape[:2]

    ratio = min(
        640 / height,
        640 / width
    )

    resized = cv2.resize(
        frame,
        (
            int(width * ratio),
            int(height * ratio)
        )
    )

    padded = np.full(
        (640, 640, 3),
        114,
        dtype=np.uint8
    )

    padded[
        :resized.shape[0],
        :resized.shape[1]
    ] = resized

    tensor = padded.transpose(
        2, 0, 1
    )[None].astype(np.float32)

    tensor = np.ascontiguousarray(tensor)

    output = detector.run(
        None,
        {
            detector.get_inputs()[0].name: tensor
        }
    )[0][0].copy()

    grids = []
    strides = []

    for stride in (8, 16, 32):

        size = 640 // stride

        gx, gy = np.meshgrid(
            np.arange(size),
            np.arange(size)
        )

        grid = np.stack(
            (gx, gy),
            axis=-1
        ).reshape(-1, 2)

        grids.append(grid)

        strides.append(
            np.full(
                (len(grid), 1),
                stride
            )
        )

    grids = np.concatenate(grids)
    strides = np.concatenate(strides)

    output[:, :2] = (
        output[:, :2] + grids
    ) * strides

    output[:, 2:4] = (
        np.exp(
            np.clip(output[:, 2:4], -20, 20)
        ) * strides
    )

    scores = output[:, 4] * output[:, 5]

    valid = (
        (scores > 0.3)
        & (np.argmax(output[:, 5:], axis=1) == 0)
    )

    if not np.any(valid):
        return None

    predictions = output[valid]
    scores = scores[valid]

    boxes = []

    for p in predictions:

        cx, cy, bw, bh = p[:4] / ratio

        boxes.append([
            float(cx - bw / 2),
            float(cy - bh / 2),
            float(bw),
            float(bh)
        ])

    indices = cv2.dnn.NMSBoxes(
        boxes,
        scores.tolist(),
        0.3,
        0.45
    )

    if len(indices) == 0:
        return None

    indices = np.asarray(indices).reshape(-1)

    best = indices[
        np.argmax(scores[indices])
    ]

    x, y, bw, bh = boxes[best]

    return np.array([
        max(0, x),
        max(0, y),
        min(width, x + bw),
        min(height, y + bh)
    ], dtype=np.float32)


def estimate_pose(frame, bbox, pose):

    x1, y1, x2, y2 = bbox

    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    width = max(x2 - x1, 1)
    height = max(y2 - y1, 1)

    aspect = POSE_WIDTH / POSE_HEIGHT

    if width > height * aspect:
        height = width / aspect
    else:
        width = height * aspect

    width *= 1.25
    height *= 1.25

    source = np.float32([
        [
            center_x - width / 2,
            center_y - height / 2
        ],
        [
            center_x + width / 2,
            center_y - height / 2
        ],
        [
            center_x - width / 2,
            center_y + height / 2
        ]
    ])

    destination = np.float32([
        [0, 0],
        [POSE_WIDTH, 0],
        [0, POSE_HEIGHT]
    ])

    matrix = cv2.getAffineTransform(
        source,
        destination
    )

    cropped = cv2.warpAffine(
        frame,
        matrix,
        (POSE_WIDTH, POSE_HEIGHT),
        flags=cv2.INTER_LINEAR
    )

    rgb = cv2.cvtColor(
        cropped,
        cv2.COLOR_BGR2RGB
    )

    normalized = (
        rgb.astype(np.float32) - MEAN
    ) / STD

    tensor = normalized.transpose(
        2, 0, 1
    )[None]

    tensor = np.ascontiguousarray(
        tensor,
        dtype=np.float32
    )

    simcc_x, simcc_y = pose.run(
        None,
        {
            pose.get_inputs()[0].name: tensor
        }
    )

    x = np.argmax(
        simcc_x,
        axis=-1
    )[0] / SIMCC_RATIO

    y = np.argmax(
        simcc_y,
        axis=-1
    )[0] / SIMCC_RATIO

    scores = np.minimum(
        np.max(simcc_x, axis=-1)[0],
        np.max(simcc_y, axis=-1)[0]
    )

    keypoints = np.stack(
        [x, y],
        axis=-1
    ).astype(np.float32)

    inverse = cv2.invertAffineTransform(
        matrix
    )

    keypoints = cv2.transform(
        keypoints[None],
        inverse
    )[0]

    return keypoints, scores


def extract_face(frame):

    detector, pose = load_models()

    person_bbox = detect_person(
        frame,
        detector
    )

    if person_bbox is None:
        return None

    keypoints, scores = estimate_pose(
        frame,
        person_bbox,
        pose
    )

    if len(keypoints) < 91:
        return None

    landmarks = keypoints[23:91]
    face_scores = scores[23:91]

    if not np.all(np.isfinite(landmarks)):
        return None

    if np.count_nonzero(face_scores > 0) < 50:
        return None

    return landmarks.astype(np.int32)


def calculate_bbox(frame, landmarks, shift=0):

    height, width = frame.shape[:2]

    half_face_y = int(
        landmarks[29, 1]
    ) + shift

    bottom = int(
        np.max(landmarks[:, 1])
    )

    half_face_dist = bottom - half_face_y

    upper = half_face_y - half_face_dist

    x1 = int(np.min(landmarks[:, 0]))
    x2 = int(np.max(landmarks[:, 0]))

    y1 = max(0, upper)
    y2 = min(height, bottom)

    x1 = max(0, x1)
    x2 = min(width, x2)

    if x2 <= x1 or y2 <= y1:
        return coord_placeholder

    return (
        int(x1),
        int(y1),
        int(x2),
        int(y2)
    )


def get_landmark_and_bbox(
    img_list,
    upperbondrange=0
):

    frames = read_imgs(img_list)

    coords_list = []
    range_minus = []
    range_plus = []

    print("Extracting facial landmarks using ONNX...")

    for frame in tqdm(frames):

        landmarks = extract_face(frame)

        if landmarks is None:

            coords_list.append(
                coord_placeholder
            )

            continue

        bbox = calculate_bbox(
            frame,
            landmarks,
            upperbondrange
        )

        coords_list.append(bbox)

        range_minus.append(
            int(
                landmarks[30, 1]
                - landmarks[29, 1]
            )
        )

        range_plus.append(
            int(
                landmarks[29, 1]
                - landmarks[28, 1]
            )
        )

    minus = int(np.mean(range_minus)) if range_minus else 0
    plus = int(np.mean(range_plus)) if range_plus else 0

    print(
        f"Total frames: {len(frames)}"
    )

    print(
        f"Manual adjustment range: "
        f"[-{minus}, {plus}]"
    )

    print(
        f"Current bbox shift: {upperbondrange}"
    )

    return coords_list, frames


def get_bbox_range(
    img_list,
    upperbondrange=0
):

    frames = read_imgs(img_list)

    range_minus = []
    range_plus = []

    for frame in tqdm(frames):

        landmarks = extract_face(frame)

        if landmarks is None:
            continue

        range_minus.append(
            int(
                landmarks[30, 1]
                - landmarks[29, 1]
            )
        )

        range_plus.append(
            int(
                landmarks[29, 1]
                - landmarks[28, 1]
            )
        )

    minus = int(np.mean(range_minus)) if range_minus else 0
    plus = int(np.mean(range_plus)) if range_plus else 0

    return (
        f"Total frame: {len(frames)}, "
        f"Manually adjust range: "
        f"[-{minus}~{plus}], "
        f"Current value: {upperbondrange}"
    )


if __name__ == "__main__":

    frame_path = ROOT / "test_frame.jpg"

    frame = cv2.imread(str(frame_path))

    if frame is None:
        raise FileNotFoundError(frame_path)

    print("Frame shape:", frame.shape)

    landmarks = extract_face(frame)

    if landmarks is None:
        raise RuntimeError(
            "No valid facial landmarks detected."
        )

    print("Face landmarks:", landmarks.shape)

    bbox = calculate_bbox(
        frame,
        landmarks
    )

    print("Face bounding box:", bbox)

    if bbox == coord_placeholder:
        raise RuntimeError(
            "Invalid face bounding box."
        )

    preview = frame.copy()

    for x, y in landmarks:

        cv2.circle(
            preview,
            (int(x), int(y)),
            2,
            (0, 255, 0),
            -1
        )

    x1, y1, x2, y2 = bbox

    cv2.rectangle(
        preview,
        (x1, y1),
        (x2, y2),
        (0, 0, 255),
        2
    )

    output_path = ROOT / "onnx_face_test.jpg"

    if not cv2.imwrite(str(output_path), preview):
        raise RuntimeError("Could not save preview.")

    print("Preview saved:", output_path)

    print("ONNX PREPROCESSING TEST PASSED")
