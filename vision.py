from functools import lru_cache
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from pipeline import ComicError


ROOT = Path(__file__).resolve().parent
LABELS = {
    "apple": "苹果", "banana": "香蕉", "orange": "橙子", "cup": "杯子", "bottle": "瓶子",
    "book": "书", "bowl": "碗", "spoon": "勺子", "cat": "猫", "dog": "狗", "person": "人物",
    "potted plant": "盆栽", "teddy bear": "玩偶", "chair": "椅子", "laptop": "笔记本电脑",
    "cell phone": "手机", "keyboard": "键盘", "backpack": "书包", "umbrella": "雨伞",
    "handbag": "手提包", "suitcase": "行李箱", "tie": "领带", "bird": "小鸟", "horse": "马",
    "sheep": "羊", "cow": "牛", "elephant": "大象", "bear": "小熊", "zebra": "斑马",
    "giraffe": "长颈鹿", "kite": "风筝", "sports ball": "球", "bicycle": "自行车",
    "car": "汽车", "bus": "公交车", "train": "火车", "truck": "卡车", "boat": "小船",
    "cake": "蛋糕", "donut": "甜甜圈", "clock": "时钟", "vase": "花瓶", "scissors": "剪刀",
    "bench": "长椅", "couch": "沙发", "bed": "床", "dining table": "餐桌",
}
MODEL_LOCK = Lock()


@lru_cache(maxsize=1)
def load_model():
    from ultralytics import YOLO

    for weights in (ROOT / "yolo26n.pt", ROOT.parents[1] / "lab" / "yolo26n.pt"):
        if weights.is_file():
            return YOLO(str(weights))
    raise ComicError("找不到 YOLO 权重。请在项目目录放入 yolo26n.pt，或使用课程目录中的权重。")


def foreground(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = np.concatenate((lab[0], lab[-1], lab[:, 0], lab[:, -1]))
    background = np.median(border, axis=0)
    if np.percentile(np.linalg.norm(border - background, axis=1), 75) > 23:
        return None
    mask = (np.linalg.norm(lab - background, axis=2) > 27).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    if background[0] >= 180 and mask.any():
        # Fill closed outlines on light paper so white-bodied sketches are not hollowed out.
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
        if 0.02 <= filled.mean() <= 0.85:
            mask = filled
    return mask if 0.02 <= mask.mean() <= 0.85 else None


def palette(rgb, mask):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    pixels = hsv[mask.astype(bool)] if mask is not None and mask.any() else hsv.reshape(-1, 3)
    if len(pixels) == 0:
        return ""
    hue, sat, value = pixels.T
    brown = (sat >= 45) & (value >= 35) & (value < 165) & (hue >= 5) & (hue < 25)
    chromatic = (sat >= 50) & (value >= 45) & ~brown
    names = ("红", "棕", "橙", "黄", "绿", "蓝", "紫", "深色", "浅白", "灰")
    groups = [
        chromatic & ((hue < 10) | (hue >= 170)),
        brown,
        *(chromatic & (hue >= low) & (hue < high)
          for low, high in [(10, 22), (22, 37), (37, 84), (84, 135), (135, 170)]),
        (value < 45) & ~brown,
        ~chromatic & ~brown & (value >= 195),
        ~chromatic & ~brown & (value >= 45) & (value < 195),
    ]
    proportions = sorted(((int(group.sum()), name) for name, group in zip(names, groups)), reverse=True)
    picked = [name for count, name in proportions[:4] if count >= 0.06 * len(pixels)]
    if not picked and proportions and proportions[0][0] > 0:
        picked = [proportions[0][1]]
    return "、".join(picked)


def describe_shape(width, height, mask):
    ratio = width / height
    form = "横向较宽" if ratio > 1.25 else "纵向较高" if ratio < 0.8 else "宽高相近"
    if mask is not None and mask.any():
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        hull = cv2.contourArea(cv2.convexHull(contour))
        perimeter = cv2.arcLength(contour, True)
        if perimeter and area * 4 * np.pi / (perimeter * perimeter) > 0.74:
            form += "，轮廓偏圆"
        elif hull and area / hull < 0.79:
            form += "，轮廓有明显凹凸"
    return f"{form}，宽高比约 {ratio:.1f}:1"


def detect(encoded):
    frame = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ComicError("本地视觉无法读取照片。")
    with MODEL_LOCK:
        result = load_model().predict(frame, imgsz=640, conf=0.25, max_det=8,
                                      device="cpu", verbose=False)[0]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    height, width = frame.shape[:2]
    mask = foreground(rgb)
    objects = []
    min_reliable_conf = 0.50 if mask is not None else 0.42

    def record(coordinates, label, confidence):
        x1, y1, x2, y2 = coordinates
        x, y = (x1 + x2) / (2 * width), (y1 + y2) / (2 * height)
        column = "左" if x < 0.33 else "右" if x >= 0.67 else "中"
        row = "上" if y < 0.33 else "下" if y >= 0.67 else ""
        crop = rgb[y1:y2, x1:x2]
        selection = mask[y1:y2, x1:x2] if mask is not None else None
        return {"label": label, "confidence": confidence, "color": palette(crop, selection),
                "shape": describe_shape(x2 - x1, y2 - y1, selection),
                "coverage": round(100 * (x2 - x1) * (y2 - y1) / (width * height)),
                "position": column + row, "box": [x1 / width, y1 / height, x2 / width, y2 / height]}

    for box, category, confidence in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(),
                                         result.boxes.conf.tolist()):
        x1, y1, x2, y2 = map(int, box)
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        if mask is not None and confidence < min_reliable_conf:
            # Avoid trusting low-confidence photo-domain guesses (e.g., 36% teddy bear on hand sketches).
            continue
        raw_label = result.names[int(category)]
        mapped = LABELS.get(raw_label, raw_label)
        if confidence < min_reliable_conf:
            mapped = f"{mapped}（低置信度）"
        objects.append(record((x1, y1, x2, y2), mapped, round(confidence, 2)))
    if not objects and mask is not None:
        total, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        regions = sorted(stats[1:total], key=lambda item: int(item[cv2.CC_STAT_AREA]), reverse=True)
        for x, y, w, h, area in regions[:3]:
            if area >= 0.025 * width * height:
                objects.append(record((x, y, x + w, y + h), "前景区域（类别待补充）", None))
    description = "\n".join(
        f"{item['label']}，位于画面{item['position']}，{item['shape']}，"
        f"区域约占画面 {item['coverage']}%，主要色彩：{item['color']}。" for item in objects
    )
    if not description:
        description = f"全图配色：{palette(rgb, None)}。主体及身份需要人工补充。"
    return {"objects": objects, "description": description, "vision_source": "local"}


def merge_vlm_result(local_result, vlm_data):
    if not isinstance(vlm_data, dict):
        return local_result
    subjects = [item for item in (vlm_data.get("subjects") or []) if isinstance(item, dict) and item.get("name")]
    summary = str(vlm_data.get("summary") or "").strip().rstrip("。.")
    image_type = str(vlm_data.get("image_type") or "").strip().rstrip("。.")
    scene = str(vlm_data.get("scene") or "").strip().rstrip("。.")
    if not subjects and not summary:
        return local_result

    objects = [dict(item) for item in local_result.get("objects") or []]
    if subjects and objects:
        if len(objects) == 1:
            first = subjects[0]
            accessories = [str(a).strip() for a in (first.get("accessories") or []) if str(a).strip()]
            tag = str(first["name"]).strip()
            if accessories:
                tag = f"{tag}（{'、'.join(accessories[:2])}）"
            objects[0]["label"] = tag
            objects[0]["confidence"] = None
        else:
            for obj, sub in zip(objects, subjects):
                if obj.get("confidence") is None or obj.get("confidence", 1) < 0.65:
                    accessories = [str(a).strip() for a in (sub.get("accessories") or []) if str(a).strip()]
                    tag = str(sub["name"]).strip()
                    if accessories:
                        tag = f"{tag}（{'、'.join(accessories[:2])}）"
                    obj["label"] = tag
                    obj["confidence"] = None

    lines = []
    header = []
    if image_type:
        header.append(f"画面类型：{image_type}")
    if summary:
        header.append(f"整体内容：{summary}")
    if header:
        lines.append("。".join(header) + "。")
    for idx, sub in enumerate(subjects, 1):
        name = str(sub.get("name") or "").strip().rstrip("。.")
        appearance = str(sub.get("appearance") or "").strip().rstrip("。.")
        accessories = [str(a).strip().rstrip("。.") for a in (sub.get("accessories") or []) if str(a).strip()]
        position = str(sub.get("position") or "").strip().rstrip("。.")
        parts = [f"主体 {idx}：{name}"]
        if appearance:
            parts.append(f"外形：{appearance}")
        if accessories:
            parts.append(f"随身物品/配饰：{'、'.join(accessories)}")
        if position:
            parts.append(f"位置：{position}")
        lines.append("，".join(parts) + "。")
    if scene:
        lines.append(f"背景/场景：{scene}。")
    if objects:
        geom = "；".join(
            f"位于画面{item['position']}（约占 {item['coverage']}%，主要色彩：{item['color']}）"
            for item in objects if item.get("color")
        )
        if geom:
            lines.append(f"本地几何与色彩参考：{geom}。")

    return {
        "objects": objects,
        "description": "\n".join(lines).strip() or local_result.get("description", ""),
        "vision_source": "hybrid",
        "vlm": vlm_data,
    }
