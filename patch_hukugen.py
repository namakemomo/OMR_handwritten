import os
import cv2
import numpy as np
from glob import glob

# ===================== 設定 =====================
PATCH_SIZE = 640
STRIDE = int(PATCH_SIZE * 0.7)
IOU_THRESH = 0.5
DRAW_CLASS_NAME = True

# ===== ルートディレクトリ =====

#yolov8x
base_predict_root = r"C:\Users\momo\Downloads\12class_100epoch"
patched_root      = r"C:\Users\momo\onpu_12class_anotation_groups_patched"
orig_root         = r"C:\Users\momo\onpu_12class_anotation_groups"

#yolo11のときは、YOLO11_12class_100epochにかえる

# ===== predict と group の対応（1つずれ）=====
PREDICT_TO_GROUP = {
    "predict1": "group7",
    "predict2": "group1",
    "predict3": "group2",
    "predict4": "group3",
    "predict5": "group4",
    "predict6": "group5",
    "predict7": "group6",
}

CLASS_INFO = {
    0: ("2u",  (217,  96,  49)),
    1: ("2d",  ( 49, 192, 217)),
    2: ("4u",  (128, 128, 128)),
    3: ("4d",  (158, 206, 107)),
    4: ("8u",  ( 99,  48,  29)),
    5: ("8d",  (172, 138, 234)),
    6: ("16u", (231, 135,   0)),
    7: ("16d", (231, 214,   0)),
    8: ("r2w", (  0, 124,   0)),
    9: ("r4",  (226,  43, 138)),
    10:("r8",  (180,   0,   0)),
    11:("r16", (172,   0, 211)),
}

# ===================== 基本関数 =====================
def iou(b1, b2):
    # 左上
    xA = max(b1[0], b2[0])  # より右
    yA = max(b1[1], b2[1])  # より下
    # 右下
    xB = min(b1[2], b2[2])  # より左
    yB = min(b1[3], b2[3])  # より上

    inter = max(0, xB - xA) * max(0, yB - yA)  # 重なり領域
    area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])

    return inter / (area1 + area2 - inter + 1e-6)


def load_gt_boxes(base, cls, W, H, gt_label_dir):
    """
    元画像のGT（YOLO形式）を読み込んで
    指定クラスの bbox を返す
    """
    path = os.path.join(gt_label_dir, base + ".txt")
    boxes = []

    if not os.path.exists(path):
        return boxes

    with open(path) as f:
        for line in f:
            c, cx, cy, w, h = map(float, line.split())
            if int(c) != cls:
                continue

            cx *= W
            cy *= H
            w  *= W
            h  *= H

            x1 = cx - w / 2
            y1 = cy - h / 2
            x2 = cx + w / 2
            y2 = cy + h / 2

            boxes.append([x1, y1, x2, y2])

    return boxes


def cluster_and_select_best(boxes, gt_boxes):
    """
    同一記号を複数パッチで検出した場合、
    GTに一番近い bbox を1つ選ぶ
    """
    clusters = []

    for box in boxes:
        for c in clusters:
            if iou(box, c[0]) > IOU_THRESH:
                c.append(box)
                break
        else:
            clusters.append([box])

    selected = []
    for c in clusters:
        best_box = c[0]
        best_iou = -1

        for box in c:
            for gt in gt_boxes:
                v = iou(box, gt)
                if v > best_iou:
                    best_iou = v
                    best_box = box

        selected.append(best_box)

    return selected


# ===================== メイン処理 =====================
for pred_name, group_name in PREDICT_TO_GROUP.items():
    print(f"=== {pred_name} → {group_name} 処理開始 ===")

    pred_label_dir = os.path.join(base_predict_root, pred_name, "labels")
    orig_img_dir   = os.path.join(orig_root, group_name, "images")
    gt_label_dir   = os.path.join(orig_root, group_name, "labels")

    #yolov8x
    out_dir = os.path.join("merged_results_YOLOv8x", pred_name)
    #out_dir = os.path.join("merged_results", pred_name) yolo11x
    os.makedirs(out_dir, exist_ok=True)

    preds = {}

    # ===================== 予測読み込み =====================
    for txt in glob(os.path.join(pred_label_dir, "*.txt")):
        name = os.path.basename(txt)

        base = "_".join(name.split("_")[:2])
        px = int(name.split("px")[1].split("_")[0])
        py = int(name.split("py")[1].split(".")[0])

        ox = px * STRIDE
        oy = py * STRIDE

        img_path = os.path.join(orig_img_dir, base + ".png")
        if not os.path.exists(img_path):
            continue

        img = cv2.imread(img_path)
        H, W = img.shape[:2]

        if ox + PATCH_SIZE > W or oy + PATCH_SIZE > H:
            continue

        with open(txt) as f:
            for line in f:
                cls, cx, cy, w, h = map(float, line.split())

                cx *= PATCH_SIZE
                cy *= PATCH_SIZE
                w  *= PATCH_SIZE
                h  *= PATCH_SIZE

                x1 = cx - w / 2 + ox
                y1 = cy - h / 2 + oy
                x2 = cx + w / 2 + ox
                y2 = cy + h / 2 + oy

                preds.setdefault(base, {}).setdefault(int(cls), []).append(
                    [x1, y1, x2, y2]
                )

    # ===================== マージ＆描画 =====================
    for base, cls_boxes in preds.items():
        img_path = os.path.join(orig_img_dir, base + ".png")
        img = cv2.imread(img_path)
        H, W = img.shape[:2]

        for cls, boxes in cls_boxes.items():
            gt_boxes = load_gt_boxes(base, cls, W, H, gt_label_dir)
            merged = cluster_and_select_best(boxes, gt_boxes)

            name, color = CLASS_INFO[cls]
            for x1, y1, x2, y2 in merged:
                cv2.rectangle(
                    img,
                    (int(x1), int(y1)),
                    (int(x2), int(y2)),
                    color,
                    2
                )
                if DRAW_CLASS_NAME:
                    cv2.putText(
                        img,
                        name,
                        (int(x1), int(y1) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2
                    )

        cv2.imwrite(os.path.join(out_dir, base + "_merged.png"), img)

    print(f"=== {pred_name} 完了 ===")

print("★★ 全predictフォルダ処理完了 ★★")
