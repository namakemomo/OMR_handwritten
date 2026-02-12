import os
import cv2
import numpy as np
from glob import glob

# ===================== 設定 =====================
PATCH_SIZE = 640
STRIDE = int(PATCH_SIZE * 0.7)
IOU_THRESH = 0.5

# ===== ルート =====
base_predict_root = r"C:\Users\momo\Downloads\YOLO26_12class_100epoch"
#yolo11のときは、YOLO11_12class_100epochにかえる
orig_root         = r"C:\Users\momo\onpu_12class_anotation_groups"

PREDICT_TO_GROUP = {
    "predict1": "group7",
    "predict2": "group1",
    "predict3": "group2",
    "predict4": "group3",
    "predict5": "group4",
    "predict6": "group5",
    "predict7": "group6",
}

NUM_CLASSES = 12

# ===================== 基本関数 =====================
def iou(b1, b2):
    xA = max(b1[0], b2[0])
    yA = max(b1[1], b2[1])
    xB = min(b1[2], b2[2])
    yB = min(b1[3], b2[3])

    inter = max(0, xB - xA) * max(0, yB - yA)
    area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])

    return inter / (area1 + area2 - inter + 1e-6)


def load_gt_boxes(base, cls, W, H, gt_label_dir):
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


def cluster_boxes(boxes):
    clusters = []

    for box in boxes:
        for c in clusters:
            if iou(box, c[0]) > IOU_THRESH:
                c.append(box)
                break
        else:
            clusters.append([box])

    # 平均ではなく代表1つを使う（すでに best は選ばれている前提）
    return [c[0] for c in clusters]


# ===================== 評価用カウンタ =====================
TP = np.zeros(NUM_CLASSES, dtype=int) #正しく検出できた
FP = np.zeros(NUM_CLASSES, dtype=int) #余計に検出した
FN = np.zeros(NUM_CLASSES, dtype=int) #検出できなかった

# ===================== メイン =====================
for pred_name, group_name in PREDICT_TO_GROUP.items():
    pred_label_dir = os.path.join(base_predict_root, pred_name, "labels")
    orig_img_dir   = os.path.join(orig_root, group_name, "images")
    gt_label_dir   = os.path.join(orig_root, group_name, "labels")

    preds = {}

    # ---------- 予測読み込み ----------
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
                cls = int(cls)

                cx *= PATCH_SIZE
                cy *= PATCH_SIZE
                w  *= PATCH_SIZE
                h  *= PATCH_SIZE

                x1 = cx - w / 2 + ox
                y1 = cy - h / 2 + oy
                x2 = cx + w / 2 + ox
                y2 = cy + h / 2 + oy

                preds.setdefault(base, {}).setdefault(cls, []).append(
                    [x1, y1, x2, y2]
                )

    # ---------- 評価 ----------
    for base, cls_boxes in preds.items():
        img_path = os.path.join(orig_img_dir, base + ".png")
        img = cv2.imread(img_path)
        H, W = img.shape[:2]

        for cls in range(NUM_CLASSES): #クラスごとに：
            pred_boxes = cls_boxes.get(cls, []) #予測bbox(元画像)
            pred_boxes = cluster_boxes(pred_boxes) #予測bbox(元画像)

            gt_boxes = load_gt_boxes(base, cls, W, H, gt_label_dir)#正解bbox読み込み
            matched_gt = [False] * len(gt_boxes) #1つの正解bboxを1回しか使わないための管理

            for pb in pred_boxes: #1つの予測bbox（pb）に対して，正解か誤検出か判定
                hit = False #pbがどれか正解とマッチしたかを記録するフラグ
                for i, gt in enumerate(gt_boxes): #GTを1つずつ見る．iはGTの番号，gtはbbox座標
                    if not matched_gt[i] and iou(pb, gt) >= IOU_THRESH:
                        #gtがまだつかわれていない　and IoUが閾値(0.5)以上
                        TP[cls] += 1 #条件を満たしていたらこのクラスのTPを＋1
                        matched_gt[i] = True #このGTは使用済み
                        hit = True #この予測pbは正解確定，ほかのGTを見ずループを抜ける
                        break
                if not hit:
                    FP[cls] += 1 #どのGTともマッチしなかった予測はFP誤検出になる

            FN[cls] += matched_gt.count(False) #matched_gtの中で，まだFalseのままのGTの数（検出されてない）

# ===================== 結果表示 =====================
print("\n=== Precision / Recall ===")
print("class | Precision | Recall | TP FP FN")

TP_all = TP.sum()
FP_all = FP.sum()
FN_all = FN.sum()

for c in range(NUM_CLASSES):
    precision = TP[c] / (TP[c] + FP[c] + 1e-6)
    recall    = TP[c] / (TP[c] + FN[c] + 1e-6)
    print(f"{c:5d} | {precision:.3f}     | {recall:.3f} | {TP[c]} {FP[c]} {FN[c]}")

precision_all = TP_all / (TP_all + FP_all + 1e-6)
recall_all    = TP_all / (TP_all + FN_all + 1e-6)

print("-----")
print(f" all  | {precision_all:.3f}     | {recall_all:.3f} | {TP_all} {FP_all} {FN_all}")
