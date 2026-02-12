import os
import cv2
import glob #ファイルパスを.pngなどで取得するためのライブラリ

# ======== 設定 ========
PATCH_SIZE = 640 #パッチサイズ640×640ピクセルに設定
OVERLAP = 192  #30%のオーバーラップなので、だいたい30パーセントで192ピクセルに設定
STRIDE = PATCH_SIZE - OVERLAP #640-192で448ピクセルずつスライドさせる

# 入力（交差検証で分かれている元フォルダ）
#INPUT_ROOT = r"C:\Users\momo\qns_hns_updown_groups"
INPUT_ROOT = r"C:\Users\momo\onpu_12class_anotationn_groups"

# 出力（パッチにした後の保存先）
#OUTPUT_ROOT = r"C:\Users\momo\qns_hns_updown_group_patched"
OUTPUT_ROOT = r"C:\Users\momo\onpu_12class_anotationn_groups_patched"

os.makedirs(OUTPUT_ROOT, exist_ok=True)

# ================================================================
#    bbox がパッチ内に完全に収まっているかチェックする関数
# ================================================================
def bbox_inside_patch(xmin, ymin, xmax, ymax, px, py, pW, pH): 
    #関数定義(bboxの左上・右下座標|px・py:パッチ左上座標|pW・pH:パッチ幅・高さ)
    return xmin >= px and ymin >= py and xmax <= px + pW and ymax <= py + pH
    #順に，bboxの左端がパッチの左寄り右にある・bboxの上端がパッチの上より下にある
    #bboxの右端がパッチ右端より左・bboxの下端がパッチ下端より上
    #そのbboxがそのパッチに完全に収まっているときのみTrue

# ================================================================
#    YOLO形式 (class cx cy w h) → 絶対座標に変換
# ================================================================
def yolo2absolute(line, img_w, img_h):
    cls, cx, cy, w, h = line.strip().split()
    cls = int(cls)
    cx, cy, w, h = map(float, [cx, cy, w, h])

    bx = cx * img_w
    by = cy * img_h
    bw = w * img_w
    bh = h * img_h

    xmin = bx - bw/2
    ymin = by - bh/2
    xmax = bx + bw/2
    ymax = by + bh/2

    return cls, xmin, ymin, xmax, ymax

# ================================================================
#    絶対座標 → パッチ内の YOLO 正規化座標へ変換
# ================================================================
def absolute2yolo(xmin, ymin, xmax, ymax, px, py, pw, ph):
    # パッチの左上(px, py)を0,0として再計算
    xmin_p = xmin - px
    ymin_p = ymin - py
    xmax_p = xmax - px
    ymax_p = ymax - py

    cx = (xmin_p + xmax_p) / 2 / pw
    cy = (ymin_p + ymax_p) / 2 / ph
    w  = (xmax_p - xmin_p) / pw
    h  = (ymax_p - ymin_p) / ph

    return cx, cy, w, h

# ================================================================
#                    メイン処理
# ================================================================
groups = [f"group{i}" for i in range(1, 8)]

for group in groups:
    print(f"\n===== Processing {group} =====")

    in_img_dir = os.path.join(INPUT_ROOT, group, "images")
    in_lbl_dir = os.path.join(INPUT_ROOT, group, "labels")

    out_img_dir = os.path.join(OUTPUT_ROOT, group, "images")
    out_lbl_dir = os.path.join(OUTPUT_ROOT, group, "labels")

    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)

    img_paths = glob.glob(os.path.join(in_img_dir, "*.png"))

    for img_path in img_paths:
        base = os.path.splitext(os.path.basename(img_path))[0]  # 例: w01_p014
        lbl_path = os.path.join(in_lbl_dir, base + ".txt")

        img = cv2.imread(img_path)
        if img is None:
            print("❌ 画像読み込みエラー:", img_path)
            continue

        H, W = img.shape[:2]

        # パッチ分割ループ
        py_idx = 0
        for py in range(0, H, STRIDE):
            if py + PATCH_SIZE > H:
                py = H - PATCH_SIZE
            if py < 0:
                py = 0

            px_idx = 0
            for px in range(0, W, STRIDE):
                if px + PATCH_SIZE > W:
                    px = W - PATCH_SIZE
                if px < 0:
                    px = 0

                # パッチ切り出し
                patch = img[py:py+PATCH_SIZE, px:px+PATCH_SIZE]

                patch_name = f"{base}_px{px_idx}_py{py_idx}"
                out_img_path = os.path.join(out_img_dir, patch_name + ".png")
                out_lbl_path = os.path.join(out_lbl_dir, patch_name + ".txt")

                cv2.imwrite(out_img_path, patch)

                # ラベルが無い画像はスキップ
                if not os.path.exists(lbl_path):
                    open(out_lbl_path, "w").close()
                    px_idx += 1
                    continue

                # ラベル読む
                with open(lbl_path, "r", encoding="utf-8") as f:
                    lines = f.readlines()

                new_labels = []

                # 各物体のラベル変換
                for line in lines:
                    cls, xmin, ymin, xmax, ymax = yolo2absolute(line, W, H)

                    # bbox がパッチ内に完全に入っているかチェック
                    if bbox_inside_patch(xmin, ymin, xmax, ymax, px, py, PATCH_SIZE, PATCH_SIZE):
                        cx, cy, w, h = absolute2yolo(
                            xmin, ymin, xmax, ymax,
                            px, py,
                            PATCH_SIZE, PATCH_SIZE
                        )
                        new_labels.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

                # パッチ用ラベル出力
                with open(out_lbl_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(new_labels))

                px_idx += 1
            py_idx += 1

        print(f"✔ 完了: {group}")

print("\n🎉 全グループのパッチ処理が完了しました！")
