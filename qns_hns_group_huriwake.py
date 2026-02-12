import os
import shutil
import random

# ==== 元のフォルダ ====
#image_dir = r"C:\Users\momo\qns_hns_updown_new\images"
#label_dir = r"C:\Users\momo\qns_hns_updown_new\labels"

image_dir = r"C:\Users\momo\onpu_12class_anotationn_new\images"
label_dir = r"C:\Users\momo\onpu_12class_anotationn_new\labels"

# ==== 出力先 ====
#output_root = r"C:\Users\momo\qns_hns_updown_groups"
output_root = r"C:\Users\momo\onpu_12class_anotationn_groups"
os.makedirs(output_root, exist_ok=True)

# ==== パラメータ ====
num_groups = 7
random.seed(42)  # ← 再現性を確保（毎回同じランダム結果になる）

# ==== すべての画像と対応ラベルを取得 ====
all_images = sorted([f for f in os.listdir(image_dir) if f.endswith(".png")])
random.shuffle(all_images)  # ランダムに順番をシャッフル

# ==== 1グループあたりの枚数 ====
group_size = len(all_images) // num_groups
remainder = len(all_images) % num_groups  # 余り（もし140で割り切れない場合）

# ==== グループ作成と分配 ====
start = 0
for i in range(num_groups):
    group_name = f"group{i+1}"
    group_img_dir = os.path.join(output_root, group_name, "images")
    group_lbl_dir = os.path.join(output_root, group_name, "labels")
    os.makedirs(group_img_dir, exist_ok=True)
    os.makedirs(group_lbl_dir, exist_ok=True)

    # 余りがあれば最初のいくつかのグループに1枚ずつ多く入れる
    end = start + group_size + (1 if i < remainder else 0)
    group_files = all_images[start:end]

    for img_file in group_files:
        lbl_file = img_file.replace(".png", ".txt")

        src_img = os.path.join(image_dir, img_file)
        src_lbl = os.path.join(label_dir, lbl_file)

        dst_img = os.path.join(group_img_dir, img_file)
        dst_lbl = os.path.join(group_lbl_dir, lbl_file)

        # 対応する画像とラベルをコピー
        if os.path.exists(src_img):
            shutil.copy(src_img, dst_img)
        else:
            print(f"⚠ 画像が見つかりません: {src_img}")

        if os.path.exists(src_lbl):
            shutil.copy(src_lbl, dst_lbl)
        else:
            print(f"⚠ ラベルが見つかりません: {src_lbl}")

    print(f"✅ {group_name} 作成完了 ({len(group_files)}枚)")
    start = end

print("🎉 7グループの分割が完了しました！")
