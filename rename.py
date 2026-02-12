import os
import shutil

# 元フォルダ
#annotation_root = r"C:\Users\momo\qns_hns_updown_anotation"
annotation_root = r"C:\Users\momo\onpu_12class_anotation"
image_root = r"C:\Users\momo\CVCMUSCIMA_WI\PNG_GT_Gray"

# 出力フォルダ
#output_root = r"C:\Users\momo\qns_hns_updown_new"
output_root = r"C:\Users\momo\onpu_12class_anotationn_new"
output_labels = os.path.join(output_root, "labels")
output_images = os.path.join(output_root, "images")

os.makedirs(output_labels, exist_ok=True)
os.makedirs(output_images, exist_ok=True)

# w-01, w-02 ... のフォルダを順番に処理
for folder in os.listdir(annotation_root):
    ann_subdir = os.path.join(annotation_root, folder)
    img_subdir = os.path.join(image_root, folder)
    
    if not os.path.isdir(ann_subdir):
        continue

    for file in os.listdir(ann_subdir):
        if not file.endswith(".txt"):
            continue

        base_name = os.path.splitext(file)[0]  # 例: p010
        folder_clean = folder.replace("-", "")  # "w-01" → "w01"
        new_name = f"{folder_clean}_{base_name}"


        # --- アノテーションファイルのコピー ---
        src_ann = os.path.join(ann_subdir, file)
        dst_ann = os.path.join(output_labels, new_name + ".txt")
        shutil.copy(src_ann, dst_ann)

        # --- 対応する画像ファイルのコピー ---
        src_img = os.path.join(img_subdir, base_name + ".png")
        dst_img = os.path.join(output_images, new_name + ".png")

        if os.path.exists(src_img):
            shutil.copy(src_img, dst_img)
        else:
            print(f"⚠ 画像が見つかりません: {src_img}")

print("✅ 完了しました！")
