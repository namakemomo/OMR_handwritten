import os
from muscima.io import parse_cropobject_list

# Change this to reflect wherever your MUSCIMA++ data lives
CROPOBJECT_DIR = r"C:\Users\momo\muscima-pp-master\v1.0\data\cropobjects_manual"

cropobject_fnames = [os.path.join(CROPOBJECT_DIR, f) for f in os.listdir(CROPOBJECT_DIR)]
docs = [parse_cropobject_list(f) for f in cropobject_fnames]

# Bear in mind that the outlinks are integers, only valid within the same document.
# Therefore, we define a function per-document, not per-dataset.

def extract_notes_from_doc(cropobjects):
    """Finds all ``(full-notehead, stem)`` pairs that form
    quarter or half notes. Returns two lists of CropObject tuples:
    one for quarter notes, one of half notes.

    :returns: quarter_notes, half_notes
    """
    _cropobj_dict = {c.objid: c for c in cropobjects}

    notes = []
    for c in cropobjects:
        if (c.clsname == 'notehead-full') or (c.clsname == 'notehead-empty'):
            _has_stem = False
            _has_beam_or_flag = False
            stem_obj = None
            flag_count = 0
            for o in c.outlinks:
                _o_obj = _cropobj_dict[o]
                if _o_obj.clsname == 'stem':
                    _has_stem = True
                    stem_obj = _o_obj
                elif _o_obj.clsname == 'beam':
                    _has_beam_or_flag = True
                elif _o_obj.clsname.endswith('flag'):
                    flag_count += 1
            if _has_stem and (not _has_beam_or_flag):
                if len(stem_obj.inlinks) == 1:
                    notes.append((c, stem_obj, flag_count))

    quarter_notes = []
    half_notes = []
    eighth_notes = []
    sixteenth_notes = []

    for n, s, f in notes:
        if f == 0:
            if n.clsname == 'notehead-full':
                quarter_notes.append((n, s))
            elif n.clsname == 'notehead-empty':
                half_notes.append((n, s))
        elif f == 1:
            eighth_notes.append((n, s))
        elif f == 2:
            sixteenth_notes.append((n, s))

    return quarter_notes, half_notes, eighth_notes, sixteenth_notes


qns_and_hns = [extract_notes_from_doc(cropobjects) for cropobjects in docs]

#====追加====

OUTPUT_DIR = r"C:\Users\momo\onpu_12class_anotation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

#元画像
IMG_ROOT = r"C:\Users\momo\CVCMUSCIMA_WI\PNG_GT_Gray"

for cropobj_path, (quarter_notes, half_notes, eighth_notes, sixteenth_notes) in zip(cropobject_fnames, qns_and_hns):
    #zip(関数)でcropobject_fnames(xmlファイルのパスのリスト)と
    #qns_and_hns(各楽譜のxmlから抽出された(quarter_notes,half_notes)のリスト)を１つずつセットに
    #zipで作ったペアの1つ目をcropobj_pathに，2つ目のタプルを(quarter_notes,half_notes)に分解してとりだす
    base = os.path.basename(cropobj_path) 
    #ファイル名だけ取り出す(ディレクトリ部分は除外)
    #ex）"CVC-MUSCIMA_W-01_N-10_D-ideal.xml" が base


    # 楽譜IDを抽出（例: "w-01"）
    parts = base.split("_")
    #「_」でファイル名を分割しリスト化
    #例: ["CVC-MUSCIMA", "W-01", "N-10", "D-ideal.xml"]
    w_id = parts[1].lower()  # "w-01"
    n_id = parts[2].lower()  # "n-10"
    #partsリストの1番目(W-01)と2番目(N-10)を小文字に

    # N番号をp番号に変換
    num = n_id.split("-")[1]  # "10"
    p_id = f"p{int(num):03d}"  # "p010"
    #n_id.split("-")で["n","10"]みたいな感じで分割し、[1]でリストの2番目の要素を取り出しnumに保存
    #int(num)で文字列"10"を整数に変換，:03dでゼロ埋めして3桁にしてる（1→001）
    #f"p{…}"で先頭に"p"をつける．これで，p010みたいになる


    # 対応画像パス
    img_path = os.path.join(IMG_ROOT, w_id, f"{p_id}.png")
    #元画像のフルパスを作成
    if not os.path.exists(img_path):
        print(f"⚠ 画像が見つかりません: {img_path}")
        continue
    #もし画像が存在しなければ，警告を出しスキップ

    # 保存先フォルダを作成
    out_dir = os.path.join(OUTPUT_DIR, w_id)
    os.makedirs(out_dir, exist_ok=True)
    #os.path.join()で複数のパスを結合して1つのパスにする関数
    #記譜者ごとにサブフォルダを作っている
    #exist_ok=True：もしそのフォルダが既に存在してもエラーにしない，
    #初めての場合のみ，os.makedirs()でフォルダを作る

    out_path = os.path.join(out_dir, f"{p_id}.txt")
    #YOLOアノテーションのファイルパスを作成


    yolo_lines = []
    #YOLOフォーマット（class x_center y_center width height）
    #の各行を格納するリストを初期化


    #重心を使って上向き/下向きを判定
    def is_up_stem(note_obj, stem_obj):
        note_cy = (note_obj.top + note_obj.bottom) / 2
        stem_cy = (stem_obj.top + stem_obj.bottom) / 2
        #stemの中心がnoteheadの中心より上にある → 上向き音符
        return note_cy > stem_cy


    #符頭と符幹のバウンディングボックスを結合
    def combine_bbox(note_obj, stem_obj):
        left = min(note_obj.left, stem_obj.left)
        top = min(note_obj.top, stem_obj.top)
        right = max(note_obj.right, stem_obj.right)
        bottom = max(note_obj.bottom, stem_obj.bottom)
        return left, top, right, bottom
        #note_obj(符頭)とstem_obj(符幹)の矩形を1つのバウンディングボックスにする

    #画像サイズを取得(楽譜によって異なるため)正規化するため
    import cv2 #OpenCVを使えるように
    img = cv2.imread(img_path) #img_pathの画像を読み込む．
    h, w = img.shape[:2]


    #四分音符 (class=23)
    for note, stem in quarter_notes:
        left, top, right, bottom = combine_bbox(note, stem)
        x_center = ((left + right) / 2) / w
        y_center = ((top + bottom) / 2) / h
        width = (right - left) / w
        height = (bottom - top) / h

        if is_up_stem(note, stem):
            cls = 2   # 上向き四分
        else:
            cls = 3   # 下向き四分

        yolo_lines.append(f"{cls} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

    #二分音符 (class01)
    for note, stem in half_notes:
        left, top, right, bottom = combine_bbox(note, stem)
        x_center = ((left + right) / 2) / w
        y_center = ((top + bottom) / 2) / h
        width = (right - left) / w
        height = (bottom - top) / h

        if is_up_stem(note, stem):
            cls = 0   # 上向き二分
        else:
            cls = 1   # 下向き二分

        yolo_lines.append(f"{cls} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

    #八分音符 (class=45)
    for note, stem in eighth_notes:
        left, top, right, bottom = combine_bbox(note, stem)
        x_center = ((left + right) / 2) / w
        y_center = ((top + bottom) / 2) / h
        width = (right - left) / w
        height = (bottom - top) / h

        if is_up_stem(note, stem):
            cls = 4   # 上向き八分
        else:
            cls = 5   # 下向き八分

        yolo_lines.append(f"{cls} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

    #十六分音符 (class=67)
    for note, stem in sixteenth_notes:
        left, top, right, bottom = combine_bbox(note, stem)
        x_center = ((left + right) / 2) / w
        y_center = ((top + bottom) / 2) / h
        width = (right - left) / w
        height = (bottom - top) / h

        if is_up_stem(note, stem):
            cls = 6   # 上向き十六分
        else:
            cls = 7   # 下向き十六分

        yolo_lines.append(f"{cls} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

    # ===== ここから休符を追加（既存コードは一切変更なし） =====
    for c in docs[cropobject_fnames.index(cropobj_path)]:
        if not c.clsname.endswith("_rest"):
            continue

        x_center = (c.left + c.right) / 2 / w
        y_center = (c.top + c.bottom) / 2 / h
        width = (c.right - c.left) / w
        height = (c.bottom - c.top) / h

        if c.clsname in ["half_rest", "whole_rest"]:
            cls = 8
        elif c.clsname == "quarter_rest":
            cls = 9
        elif c.clsname == "8th_rest":
            cls = 10
        elif c.clsname == "16th_rest":
            cls = 11
        else:
            continue

        yolo_lines.append(f"{cls} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

    # ファイル書き出し
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(yolo_lines))

    print(f"✅ {out_path} を出力しました ({len(yolo_lines)} objects)")
