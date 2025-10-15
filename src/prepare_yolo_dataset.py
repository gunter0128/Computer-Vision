import argparse, os, random, pathlib, shutil, yaml, glob
from tqdm import tqdm
import cv2

IMG_EXTS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")

def build_image_index(img_dir):
    index = {}
    for ext in IMG_EXTS:
        for p in glob.glob(os.path.join(img_dir, f"*{ext}")):
            stem = pathlib.Path(p).stem
            index[stem] = p
    return index

def resolve_frame(frame, img_index, img_dir):
    candidates = [frame]
    try:
        n = int(frame)
        candidates.append(f"{n:08d}")
    except:
        pass
    for cand in candidates:
        if cand in img_index:
            return img_index[cand]
    # 前綴匹配
    for ext in IMG_EXTS:
        g = glob.glob(os.path.join(img_dir, f"{frame}*{ext}"))
        if g:
            return g[0]
    return None

def xywh_to_yolo(x, y, w, h, W, H):
    xc = (x + w / 2.0) / W
    yc = (y + h / 2.0) / H
    return xc, yc, w / W, h / H

def main(args):
    random.seed(42)
    train_img_dir = os.path.join(args.data_root, "train", "img")
    gt_path = os.path.join(args.data_root, "train", "gt.txt")
    test_img_dir = os.path.join(args.data_root, "test", "img")

    yolo_root = os.path.join(args.data_root, "yolo_data")
    for sub in ["images/train", "images/val", "images/test", "labels/train", "labels/val"]:
        os.makedirs(os.path.join(yolo_root, sub), exist_ok=True)

    img_index = build_image_index(train_img_dir)
    ann_by_frame = {}
    with open(gt_path) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 5: continue
            frame, x, y, w, h = parts
            ann_by_frame.setdefault(frame, []).append(tuple(map(float, (x, y, w, h))))

    missing = []
    all_train_imgs = []
    for frame, boxes in tqdm(ann_by_frame.items(), desc="Converting"):
        src_img = resolve_frame(frame, img_index, train_img_dir)
        if src_img is None:
            missing.append(frame)
            continue
        img = cv2.imread(src_img)
        if img is None:
            missing.append(frame)
            continue
        H, W = img.shape[:2]
        stem = pathlib.Path(src_img).stem
        all_train_imgs.append(stem)
        dst_img = os.path.join(yolo_root, "images/train", f"{stem}.jpg")
        shutil.copy2(src_img, dst_img)

        lbl_path = os.path.join(yolo_root, "labels/train", f"{stem}.txt")
        with open(lbl_path, "w") as f:
            for (xx, yy, ww, hh) in boxes:
                xc, yc, nw, nh = xywh_to_yolo(xx, yy, ww, hh, W, H)
                f.write(f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}\n")

    # val split
    random.shuffle(all_train_imgs)
    val_count = max(1, int(len(all_train_imgs) * args.val_ratio))
    val_set = set(all_train_imgs[:val_count])
    for stem in val_set:
        for t in ["images", "labels"]:
            src = os.path.join(yolo_root, t, "train", f"{stem}.jpg" if t == "images" else f"{stem}.txt")
            if os.path.exists(src):
                dst = src.replace("/train/", "/val/")
                shutil.move(src, dst)

    # test images
    for ext in IMG_EXTS:
        for src in glob.glob(os.path.join(test_img_dir, f"*{ext}")):
            dst = os.path.join(yolo_root, "images/test", pathlib.Path(src).with_suffix(".jpg").name)
            shutil.copy2(src, dst)

    yaml_path = os.path.join(args.data_root, "swine_dataset.yaml")
    data_yaml = {
        "path": os.path.abspath(yolo_root),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "pig"},
    }
    with open(yaml_path, "w") as f:
        yaml.safe_dump(data_yaml, f)
    print(f"[OK] Dataset YAML: {yaml_path}")
    if missing:
        print(f"[WARN] {len(missing)} frames missing images. Skipped few (ex: {missing[:5]})")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="./data")
    p.add_argument("--val_ratio", type=float, default=0.1)
    args = p.parse_args()
    main(args)
