import argparse, os, pathlib, pandas as pd
from ultralytics import YOLO

def xyxy_to_xywh_abs(x1, y1, x2, y2):
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    return x1, y1, w, h

def main(args):
    model = YOLO(args.weights)
    test_dir = os.path.join(args.data_root, "test", "img")
    assert os.path.isdir(test_dir)
    rows = []
    for fn in sorted(os.listdir(test_dir)):
        if not fn.lower().endswith((".jpg",".jpeg",".png")):
            continue
        img_id = int(pathlib.Path(fn).stem)
        path = os.path.join(test_dir, fn)
        res = model.predict(path, imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=args.device, verbose=False)
        parts = []
        if res and res[0].boxes is not None:
            for b in res[0].boxes:
                x1, y1, x2, y2 = map(float, b.xyxy[0])
                conf = float(b.conf[0].item())
                bb_left, bb_top, bb_w, bb_h = xyxy_to_xywh_abs(x1, y1, x2, y2)
                parts.extend([f"{conf:.6f}", f"{bb_left:.2f}", f"{bb_top:.2f}", f"{bb_w:.2f}", f"{bb_h:.2f}", "0"])
        rows.append({"Image_ID": img_id, "PredictionString": " ".join(parts)})
    pd.DataFrame(rows).sort_values("Image_ID").to_csv(args.out_csv, index=False)
    print(f"[OK] Saved {args.out_csv}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="./model_ckpt/yolo11m_scratch/weights/best.pt")
    p.add_argument("--data_root", default="./data")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--conf", type=float, default=0.05)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--device", default=0)
    p.add_argument("--out_csv", default="./submission.csv")
    args = p.parse_args()
    main(args)
