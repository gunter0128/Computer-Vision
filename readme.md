# HW1 - Swine Object Detection (YOLOv11-m from scratch)

## Environment
conda create -n cv_hw1 python=3.11 -y
conda activate cv_hw1
pip install -r requirements.txt

## Data layout
data/
 ├─ train/
 │   ├─ img/          # 1266 images
 │   └─ gt.txt        # <frame>,<bb_left>,<bb_top>,<bb_width>,<bb_height>
 └─ test/
     └─ img/          # 1864 images (no labels)

## 1) Prepare YOLO dataset (train/val split, test only for inference)
python ./src.prepare_yolo_dataset --data_root ./data --out_root ./runs --val_ratio 0.1

# Outputs:
#  - data/swine_yolo_dataset.yaml
#  - data/yolo_data/images/{train,val,test}
#  - data/yolo_data/labels/{train,val}

## 2) Train YOLOv11-m FROM SCRATCH (no pretrained)
python train.py \
  --data_yaml ./data/swine_dataset.yaml \
  --out_dir   ./model_ckpt/yolo11m_scratch \
  --epochs    300 \
  --imgsz     800 \
  --batch     8 \
  --device    0 \
  --patience  50

## 3) Predict on test set & export Kaggle CSV
python -m src.predict_to_csv \
  --weights ./model_ckpt/yolo11m_scratch/yolo11m_from_scratch/weights/best.pt \
  --data_root ./data \
  --imgsz 800 \
  --conf 0 \
  --iou 0.5 \
  --device 0 \
  --out_csv ./submission.csv

# Kaggle CSV format:
# Image_ID,PredictionString
# 1,<conf> <bb_left> <bb_top> <bb_width> <bb_height> 0 <conf> ...
