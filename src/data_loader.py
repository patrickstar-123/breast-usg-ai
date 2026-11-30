import os
import glob
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

IMG_SIZE = 256
CLASSES = ["normal", "benign", "malignant"]

def load_busi_dataset(dataset_dir="dataset"):
    images = []
    masks = []
    labels = []

    for label_idx, class_name in enumerate(CLASSES):
        class_dir = os.path.join(dataset_dir, class_name)
        if not os.path.exists(class_dir):
            raise FileNotFoundError(f"Folder tidak ditemukan: {class_dir}")

        all_files = glob.glob(os.path.join(class_dir, "*.png"))
        img_files = [f for f in all_files if "_mask" not in os.path.basename(f)]

        for img_path in img_files:
            img = cv2.imread(img_path, cv2.IMREAD_COLOR)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = img.astype(np.float32) / 255.0

            base_name = os.path.splitext(img_path)[0]
            mask_files = glob.glob(f"{base_name}_mask*.png")

            combined_mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
            for m_path in mask_files:
                m = cv2.imread(m_path, cv2.IMREAD_GRAYSCALE)
                m = cv2.resize(m, (IMG_SIZE, IMG_SIZE))
                m = (m > 127).astype(np.float32)
                combined_mask = np.maximum(combined_mask, m)

            images.append(img)
            masks.append(np.expand_dims(combined_mask, axis=-1))
            labels.append(label_idx)

    X = np.array(images, dtype=np.float32)
    Y_mask = np.array(masks, dtype=np.float32)
    Y_class = np.array(labels, dtype=np.int32)

    return train_test_split(
        X, Y_mask, Y_class, test_size=0.2, random_state=42, stratify=Y_class
    )

if __name__ == "__main__":
    X_train, X_val, M_train, M_val, y_train, y_val = load_busi_dataset()
    print(f"Sukses! Data Train: {len(X_train)} gambar | Data Val: {len(X_val)} gambar")
    