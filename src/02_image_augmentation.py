"""
02_image_augmentation.py
الجزء الأول: Image Augmentation
تطبيق 5 تقنيات Augmentation مختلفة، وحفظ كل تقنية في فولدر مستقل (By_Technique)
بالإضافة إلى تجميع مجموعة التدريب الموسعة (Combined_Training_Set) واستخراج لوحات العينات للتقرير.
"""

import json
import shutil
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
ORIG_TRAIN_DIR = BASE_DIR / "dataset" / "01_Original_Images" / "train"
AUG_BASE_DIR = BASE_DIR / "dataset" / "02_Augmented_Images"
BY_TECH_DIR = AUG_BASE_DIR / "By_Technique"
COMBINED_DIR = AUG_BASE_DIR / "Combined_Training_Set"
SAMPLES_DIR = BASE_DIR / "results" / "samples"

CLASSES = ["Healthy", "Early_Blight", "Late_Blight"]


def aug_rotation(img: np.ndarray, idx: int = 0) -> np.ndarray:
    """تدوير الصورة بزاوية ±25 درجة مع انعكاس الحواف لمنع السواد في الأركان."""
    angle = 25 if idx % 2 == 0 else -25
    h, w = img.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def aug_flip(img: np.ndarray, idx: int = 0) -> np.ndarray:
    """قلب أفقي أو رأسي لمحاكاة اختلاف اتجاه التقاط الورقة."""
    flip_code = 1 if idx % 2 == 0 else 0
    return cv2.flip(img, flip_code)


def aug_brightness_contrast(img: np.ndarray, idx: int = 0) -> np.ndarray:
    """تعديل السطوع والتباين لمحاكاة تغير إضاءة الشمس والظل في الحقل."""
    if idx % 2 == 0:
        return cv2.convertScaleAbs(img, alpha=1.22, beta=20)
    return cv2.convertScaleAbs(img, alpha=0.82, beta=-15)


def aug_zoom_crop(img: np.ndarray, idx: int = 0) -> np.ndarray:
    """تقريب مركزي بنسبة 20% لمحاكاة تغير المسافة بين الكاميرا والورقة."""
    h, w = img.shape[:2]
    margin_y, margin_x = int(h * 0.10), int(w * 0.10)
    cropped = img[margin_y:h - margin_y, margin_x:w - margin_x]
    return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_CUBIC)


def aug_gaussian_noise(img: np.ndarray, idx: int = 0) -> np.ndarray:
    """إضافة ضوضاء غاوسية خفيفة لمحاكاة تشويش مستشعر الكاميرا ورفع متانة النموذج."""
    rng = np.random.default_rng(seed=1000 + idx)
    noise = rng.normal(loc=0.0, scale=14.0, size=img.shape)
    noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy


TECHNIQUES = [
    ("01_Rotation", "Rotation (±25°)", aug_rotation),
    ("02_Horizontal_Vertical_Flip", "Flip (H/V)", aug_flip),
    ("03_Brightness_Contrast", "Brightness/Contrast", aug_brightness_contrast),
    ("04_Zoom_Crop", "Zoom & Crop (1.2x)", aug_zoom_crop),
    ("05_Gaussian_Noise", "Gaussian Noise (σ=14)", aug_gaussian_noise),
]


def save_sample_grids(sample_records: dict):
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    per_tech_dir = SAMPLES_DIR / "per_technique"
    per_tech_dir.mkdir(parents=True, exist_ok=True)

    # 1) لوحة شاملة: 3 صفوف (الفئات الثلاث) × 6 أعمدة (الأصلية + 5 تقنيات)
    fig, axes = plt.subplots(len(CLASSES), 6, figsize=(15, 7.6), dpi=220)
    fig.patch.set_facecolor("#ffffff")

    col_titles = ["Original Image"] + [label for _, label, _ in TECHNIQUES]
    row_labels = {
        "Healthy": "Healthy Leaf",
        "Early_Blight": "Early Blight",
        "Late_Blight": "Late Blight",
    }

    for r, cls in enumerate(CLASSES):
        imgs = sample_records[cls]
        for c, (img_bgr, title) in enumerate(zip(imgs, col_titles)):
            ax = axes[r, c]
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            ax.imshow(img_rgb)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#cbd5e1")
                spine.set_linewidth(1.0)
            if r == 0:
                ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0f3d3e", pad=8)
            if c == 0:
                ax.set_ylabel(row_labels[cls], fontsize=10.5, fontweight="bold", color="#1e293b", labelpad=8)

    plt.tight_layout(pad=1.0)
    grid_path = SAMPLES_DIR / "augmentation_samples_grid.png"
    plt.savefig(grid_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 2) شريط مستقل لكل تقنية على حدة (الأصلية بجانب المعدلة لكل فئة)
    for tech_idx, (folder_name, label, _) in enumerate(TECHNIQUES, start=1):
        fig, axes = plt.subplots(1, 6, figsize=(13.5, 2.6), dpi=200)
        fig.patch.set_facecolor("#ffffff")
        for cls_i, cls in enumerate(CLASSES):
            orig_bgr = sample_records[cls][0]
            aug_bgr = sample_records[cls][tech_idx]

            ax_o = axes[cls_i * 2]
            ax_a = axes[cls_i * 2 + 1]
            ax_o.imshow(cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB))
            ax_a.imshow(cv2.cvtColor(aug_bgr, cv2.COLOR_BGR2RGB))
            ax_o.set_title(f"{cls}\n(Original)", fontsize=8.5, color="#475569")
            ax_a.set_title(f"{cls}\n({label})", fontsize=8.5, fontweight="bold", color="#0f3d3e")
            for a in (ax_o, ax_a):
                a.set_xticks([])
                a.set_yticks([])

        plt.tight_layout(pad=0.6)
        plt.savefig(per_tech_dir / f"sample_{folder_name}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def main():
    if BY_TECH_DIR.exists():
        shutil.rmtree(BY_TECH_DIR)
    if COMBINED_DIR.exists():
        shutil.rmtree(COMBINED_DIR)

    stats = {"original_train": 0, "augmented_generated": 0, "combined_total": 0, "per_technique": {}}
    for folder_name, _, _ in TECHNIQUES:
        stats["per_technique"][folder_name] = 0

    sample_records = {}

    for cls in CLASSES:
        cls_src = ORIG_TRAIN_DIR / cls
        cls_combined = COMBINED_DIR / cls
        cls_combined.mkdir(parents=True, exist_ok=True)

        images = sorted(cls_src.glob("*.*"))
        for idx, img_path in enumerate(images):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)

            # حفظ الصورة الأصلية ضمن مجموعة التدريب المجمعة
            cv2.imwrite(str(cls_combined / f"{img_path.stem}_orig.jpg"), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            stats["original_train"] += 1
            stats["combined_total"] += 1

            if idx == 0:
                sample_records[cls] = [img]

            # تطبيق كل تقنية Augmentation وحفظها في فولدرها الخاص + الفولدر المجمع
            for folder_name, _, func in TECHNIQUES:
                aug_img = func(img, idx)
                tech_cls_dir = BY_TECH_DIR / folder_name / cls
                tech_cls_dir.mkdir(parents=True, exist_ok=True)

                out_name = f"{img_path.stem}_{folder_name.lower()}.jpg"
                cv2.imwrite(str(tech_cls_dir / out_name), aug_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                cv2.imwrite(str(cls_combined / out_name), aug_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

                stats["per_technique"][folder_name] += 1
                stats["augmented_generated"] += 1
                stats["combined_total"] += 1

                if idx == 0:
                    sample_records[cls].append(aug_img)

    save_sample_grids(sample_records)
    (AUG_BASE_DIR / "augmentation_summary.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("[+] Augmentation complete:", json.dumps(stats))


if __name__ == "__main__":
    main()
