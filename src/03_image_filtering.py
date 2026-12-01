"""
03_image_filtering.py
الجزء الثاني: Image Filtering
اعتماد فلتر المتوسط المكاني (Average Filter — Low-Pass Filter) لتنعيم الضوضاء قبل استخلاص الخصائص،
مع عرض مقارنة عملية وبصرية بين الخيارات المذكورة:
(Average / Low-Pass vs. High-Pass vs. Max Filter vs. Color HSV Filter).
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
ORIG_DIR = BASE_DIR / "dataset" / "01_Original_Images"
FILTERED_BASE = BASE_DIR / "dataset" / "03_Filtered_Images"
SELECTED_FILTER_DIR = FILTERED_BASE / "Selected_Average_LowPass"
COMPARISON_DIR = FILTERED_BASE / "Comparison_Samples"
SAMPLES_DIR = BASE_DIR / "results" / "samples"

CLASSES = ["Healthy", "Early_Blight", "Late_Blight"]


def apply_average_lowpass(img: np.ndarray) -> np.ndarray:
    """الفلتر المختار: Average Filter (5x5 Mean Kernel) وهو من نوع Low-Pass Filter لإزالة التشويش."""
    return cv2.blur(img, (5, 5))


def apply_highpass_sharpen(img: np.ndarray) -> np.ndarray:
    """High-Pass Filter (Laplacian Edge Map + Sharpening) لإبراز الحواف والتفاصيل الدقيقة."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    lap_abs = cv2.convertScaleAbs(lap)
    return cv2.cvtColor(lap_abs, cv2.COLOR_GRAY2BGR)


def apply_max_filter(img: np.ndarray) -> np.ndarray:
    """Max Filter (5x5 Dilation) يستبدل كل بكسل بأعلى قيمة في الجوار."""
    kernel = np.ones((5, 5), np.uint8)
    return cv2.dilate(img, kernel)


def apply_color_filter(img: np.ndarray) -> np.ndarray:
    """Color Filter في فضاء HSV لعزل المناطق اللونية المصابة/الخضراء وتعزيز التباين اللوني."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.45, 0, 255)  # تعزيز التشبع اللوني للتمييز بين البقع والأنسجة السليمة
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def generate_filtering_visuals(sample_imgs: dict):
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)

    # 1) لوحة مقارنة شاملة بين أنواع الفلاتر الأربعة على الفئات الثلاث
    fig, axes = plt.subplots(len(CLASSES), 5, figsize=(14.5, 7.8), dpi=220)
    fig.patch.set_facecolor("#ffffff")

    titles = [
        "Original (With Noise)",
        "Average Filter [Selected]\n(Low-Pass 5×5)",
        "High-Pass Filter\n(Laplacian Edges)",
        "Max Filter\n(5×5 Maximum)",
        "Color Filter\n(HSV Saturation)",
    ]

    rng = np.random.default_rng(77)

    for r, cls in enumerate(CLASSES):
        clean_img = sample_imgs[cls]
        # إضافة تشويش طفيف لإظهار كفاءة فلتر Average (Low-Pass) بوضوح
        noisy = np.clip(clean_img.astype(np.float32) + rng.normal(0, 14, clean_img.shape), 0, 255).astype(np.uint8)
        avg_img = apply_average_lowpass(noisy)
        hp_img = apply_highpass_sharpen(clean_img)
        max_img = apply_max_filter(noisy)
        col_img = apply_color_filter(clean_img)

        # حفظ نسخ الفلاتر المقارنة داخل مجلد Comparison_Samples
        cls_comp = COMPARISON_DIR / cls
        cls_comp.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(cls_comp / f"{cls.lower()}_01_noisy_input.jpg"), noisy)
        cv2.imwrite(str(cls_comp / f"{cls.lower()}_02_average_lowpass_selected.jpg"), avg_img)
        cv2.imwrite(str(cls_comp / f"{cls.lower()}_03_highpass_laplacian.jpg"), hp_img)
        cv2.imwrite(str(cls_comp / f"{cls.lower()}_04_max_filter.jpg"), max_img)
        cv2.imwrite(str(cls_comp / f"{cls.lower()}_05_color_hsv.jpg"), col_img)

        row_imgs = [noisy, avg_img, hp_img, max_img, col_img]
        for c, im in enumerate(row_imgs):
            ax = axes[r, c]
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            ax.set_xticks([])
            ax.set_yticks([])
            border_col = "#0f766e" if c == 1 else "#cbd5e1"
            border_w = 2.4 if c == 1 else 1.0
            for spine in ax.spines.values():
                spine.set_edgecolor(border_col)
                spine.set_linewidth(border_w)
            if r == 0:
                col_color = "#0f3d3e" if c == 1 else "#334155"
                ax.set_title(titles[c], fontsize=9.8, fontweight="bold", color=col_color, pad=8)
            if c == 0:
                ax.set_ylabel(cls.replace("_", " "), fontsize=10.5, fontweight="bold", color="#1e293b", labelpad=8)

    plt.tight_layout(pad=1.0)
    plt.savefig(SAMPLES_DIR / "filtering_comparison_grid.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    if SELECTED_FILTER_DIR.exists():
        shutil.rmtree(SELECTED_FILTER_DIR)

    counts = {"train_filtered": 0, "test_filtered": 0}
    sample_imgs = {}

    for split in ["train", "test"]:
        for cls in CLASSES:
            src_cls = ORIG_DIR / split / cls
            dst_cls = SELECTED_FILTER_DIR / split / cls
            dst_cls.mkdir(parents=True, exist_ok=True)

            for idx, img_path in enumerate(sorted(src_cls.glob("*.*"))):
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
                filtered = apply_average_lowpass(img)
                cv2.imwrite(str(dst_cls / img_path.name), filtered, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                counts[f"{split}_filtered"] += 1
                if split == "train" and idx == 1 and cls not in sample_imgs:
                    sample_imgs[cls] = img

    generate_filtering_visuals(sample_imgs)
    summary = {
        "selected_filter_spatial": "Average Filter (5x5 Mean Kernel)",
        "selected_filter_frequency": "Low-Pass Filter",
        "processed_images": counts,
    }
    (FILTERED_BASE / "filtering_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("[+] Filtering complete:", json.dumps(summary))


if __name__ == "__main__":
    main()
