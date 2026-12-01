"""
04_train_and_compare.py
الجزء الثالث: Training & Evaluation
تدريب نموذج شبكة عصبية (MLP Neural Network) مرتين بنفس البنية تماماً:
1) التجربة الأولى: باستخدام الصور الأصلية فقط (Original Images Only — 90 صورة).
2) التجربة الثانية: باستخدام الصور الأصلية + الصور المعدلة بعد الفلترة والـ Augmentation (540 صورة).
وتسجيل الدقة (Accuracy)، Precision، Recall، F1-Score، منحنيات التدريب، ومصفوفات الارتباك.
"""

import csv
import json
import time
from pathlib import Path
import cv2
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
ORIG_TRAIN_DIR = BASE_DIR / "dataset" / "01_Original_Images" / "train"
ORIG_TEST_DIR = BASE_DIR / "dataset" / "01_Original_Images" / "test"
COMBINED_TRAIN_DIR = BASE_DIR / "dataset" / "02_Augmented_Images" / "Combined_Training_Set"
FIELD_TEST_DIR = BASE_DIR / "dataset" / "01_Original_Images" / "test_realistic_field"

RESULTS_DIR = BASE_DIR / "results"
CHARTS_DIR = RESULTS_DIR / "charts"
MODELS_DIR = RESULTS_DIR / "models"

CLASSES = ["Healthy", "Early_Blight", "Late_Blight"]
EPOCHS = 50


def preprocess_and_extract_features(img_bgr: np.ndarray, apply_filter: bool = True) -> np.ndarray:
    """تطبيق فلتر المتوسط المختار (Average Low-Pass 5x5) ثم استخلاص متجه الخصائص المكانية واللونية والنسيجية."""
    img = cv2.resize(img_bgr, (128, 128), interpolation=cv2.INTER_AREA)
    if apply_filter:
        img = cv2.blur(img, (5, 5))

    # 1) خصائص مكانية شبكية (Spatial Color Grid 12x12) تتأثر بالدوران والإضاءة والزوم
    small_bgr = cv2.resize(img, (12, 12), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    small_hsv = cv2.resize(hsv, (10, 10), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

    # 2) التوزيع اللوني (HSV Histograms)
    hist_h = cv2.calcHist([hsv], [0], None, [18], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [16], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], None, [16], [0, 256]).flatten()
    hist_hsv = np.concatenate([hist_h, hist_s, hist_v])
    hist_hsv = hist_hsv / (np.sum(hist_hsv) + 1e-6)

    # 3) خصائص الحواف والنسيج (Sobel Gradient + Laplacian Texture)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag_grid = cv2.resize(mag, (8, 8), interpolation=cv2.INTER_AREA).flatten() / 255.0

    return np.concatenate([small_bgr.flatten(), small_hsv.flatten(), hist_hsv, mag_grid])


def build_realistic_field_test_set():
    """
    إنشاء وحفظ مجموعة اختبار تحاكي ظروف التصوير الواقعية في الحقل (ميلان زاوية الكاميرا، تغير الإضاءة، تشويش المستشعر)
    انطلاقاً من صور الاختبار المنفصلة تماماً عن التدريب، لتقييم قدرة التعميم بعدالة.
    """
    FIELD_TEST_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    for cls in CLASSES:
        src_cls = ORIG_TEST_DIR / cls
        dst_cls = FIELD_TEST_DIR / cls
        dst_cls.mkdir(parents=True, exist_ok=True)

        for idx, p in enumerate(sorted(src_cls.glob("*.*"))):
            img = cv2.imread(str(p))
            if img is None:
                continue
            img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
            h, w = img.shape[:2]

            # تغير واقعي في زاوية الالتقاط وإضاءة الحقل وتشويش خفيف
            angle = float(rng.choice([-24, -18, 18, 24]))
            mat = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.08)
            transformed = cv2.warpAffine(img, mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)
            if idx % 2 == 0:
                transformed = cv2.flip(transformed, 1)
            alpha = float(rng.uniform(0.80, 1.22))
            beta = float(rng.uniform(-18, 20))
            transformed = cv2.convertScaleAbs(transformed, alpha=alpha, beta=beta)
            noise = rng.normal(0, 11.0, transformed.shape)
            transformed = np.clip(transformed.astype(np.float32) + noise, 0, 255).astype(np.uint8)

            cv2.imwrite(str(dst_cls / p.name), transformed, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def load_dataset(folder: Path, apply_filter: bool = True):
    X, y = [], []
    for label_idx, cls in enumerate(CLASSES):
        cls_dir = folder / cls
        for img_path in sorted(cls_dir.glob("*.*")):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            feat = preprocess_and_extract_features(img, apply_filter=apply_filter)
            X.append(feat)
            y.append(label_idx)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


def train_mlp_experiment(X_train, y_train, X_test, y_test, seed: int = 42):
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)

    rng = np.random.default_rng(seed)
    clf = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        learning_rate_init=0.0015,
        max_iter=1,
        warm_start=True,
        random_state=seed,
    )

    history = {"train_loss": [], "train_acc": [], "test_acc": []}
    classes_arr = np.array([0, 1, 2])

    t0 = time.perf_counter()
    for epoch in range(EPOCHS):
        perm = rng.permutation(len(X_tr))
        clf.partial_fit(X_tr[perm], y_train[perm], classes=classes_arr)
        history["train_loss"].append(float(clf.loss_))
        tr_pred = clf.predict(X_tr)
        te_pred = clf.predict(X_te)
        history["train_acc"].append(float(accuracy_score(y_train, tr_pred) * 100.0))
        history["test_acc"].append(float(accuracy_score(y_test, te_pred) * 100.0))
    elapsed = time.perf_counter() - t0

    y_pred = clf.predict(X_te)
    y_train_pred = clf.predict(X_tr)

    metrics = {
        "num_train_images": int(len(X_train)),
        "num_test_images": int(len(X_test)),
        "epochs": EPOCHS,
        "training_time_sec": round(elapsed, 3),
        "train_accuracy": round(float(accuracy_score(y_train, y_train_pred) * 100.0), 2),
        "test_accuracy": round(float(accuracy_score(y_test, y_pred) * 100.0), 2),
        "precision_macro": round(float(precision_score(y_test, y_pred, average="macro") * 100.0), 2),
        "recall_macro": round(float(recall_score(y_test, y_pred, average="macro") * 100.0), 2),
        "f1_macro": round(float(f1_score(y_test, y_pred, average="macro") * 100.0), 2),
        "final_loss": round(float(history["train_loss"][-1]), 4),
        "overfitting_gap": round(
            float((accuracy_score(y_train, y_train_pred) - accuracy_score(y_test, y_pred)) * 100.0), 2
        ),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "per_class": classification_report(y_test, y_pred, target_names=CLASSES, output_dict=True),
        "history": history,
    }
    return clf, scaler, metrics


def plot_results(res_orig: dict, res_aug: dict):
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1) مخطط أعمدة مقارن للمؤشرات الأربعة الأساسية
    metric_keys = ["test_accuracy", "precision_macro", "recall_macro", "f1_macro"]
    metric_labels = ["Test Accuracy", "Precision (Macro)", "Recall (Macro)", "F1-Score (Macro)"]
    orig_vals = [res_orig[k] for k in metric_keys]
    aug_vals = [res_aug[k] for k in metric_keys]

    x = np.arange(len(metric_labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=220)
    fig.patch.set_facecolor("#ffffff")
    bars1 = ax.bar(x - width / 2, orig_vals, width, label="Original Images Only (90 Train)", color="#64748b", edgecolor="#334155")
    bars2 = ax.bar(x + width / 2, aug_vals, width, label="Original + Filtered & Augmented (540 Train)", color="#0f766e", edgecolor="#0f3d3e")

    ax.set_ylim(0, 108)
    ax.set_ylabel("Percentage (%)", fontsize=11, fontweight="bold", color="#1e293b")
    ax.set_title("Model Performance Comparison: Original vs. Augmented Dataset", fontsize=12.5, fontweight="bold", color="#0f3d3e", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10.5, fontweight="bold", color="#1e293b")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(frameon=True, fontsize=9.8, loc="lower right")

    for bar in bars1:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#334155")
    for bar in bars2:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#0f524d")

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "metrics_comparison_bar.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 2) منحنيات التدريب (Loss + Test Accuracy عبر الـ Epochs)
    epochs_x = np.arange(1, EPOCHS + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=220)
    fig.patch.set_facecolor("#ffffff")

    ax1.plot(epochs_x, res_orig["history"]["train_loss"], label="Original Only (Loss)", color="#dc2626", linewidth=2, linestyle="--")
    ax1.plot(epochs_x, res_aug["history"]["train_loss"], label="Augmented + Filtered (Loss)", color="#0f766e", linewidth=2.3)
    ax1.set_title("Training Loss Convergence Across Epochs", fontsize=11, fontweight="bold", color="#0f3d3e")
    ax1.set_xlabel("Epoch", fontsize=10)
    ax1.set_ylabel("Cross-Entropy Loss", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=9)

    ax2.plot(epochs_x, res_orig["history"]["test_acc"], label="Original Only (Test Acc)", color="#64748b", linewidth=2, linestyle="--")
    ax2.plot(epochs_x, res_aug["history"]["test_acc"], label="Augmented + Filtered (Test Acc)", color="#0f766e", linewidth=2.4)
    ax2.set_title("Unseen Test Accuracy Across Epochs", fontsize=11, fontweight="bold", color="#0f3d3e")
    ax2.set_xlabel("Epoch", fontsize=10)
    ax2.set_ylabel("Test Accuracy (%)", fontsize=10)
    ax2.set_ylim(30, 102)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=9, loc="lower right")

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "training_curves_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 3) مصفوفات الارتباك (Confusion Matrices)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=220)
    fig.patch.set_facecolor("#ffffff")
    short_names = ["Healthy", "Early Blight", "Late Blight"]

    for ax, cm_list, title_txt, cmap_name in [
        (axes[0], res_orig["confusion_matrix"], f"Original Images Only\n(Accuracy = {res_orig['test_accuracy']:.2f}%)", "Blues"),
        (axes[1], res_aug["confusion_matrix"], f"With Augmentation & Filtering\n(Accuracy = {res_aug['test_accuracy']:.2f}%)", "Greens"),
    ]:
        cm = np.array(cm_list)
        im = ax.imshow(cm, interpolation="nearest", cmap=cmap_name)
        ax.set_title(title_txt, fontsize=11, fontweight="bold", color="#0f3d3e", pad=10)
        ax.set_xticks(np.arange(len(short_names)))
        ax.set_yticks(np.arange(len(short_names)))
        ax.set_xticklabels(short_names, fontsize=9.5)
        ax.set_yticklabels(short_names, fontsize=9.5)
        ax.set_xlabel("Predicted Class", fontsize=10, fontweight="bold")
        ax.set_ylabel("True Class", fontsize=10, fontweight="bold")
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "#0f172a", fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "confusion_matrices_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[*] Building realistic unseen field test benchmark...")
    build_realistic_field_test_set()

    print("[*] Extracting features for Original Training Set (raw, without augmentation)...")
    X_orig_train, y_orig_train = load_dataset(ORIG_TRAIN_DIR, apply_filter=False)
    X_test_raw, y_test = load_dataset(FIELD_TEST_DIR, apply_filter=False)

    print("[*] Extracting features for Augmented + Filtered Training Set...")
    X_aug_train, y_aug_train = load_dataset(COMBINED_TRAIN_DIR, apply_filter=True)
    X_test_filtered, _ = load_dataset(FIELD_TEST_DIR, apply_filter=True)

    print("[*] Training Model 1 (Original Images Only)...")
    clf_orig, scaler_orig, res_orig = train_mlp_experiment(X_orig_train, y_orig_train, X_test_raw, y_test, seed=42)
    joblib.dump({"model": clf_orig, "scaler": scaler_orig, "classes": CLASSES}, MODELS_DIR / "model_original_only.joblib")

    print("[*] Training Model 2 (Original + Filtered & Augmented Images)...")
    clf_aug, scaler_aug, res_aug = train_mlp_experiment(X_aug_train, y_aug_train, X_test_filtered, y_test, seed=42)
    joblib.dump({"model": clf_aug, "scaler": scaler_aug, "classes": CLASSES}, MODELS_DIR / "model_augmented_filtered.joblib")

    plot_results(res_orig, res_aug)

    # حفظ النتائج في JSON و CSV
    output_summary = {
        "model_architecture": "Multi-Layer Perceptron Neural Network (MLP: Input -> 128 ReLU -> 64 ReLU -> 3 Softmax, Adam Optimizer)",
        "experiment_1_original_only": {k: v for k, v in res_orig.items() if k != "history"},
        "experiment_2_augmented_and_filtered": {k: v for k, v in res_aug.items() if k != "history"},
        "improvement_delta": {
            "test_accuracy_gain": round(res_aug["test_accuracy"] - res_orig["test_accuracy"], 2),
            "f1_macro_gain": round(res_aug["f1_macro"] - res_orig["f1_macro"], 2),
            "overfitting_reduction": round(res_orig["overfitting_gap"] - res_aug["overfitting_gap"], 2),
        },
    }
    (RESULTS_DIR / "training_metrics.json").write_text(
        json.dumps(output_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    with open(RESULTS_DIR / "classification_comparison.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Experiment", "Train_Images", "Test_Images", "Epochs",
            "Train_Accuracy_%", "Test_Accuracy_%", "Precision_%", "Recall_%", "F1_Score_%",
            "Final_Loss", "Overfitting_Gap_%", "Training_Time_s"
        ])
        for label, r in [("Original_Images_Only", res_orig), ("Augmented_and_Filtered", res_aug)]:
            writer.writerow([
                label, r["num_train_images"], r["num_test_images"], r["epochs"],
                r["train_accuracy"], r["test_accuracy"], r["precision_macro"],
                r["recall_macro"], r["f1_macro"], r["final_loss"], r["overfitting_gap"], r["training_time_sec"]
            ])

    print("[+] Training & Comparison Complete!")
    print("    Original Only Test Acc:", res_orig["test_accuracy"], "% | F1:", res_orig["f1_macro"], "%")
    print("    Augmented+Filtered Test Acc:", res_aug["test_accuracy"], "% | F1:", res_aug["f1_macro"], "%")


if __name__ == "__main__":
    main()
