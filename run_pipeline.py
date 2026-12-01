"""
run_pipeline.py
تشغيل خط أنابيب المشروع بالكامل بالترتيب:
1) تحميل البيانات الأصلية (إذا لم تكن موجودة)
2) توليد صور الـ Image Augmentation ولوحات العينات
3) تطبيق الـ Image Filtering وحفظ عينات المقارنة
4) تدريب النموذجين (الأصلية vs المعززة) واستخراج الجداول والرسوم البيانية
"""

import subprocess
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
VENV_PYTHON = Path(__file__).resolve().parent / ".venv" / "Scripts" / "python.exe"
PYTHON_EXE = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable

SCRIPTS = [
    "01_download_dataset.py",
    "02_image_augmentation.py",
    "03_image_filtering.py",
    "04_train_and_compare.py",
]


def main():
    for script in SCRIPTS:
        script_path = SRC_DIR / script
        print(f"\n{'=' * 60}\nRunning: {script}\n{'=' * 60}")
        subprocess.run([PYTHON_EXE, str(script_path)], check=True)
    print("\n[+] Full Image Processing pipeline completed successfully!")


if __name__ == "__main__":
    main()
