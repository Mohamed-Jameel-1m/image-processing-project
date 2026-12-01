"""
01_download_dataset.py
تحميل مجموعة صور حقيقية من مستودع PlantVillage على GitHub
(3 فئات لأمراض أوراق البطاطس: Healthy, Early_Blight, Late_Blight)
وتقسيمها إلى مجلدي التدريب (train) والاختبار (test).
"""

import json
import os
import random
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
ORIG_DIR = BASE_DIR / "dataset" / "01_Original_Images"

CLASSES = {
    "Healthy": "Potato___healthy",
    "Early_Blight": "Potato___Early_blight",
    "Late_Blight": "Potato___Late_blight",
}

TRAIN_PER_CLASS = 30
TEST_PER_CLASS = 25
TOTAL_PER_CLASS = TRAIN_PER_CLASS + TEST_PER_CLASS


def fetch_class_files(repo_folder: str):
    encoded = urllib.parse.quote(repo_folder)
    api_url = f"https://api.github.com/repos/spMohanty/PlantVillage-Dataset/contents/raw/color/{encoded}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    image_items = [
        item for item in items
        if item.get("type") == "file" and item.get("name", "").lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    return image_items


def download_one(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 1000:
        return True
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return True


def main():
    random.seed(42)
    tasks = []
    summary = {}

    for clean_name, repo_folder in CLASSES.items():
        print(f"[*] Fetching file list for {clean_name} ({repo_folder})...")
        items = fetch_class_files(repo_folder)
        random.shuffle(items)
        selected = items[:TOTAL_PER_CLASS]
        train_items = selected[:TRAIN_PER_CLASS]
        test_items = selected[TRAIN_PER_CLASS:TOTAL_PER_CLASS]

        for idx, item in enumerate(train_items, 1):
            ext = Path(item["name"]).suffix.lower() or ".jpg"
            dest = ORIG_DIR / "train" / clean_name / f"{clean_name.lower()}_train_{idx:03d}{ext}"
            tasks.append((item["download_url"], dest))

        for idx, item in enumerate(test_items, 1):
            ext = Path(item["name"]).suffix.lower() or ".jpg"
            dest = ORIG_DIR / "test" / clean_name / f"{clean_name.lower()}_test_{idx:03d}{ext}"
            tasks.append((item["download_url"], dest))

        summary[clean_name] = {
            "train": len(train_items),
            "test": len(test_items),
            "total": len(selected),
        }

    print(f"[*] Downloading {len(tasks)} images in parallel...")
    completed = 0
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(download_one, url, dest) for url, dest in tasks]
        for fut in as_completed(futures):
            fut.result()
            completed += 1
            if completed % 30 == 0 or completed == len(tasks):
                print(f"    Downloaded {completed}/{len(tasks)} images")

    meta_path = ORIG_DIR / "dataset_summary.json"
    meta_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[+] Dataset download complete:", json.dumps(summary))


if __name__ == "__main__":
    main()
