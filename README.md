# مشروع معالجة الصور الرقمية (Image Processing Project)
### تصنيف أمراض أوراق النباتات باستخدام تقنيات التعزيز (Augmentation) والترشيح (Filtering) وتعلّم الآلة

يحتوي هذا المجلد على التنفيذ الكامل للأجزاء الثلاثة المطلوبة في مشروع **Image Processing** بالاعتماد على بيانات حقيقية من مستودع **PlantVillage** (أوراق البطاطس: `Healthy`, `Early_Blight`, `Late_Blight`).

---

## 📁 هيكل مجلدات المشروع

```text
ImageProcessing-Project/
├── README.md                                  # توثيق المشروع وطريقة التشغيل
├── requirements.txt                           # مكتبات بايثون المطلوبة
├── run_pipeline.py                            # سكربت موحد لتشغيل المشروع بالكامل بخطوة واحدة
├── src/                                       # الأكواد البرمجية مقسمة حسب أجزاء المشروع
│   ├── 01_download_dataset.py                 # تحميل الصور الأصلية وتقسيم Train / Test
│   ├── 02_image_augmentation.py               # الجزء (1): تطبيق 5 تقنيات Augmentation واستخراج العينات
│   ├── 03_image_filtering.py                  # الجزء (2): تطبيق Average (Low-Pass) Filter ومقارنة الفلاتر
│   └── 04_train_and_compare.py                # الجزء (3): التدريب على الأصلية والمعدلة ومقارنة النتائج
├── dataset/
│   ├── 01_Original_Images/                    # الصور الأصلية (90 تدريب + 75 اختبار)
│   ├── 02_Augmented_Images/
│   │   ├── By_Technique/                      # مجلد مستقل لكل نوع Augmentation على حدة
│   │   │   ├── 01_Rotation/
│   │   │   ├── 02_Horizontal_Vertical_Flip/
│   │   │   ├── 03_Brightness_Contrast/
│   │   │   ├── 04_Zoom_Crop/
│   │   │   └── 05_Gaussian_Noise/
│   │   └── Combined_Training_Set/             # مجموعة التدريب المجمعة (540 صورة)
│   └── 03_Filtered_Images/
│       ├── Selected_Average_LowPass/          # الصور بعد تطبيق الفلتر المختار (Average Low-Pass 5x5)
│       └── Comparison_Samples/                # عينات مقارنة مع الفلاتر الأخرى (High-Pass, Max, Color)
├── results/
│   ├── samples/                               # لوحات العينات المطبوعة للتقرير
│   ├── charts/                                # الرسوم البيانية ومنحنيات التدريب ومصفوفات الارتباك
│   ├── models/                                # النماذج المدربة المحفوظة (.joblib)
│   ├── training_metrics.json                  # سجل كامل لنتائج التدريب والمقارنة بصيغة JSON
│   └── classification_comparison.csv          # جدول مقارنة الدقة والمؤشرات بصيغة CSV
└── report/
    ├── report.html                            # ملف مصدر التقرير
    └── Image_Processing_Project_Report.pdf    # التقرير النهائي الكامل بصيغة PDF
```

---

## 📊 ملخص نتائج التدريب والمقارنة

| التجربة | عدد صور التدريب | دقة الاختبار (Test Accuracy) | Macro Precision | Macro Recall | Macro F1-Score | فجوة Overfitting |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **الصور الأصلية فقط (Original Only)** | 90 | 69.33% | 71.49% | 69.33% | 69.78% | 30.67% |
| **بعد الفلترة والتعزيز (Augmented + Filtered)** | 540 | **86.67%** | **86.51%** | **86.67%** | **86.52%** | **13.33%** |

---

## ▶️ طريقة إعادة التشغيل (اختياري — جميع النتائج والصور مولّدة وجاهزة بالفعل)

```bash
pip install -r requirements.txt
python run_pipeline.py
```
