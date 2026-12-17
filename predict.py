# -*- coding: utf-8 -*-
# ==========================================================================
#  تمييز نوع ورقة واحدة من صورة (للعرض امام الاستاذ)
#  يجب تشغيل leaf_project.py مرة واحدة قبله حتى يتكون النموذج المدرب
#  طريقة التشغيل:   python predict.py Leaves/Leaves/2424.jpg
# ==========================================================================

import os                                   # مكتبة التعامل مع المجلدات والملفات
import sys                                  # نقرا منها مسار الصورة المكتوب في سطر الاوامر

import cv2                                  # مكتبة معالجة الصور
import joblib                               # مكتبة تحميل النموذج المحفوظ
import numpy as np                          # مكتبة المصفوفات

import leaf_project as project              # نستخدم نفس دوال الفصل واستخراج الخصائص


def main():
    if len(sys.argv) != 2:                                  # اذا لم يكتب المستخدم مسار الصورة
        raise SystemExit("Usage: python predict.py <leaf image>")   # نوضح طريقة الاستخدام
    folder = os.path.dirname(os.path.abspath(__file__))     # مجلد المشروع
    model_path = os.path.join(folder, project.MODEL_FILE)   # مسار النموذج المحفوظ
    if not os.path.isfile(model_path):                      # اذا لم يتم التدريب بعد
        raise SystemExit("Run leaf_project.py first to train the models.")   # نطلب التدريب اولا
    if not os.path.isfile(sys.argv[1]):                     # اذا كان مسار الصورة خطا
        raise SystemExit(f"File not found: {sys.argv[1]}")  # نخبر المستخدم

    # imdecode بدل imread لان imread لا تقرا المسارات العربية في Windows
    image = cv2.imdecode(np.fromfile(sys.argv[1], dtype=np.uint8), cv2.IMREAD_COLOR)
    features = None if image is None else project.extract_features(image)   # نستخرج الخصائص التسع
    if features is None:                                    # اذا لم تكن صورة او لم نجد ورقة
        raise SystemExit("No leaf found in this file.")     # نوقف البرنامج

    for name, value in zip(project.FEATURE_NAMES, features):    # نمر على الخصائص
        print(f"{name:14s}: {value:.4f}")                   # نطبع قيمة كل خاصية

    names = list(project.SPECIES)                           # اسماء الانواع بالترتيب
    models = joblib.load(model_path)                        # نحمل المصنفين المدربين
    print()                                                 # سطر فارغ
    for name, model in models.items():                      # نمر على المصنفين
        print(f"{name:14s}-> {names[model.predict([features])[0]]}")   # نطبع النوع المتوقع
    votes = models["Random Forest"].predict_proba([features])[0]    # نسبة اصوات اشجار الغابة لكل نوع
    print("Top 3 (forest votes):", ", ".join(
        f"{names[i]} {100 * votes[i]:.0f}%" for i in np.argsort(votes)[::-1][:3]))   # اعلى ثلاثة انواع

    mask, contour = project.segment_leaf(image)             # نعيد الفصل لرسم حدود الورقة
    cv2.drawContours(image, [contour], -1, (0, 0, 255), 4)  # نرسم حدود الورقة بالاحمر
    side_by_side = np.hstack([image, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)])   # الصورة وبجانبها القناع
    output = os.path.join(folder, project.RESULTS_DIR, "last_prediction.jpg")   # ملف الصورة الناتجة
    cv2.imencode(".jpg", side_by_side)[1].tofile(output)    # نحفظ الصورة (tofile تدعم المسارات العربية)
    print("Saved:", output)                                 # نخبر المستخدم بمكانها


if __name__ == "__main__":                                  # يتحقق عند تشغيل الملف مباشرة
    main()                                                  # نشغل البرنامج
