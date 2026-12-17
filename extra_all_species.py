# -*- coding: utf-8 -*-
# ==========================================================================
#  تجربة اضافية (لقسم القيود في التقرير): نفس الطريقة على انواع Flavia كلها (32 نوعا)
#  الهدف: معرفة كم تنخفض الدقة عندما لا نختار انواعا مختلفة الشكل عن بعضها
#  طريقة التشغيل (بعد leaf_project.py):   python extra_all_species.py
# ==========================================================================

import os                                   # مكتبة التعامل مع المجلدات والملفات
import leaf_project as project              # نستخدم نفس دوال المشروع الاساسي بدون اي تغيير

# الانواع الباقية في Flavia (22 نوعا) ومدى ارقام صورها حسب جدول الموقع الرسمي
OTHER_SPECIES = {
    "Anhui barberry": (1552, 1616), "True indigo": (1195, 1267), "Nanmu": (1324, 1385),
    "Chinese cinnamon": (1497, 1551), "Goldenrain tree": (1438, 1496), "Big-fruited holly": (2001, 2050),
    "Japanese cheesewood": (2051, 2113), "Wintersweet": (2114, 2165), "Camphortree": (2166, 2230),
    "Japan arrowwood": (2231, 2290), "Sweet osmanthus": (2291, 2346), "Crape myrtle": (2486, 2546),
    "Oleander": (2547, 2612), "Yew plum pine": (2616, 2675), "Flowering cherry": (3001, 3055),
    "Glossy privet": (3056, 3110), "Chinese toon": (3111, 3175), "Peach": (3176, 3229),
    "Ford woodlotus": (3230, 3281), "Beale's barberry": (3335, 3389), "Southern magnolia": (3390, 3446),
    "Tangerine": (3566, 3621),
}

if __name__ == "__main__":                                  # يتحقق عند تشغيل الملف مباشرة
    os.chdir(os.path.dirname(os.path.abspath(__file__)))    # نعمل من داخل مجلد المشروع
    project.SPECIES.update(OTHER_SPECIES)                   # نضيف الانواع الباقية فيصبح المجموع 32 نوعا
    X, y, _ = project.load_dataset()                        # نستخرج نفس الخصائص التسع من كل الصور
    lines = [f"{len(X)} images, {len(project.SPECIES)} species"]   # اول سطر: عدد الصور والانواع
    for name, (mean, std) in project.repeated_accuracy(X, y).items():   # نكرر التقسيم والتدريب لكل مصنف
        lines.append(f"{name:14s}: {mean:.2f} +/- {std:.2f} %")    # متوسط الدقة والانحراف المعياري
    text = "\n".join(lines)                                 # نجمع الاسطر في نص واحد
    print("\n" + text)                                      # نطبع النتيجة
    with open(os.path.join(project.RESULTS_DIR, "all_32_species.txt"), "w", encoding="utf-8") as file:
        file.write(text + "\n")                             # نحفظ النتيجة في مجلد النتائج
