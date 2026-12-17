# -*- coding: utf-8 -*-
# ==========================================================================
#  CV-013 : Plant leaf identification with shape moments
#  التعرف على نوع النبات من شكل ورقته باستخدام عزوم الشكل (Shape Moments)
#
#  خطوات المشروع بالترتيب:
#    0) تنزيل صور Flavia (مرة واحدة فقط)
#    1) فصل الورقة عن الخلفية بطريقة Otsu ثم تنظيفها بالـ Morphology
#    2) استخراج 9 خصائص للشكل: area ratio + eccentricity + 7 Hu invariants
#    3) تدريب مصنفين: Random Forest و SVM
#    4) النتائج: الدقة، مصفوفة الالتباس، أهمية الخصائص، اختبار الثبات
#    5) حفظ النموذج المدرب حتى يستخدمه predict.py على صورة واحدة
#
#  طريقة التشغيل:   python leaf_project.py
# ==========================================================================

import os                                   # مكتبة التعامل مع المجلدات والملفات
import csv                                  # مكتبة كتابة الجداول بصيغة CSV
import hashlib                              # مكتبة حساب بصمة الملف (MD5) للتأكد من سلامته
import tarfile                              # مكتبة فك الملفات المضغوطة من نوع tar
import urllib.request                       # مكتبة تنزيل الملفات من الانترنت

import cv2                                  # مكتبة OpenCV لمعالجة الصور
import joblib                               # مكتبة حفظ النموذج المدرب في ملف
import numpy as np                          # مكتبة NumPy للعمليات الرياضية على المصفوفات
import matplotlib                           # مكتبة الرسم البياني
matplotlib.use("Agg")                       # نطلب من مكتبة الرسم ان تحفظ الصور في ملفات بدون فتح نوافذ
import matplotlib.pyplot as plt             # واجهة الرسم التي نستخدمها لرسم الاشكال

from sklearn.model_selection import train_test_split        # دالة تقسيم البيانات الى تدريب واختبار
from sklearn.model_selection import StratifiedShuffleSplit  # اداة تكرار التقسيم العشوائي عدة مرات
from sklearn.model_selection import cross_val_score         # دالة تدريب واختبار النموذج على كل تقسيم
from sklearn.compose import ColumnTransformer               # اداة اختيار اعمدة محددة من جدول الخصائص
from sklearn.dummy import DummyClassifier                   # مصنف ساذج لا يتعلم شيئا (للمقارنة فقط)
from sklearn.ensemble import RandomForestClassifier         # مصنف الغابة العشوائية
from sklearn.svm import SVC                                 # مصنف SVM
from sklearn.preprocessing import StandardScaler            # اداة توحيد مقياس الخصائص
from sklearn.pipeline import make_pipeline                  # اداة ربط اكثر من خطوة في نموذج واحد
from sklearn.metrics import accuracy_score                  # دالة حساب الدقة
from sklearn.metrics import classification_report           # دالة حساب precision و recall لكل نوع
from sklearn.metrics import confusion_matrix                # دالة حساب مصفوفة الالتباس
from sklearn.metrics import ConfusionMatrixDisplay          # اداة رسم مصفوفة الالتباس


# ==========================================================================
#  الاعدادات (كل ما يمكن تغييره موجود هنا فقط)
# ==========================================================================

DATA_DIR = "Leaves"                         # اسم المجلد الذي توضع فيه صور الاوراق
RESULTS_DIR = "results"                     # اسم المجلد الذي تحفظ فيه النتائج
ARCHIVE_NAME = "Leaves.tar.bz2"             # اسم الملف المضغوط الذي ينزل من الموقع
DATA_URL = ("https://downloads.sourceforge.net/project/flavia/"
            "Leaf%20Image%20Dataset/1.0/Leaves.tar.bz2")    # رابط تنزيل الصور من موقع Flavia

DATA_MD5 = "8d3ca661e201f4eac8d0975e7b6b5853"   # بصمة الملف المنشورة في موقع Flavia للتأكد من سلامة التنزيل
MODEL_FILE = os.path.join(RESULTS_DIR, "model.joblib")      # الملف الذي نحفظ فيه النموذج المدرب

TEST_SIZE = 0.30                            # نسبة صور الاختبار (30%) والباقي 70% للتدريب
RANDOM_SEED = 42                            # رقم ثابت حتى تتكرر نفس النتائج في كل تشغيل
REPEATS = 20                                # عدد مرات اعادة التقسيم العشوائي لقياس ثبات الدقة

# الانواع العشرة المستخدمة: اسم النوع ثم رقم اول صورة ورقم اخر صورة له في Flavia
# (في Flavia اسم كل صورة هو رقم، وكل نوع له مدى ارقام خاص به)
SPECIES = {
    "Bamboo":         (1001, 1059),         # الخيزران: ورقة طويلة ورفيعة
    "Horse chestnut": (1060, 1122),         # كستناء الحصان: ورقة بيضوية طويلة
    "Redbud":         (1123, 1194),         # الردبد الصيني: ورقة بشكل قلب
    "Japanese maple": (1268, 1323),         # القيقب الياباني: ورقة مفصصة مثل كف اليد
    "Castor aralia":  (1386, 1437),         # الاراليا: ورقة مفصصة عريضة
    "Deodar":         (2347, 2423),         # الارز: ورقة ابرية رفيعة جدا
    "Ginkgo":         (2424, 2485),         # الجنكة: ورقة بشكل مروحة
    "Trident maple":  (3282, 3334),         # القيقب الثلاثي: ورقة بثلاثة فصوص
    "Canadian poplar": (3447, 3510),        # الحور الكندي: ورقة مثلثة الشكل
    "Tulip tree":     (3511, 3563),         # شجرة التوليب: ورقة بشكل مميز مقطوع القمة
}

# اسماء الخصائص التسع بنفس ترتيب استخراجها (تستخدم في الرسم والطباعة)
FEATURE_NAMES = ["area_ratio", "eccentricity",
                 "hu1", "hu2", "hu3", "hu4", "hu5", "hu6", "hu7"]


# ==========================================================================
#  الخطوة 0 : تنزيل الصور
# ==========================================================================

def download_dataset():
    """تنزل صور Flavia وتفك ضغطها اذا لم تكن موجودة."""
    if os.path.isdir(DATA_DIR):                             # اذا كان مجلد الصور موجودا مسبقا
        return                                              # لا نفعل شيئا ونخرج من الدالة
    if not os.path.isfile(ARCHIVE_NAME):                    # اذا لم يكن الملف المضغوط منزلا
        print("Downloading the Flavia dataset (966 MB, please wait)...")   # نخبر المستخدم ببدء التنزيل
        # ننزل باسم مؤقت ثم نغير الاسم، حتى لا يبقى ملف ناقص بالاسم الصحيح اذا انقطع الانترنت
        urllib.request.urlretrieve(DATA_URL, ARCHIVE_NAME + ".part")
        os.replace(ARCHIVE_NAME + ".part", ARCHIVE_NAME)    # اكتمل التنزيل فنعطيه اسمه النهائي

    print("Checking and extracting images...")              # نخبر المستخدم ببدء الفحص وفك الضغط
    with open(ARCHIVE_NAME, "rb") as file:                  # نفتح الملف المضغوط كبيانات خام
        md5 = hashlib.file_digest(file, "md5").hexdigest()  # نحسب بصمة الملف
    if md5 != DATA_MD5:                                     # اذا اختلفت عن البصمة المنشورة فالملف تالف
        raise SystemExit(f"{ARCHIVE_NAME} is damaged. Delete it and run again.")   # نوقف البرنامج برسالة واضحة

    with tarfile.open(ARCHIVE_NAME, "r:bz2") as archive:    # نفتح الملف المضغوط للقراءة
        archive.extractall(DATA_DIR + "_tmp", filter="data")    # نفك الصور في مجلد مؤقت بشكل امن
    os.rename(DATA_DIR + "_tmp", DATA_DIR)                  # اكتمل الفك فنعطي المجلد اسمه النهائي


def find_images():
    """ترجع قاموسا: رقم الصورة -> مسار ملفها على القرص."""
    found = {}                                              # قاموس فارغ نملؤه بالصور التي نجدها
    for folder, _, files in os.walk(DATA_DIR):              # نمر على مجلد الصور وكل المجلدات التي بداخله
        for name in files:                                  # نمر على كل ملف في المجلد الحالي
            number, extension = os.path.splitext(name)      # نفصل اسم الملف عن امتداده
            if extension.lower() == ".jpg" and number.isdigit():    # نقبل فقط صور jpg التي اسمها رقم
                found[int(number)] = os.path.join(folder, name)     # نخزن المسار الكامل مقابل رقم الصورة
    return found                                            # نرجع القاموس


# ==========================================================================
#  الخطوة 1 : فصل الورقة عن الخلفية (Otsu + Morphology)
# ==========================================================================

def segment_leaf(image):
    """تاخذ صورة ملونة وترجع (قناع ابيض واسود للورقة ، حدود الورقة)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)          # نحول الصورة الملونة الى رمادية
    gray = cv2.GaussianBlur(gray, (5, 5), 0)                # نطبق تنعيما خفيفا لتقليل الضوضاء

    # Otsu يختار العتبة تلقائيا. نستخدم INV لان الورقة داكنة والخلفية بيضاء،
    # فنريد ان تصبح الورقة بيضاء (255) والخلفية سوداء (0)
    _, mask = cv2.threshold(gray, 0, 255,
                            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))   # عنصر بنائي دائري صغير 5×5
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)   # Opening: يزيل النقاط البيضاء الصغيرة الشاردة
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # Closing: يسد الثقوب السوداء الصغيرة داخل الورقة

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)  # نجد الحدود الخارجية لكل جسم ابيض
    if len(contours) == 0:                                  # اذا لم نجد اي جسم في الصورة
        return None, None                                   # نرجع لا شيء (فشل الفصل)

    contour = max(contours, key=cv2.contourArea)            # نختار اكبر جسم لانه هو الورقة
    clean = np.zeros_like(mask)                             # ننشئ صورة سوداء بنفس حجم القناع
    cv2.drawContours(clean, [contour], -1, 255, cv2.FILLED) # نرسم الورقة فقط مملوءة بالابيض (بلا ثقوب)
    return clean, contour                                   # نرجع القناع النظيف وحدود الورقة


# ==========================================================================
#  الخطوة 2 : استخراج الخصائص التسع
# ==========================================================================

def extract_features(image):
    """تاخذ صورة ملونة وترجع 9 ارقام تصف شكل الورقة."""
    mask, contour = segment_leaf(image)                     # نفصل الورقة اولا
    if mask is None:                                        # اذا فشل الفصل
        return None                                         # نرجع لا شيء

    # ---- الخاصية 1 : area ratio (نسبة المساحة) ----
    # مساحة الورقة مقسومة على مساحة الغلاف المحدب (Convex hull) المحيط بها.
    # الورقة الملساء قيمتها قريبة من 1 ، والورقة المفصصة قيمتها اقل.
    # اخترنا الغلاف المحدب لانه لا يتغير بالتدوير (عكس المستطيل المحيط).
    hull = cv2.convexHull(contour)                          # نحسب الغلاف المحدب للورقة
    leaf_area = cv2.contourArea(contour)                    # مساحة الورقة نفسها
    hull_area = cv2.contourArea(hull)                       # مساحة الغلاف المحدب
    if hull_area == 0:                                      # حماية من القسمة على صفر
        return None                                         # نرجع لا شيء
    area_ratio = leaf_area / hull_area                      # نسبة المساحة

    # ---- الخاصية 2 : eccentricity (الاستطالة) من العزوم المركزية ----
    m = cv2.moments(mask, binaryImage=True)                 # نحسب كل عزوم الشكل
    mu20 = m["mu20"]                                        # العزم المركزي mu20: انتشار الشكل افقيا
    mu02 = m["mu02"]                                        # العزم المركزي mu02: انتشار الشكل عموديا
    mu11 = m["mu11"]                                        # العزم المركزي mu11: ميلان الشكل
    root = np.sqrt(4 * mu11 ** 2 + (mu20 - mu02) ** 2)      # الجذر المشترك في معادلة المحورين
    major = (mu20 + mu02 + root) / 2                        # انتشار الشكل على المحور الطويل
    minor = (mu20 + mu02 - root) / 2                        # انتشار الشكل على المحور القصير
    eccentricity = np.sqrt(1 - minor / major)               # 0 للدائرة ويقترب من 1 للشكل الطويل

    # ---- الخصائص 3 الى 9 : Hu invariants السبعة ----
    hu = cv2.HuMoments(m).flatten()                         # نحسب عزوم Hu السبعة كقائمة ارقام
    # قيم Hu صغيرة جدا (مثل 0.0000001) ومتفاوتة، لذلك ناخذ اللوغاريتم
    # حتى تصبح ارقاما مريحة للمصنف. القيمة المطلقة لان اللوغاريتم لا يقبل السالب.
    hu_log = -np.log10(np.abs(hu) + 1e-30)                  # 1e-30 رقم ضئيل يمنع حساب لوغاريتم الصفر

    return np.concatenate(([area_ratio, eccentricity], hu_log))    # نجمع الخصائص التسع في قائمة واحدة


# ==========================================================================
#  تحميل البيانات: نقرا الصور ونحسب خصائصها
# ==========================================================================

def load_dataset():
    """ترجع: X جدول الخصائص ، y ارقام الانواع ، paths مسارات الصور."""
    images = find_images()                                  # نجلب مسارات كل الصور الموجودة
    X, y, paths = [], [], []                                # ثلاث قوائم فارغة: خصائص، انواع، مسارات
    for label, (name, (first, last)) in enumerate(SPECIES.items()):    # نمر على الانواع العشرة ونعطي كل نوع رقما
        count = 0                                           # عداد صور هذا النوع
        for number in range(first, last + 1):               # نمر على ارقام صور هذا النوع
            if number not in images:                        # اذا كانت الصورة غير موجودة على القرص
                continue                                    # نتجاوزها
            image = cv2.imread(images[number])              # نقرا الصورة من القرص
            if image is None:                               # اذا تعذرت قراءة الملف
                continue                                    # نتجاوزه
            features = extract_features(image)              # نستخرج الخصائص التسع
            if features is None:                            # اذا فشل الاستخراج
                continue                                    # نتجاوز الصورة
            X.append(features)                              # نضيف الخصائص الى الجدول
            y.append(label)                                 # نضيف رقم النوع
            paths.append(images[number])                    # نحفظ مسار الصورة (نحتاجه في اختبار الثبات)
            count += 1                                      # نزيد العداد
        print(f"  {name:16s}: {count} images")              # نطبع عدد الصور المقروءة لهذا النوع
        if count == 0:                                      # اذا لم نجد اي صورة لهذا النوع
            raise SystemExit(f"No images found for '{name}'. "
                             f"Check the '{DATA_DIR}' folder.")    # نوقف البرنامج برسالة واضحة
    return np.array(X), np.array(y), np.array(paths)        # نحول القوائم الى مصفوفات ونرجعها


# ==========================================================================
#  دوال مساعدة للرسم
# ==========================================================================

def save_segmentation_example(path):
    """تحفظ صورة توضح مراحل الفصل لورقة واحدة (تفيد في التقرير)."""
    image = cv2.imread(path)                                # نقرا الصورة
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)          # النسخة الرمادية
    _, otsu = cv2.threshold(gray, 0, 255,
                            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)   # ناتج Otsu قبل التنظيف
    mask, _ = segment_leaf(image)                           # القناع النهائي بعد التنظيف
    figure, axes = plt.subplots(1, 4, figsize=(14, 4))      # شكل فيه اربع صور متجاورة
    axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))  # الصورة الاصلية (نحول الالوان من BGR الى RGB)
    axes[0].set_title("1. Original")                        # عنوان الصورة الاولى
    axes[1].imshow(gray, cmap="gray")                       # الصورة الرمادية
    axes[1].set_title("2. Grayscale")                       # عنوان الصورة الثانية
    axes[2].imshow(otsu, cmap="gray")                       # ناتج Otsu
    axes[2].set_title("3. Otsu threshold")                  # عنوان الصورة الثالثة
    axes[3].imshow(mask, cmap="gray")                       # القناع النهائي
    axes[3].set_title("4. After morphology")                # عنوان الصورة الرابعة
    for axis in axes:                                       # نمر على الصور الاربع
        axis.axis("off")                                    # نخفي المحاور والارقام حولها
    figure.tight_layout()                                   # نرتب المسافات بين الصور
    figure.savefig(os.path.join(RESULTS_DIR, "segmentation_example.png"), dpi=150, bbox_inches="tight")   # نحفظ الشكل في ملف
    plt.close(figure)                                       # نغلق الشكل لتحرير الذاكرة


def save_species_overview(paths, y):
    """تحفظ صورة فيها ورقة واحدة من كل نوع وتحتها القناع الناتج عن الفصل."""
    figure, axes = plt.subplots(2, len(SPECIES), figsize=(20, 4))   # صفان: الصور الاصلية ثم الاقنعة
    for label, name in enumerate(SPECIES):                  # نمر على الانواع العشرة
        image = cv2.imread(paths[y == label][0])            # نقرا اول صورة من هذا النوع
        mask, _ = segment_leaf(image)                       # نفصل الورقة
        axes[0, label].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))   # الصف الاول: الصورة الاصلية
        axes[0, label].set_title(name)                      # اسم النوع فوق الصورة
        axes[1, label].imshow(mask, cmap="gray")            # الصف الثاني: القناع
    for axis in axes.flat:                                  # نمر على كل الصور
        axis.axis("off")                                    # نخفي المحاور والارقام حولها
    figure.tight_layout()                                   # نرتب المسافات
    figure.savefig(os.path.join(RESULTS_DIR, "species_overview.png"), dpi=150, bbox_inches="tight")   # نحفظ الشكل
    plt.close(figure)                                       # نغلق الشكل


def save_table(filename, header, rows):
    """تحفظ جدولا بصيغة CSV يفتح في Excel."""
    with open(os.path.join(RESULTS_DIR, filename), "w", newline="", encoding="utf-8") as file:   # نفتح الملف للكتابة
        writer = csv.writer(file)                           # اداة كتابة الجداول
        writer.writerow(header)                             # السطر الاول: عناوين الاعمدة
        writer.writerows(rows)                              # بقية الاسطر: البيانات


def save_confusion_matrix(y_true, y_pred, title, filename):
    """ترسم مصفوفة الالتباس وتحفظها."""
    names = list(SPECIES.keys())                            # اسماء الانواع بالترتيب
    matrix = confusion_matrix(y_true, y_pred)               # نحسب المصفوفة: الصف=النوع الحقيقي والعمود=المتوقع
    figure, axis = plt.subplots(figsize=(9, 8))             # ننشئ شكلا للرسم
    display = ConfusionMatrixDisplay(matrix, display_labels=names)     # نجهز اداة الرسم مع اسماء الانواع
    display.plot(ax=axis, cmap="Blues", xticks_rotation=45, colorbar=False)    # نرسم المصفوفة بلون ازرق
    axis.set_title(title)                                   # عنوان الرسم
    figure.tight_layout()                                   # نرتب الهوامش
    figure.savefig(os.path.join(RESULTS_DIR, filename), dpi=150)       # نحفظ الرسم في ملف
    plt.close(figure)                                       # نغلق الشكل


def save_feature_importance(forest):
    """ترسم اهمية كل خاصية حسب الغابة العشوائية وتحفظها."""
    importance = forest.feature_importances_                # نسبة اعتماد الغابة على كل خاصية (مجموعها 1)
    order = np.argsort(importance)                          # ترتيب الخصائص من الاقل اهمية الى الاكثر
    figure, axis = plt.subplots(figsize=(8, 5))             # ننشئ شكلا للرسم
    axis.barh(np.array(FEATURE_NAMES)[order], importance[order], color="#1f4e79")   # اعمدة افقية مرتبة
    axis.set_xlabel("Importance")                           # عنوان المحور الافقي
    axis.set_title("Random Forest feature importance")      # عنوان الرسم
    figure.tight_layout()                                   # نرتب الهوامش
    figure.savefig(os.path.join(RESULTS_DIR, "feature_importance.png"), dpi=150)    # نحفظ الرسم
    plt.close(figure)                                       # نغلق الشكل


def save_report_figure(y_true, predictions, forest):
    """ترسم شكلا واحدا للتقرير: مصفوفتا الالتباس واهمية الخصائص، بخط مقروء عند الطباعة."""
    names = list(SPECIES)                                   # اسماء الانواع بالترتيب
    plt.rcParams.update({"font.size": 7})                   # حجم الخط المناسب للطباعة
    figure, axes = plt.subplots(1, 3, figsize=(7.1, 2.7), layout="constrained",
                                gridspec_kw={"width_ratios": [1, 1, 0.7]})   # ثلاثة رسوم متجاورة
    for axis, letter, (name, predicted) in zip(axes, "ab", predictions.items()):    # نمر على المصنفين
        matrix = confusion_matrix(y_true, predicted)        # نحسب مصفوفة الالتباس
        axis.imshow(matrix, cmap="Blues")                   # نرسمها: الازرق الاغمق يعني عددا اكبر
        for row, column in np.argwhere(matrix > 0):         # نمر على الخلايا غير الصفرية فقط
            axis.text(column, row, matrix[row, column], ha="center", va="center",
                      color="white" if matrix[row, column] > 11 else "black")   # نكتب العدد بلون واضح
        axis.set_xticks(range(len(names)), names, rotation=90)  # اسماء الانواع المتوقعة تحت الرسم
        axis.set_yticks(range(len(names)), names if letter == "a" else [])  # الانواع الحقيقية بجانب الرسم الاول
        axis.set_title(f"({letter}) {name}")                # عنوان الرسم
        axis.set_xlabel("Predicted")                        # المحور الافقي: النوع المتوقع
    axes[0].set_ylabel("True")                              # المحور العمودي: النوع الحقيقي
    order = np.argsort(forest.feature_importances_)         # ترتيب الخصائص من الاقل الى الاكثر اهمية
    axes[2].barh(np.array(FEATURE_NAMES)[order], forest.feature_importances_[order],
                 height=0.6, color="#1f4e79")               # اعمدة افقية لاهمية الخصائص
    for place, i in enumerate(order):                       # نمر على الاعمدة
        axes[2].text(forest.feature_importances_[i] + 0.004, place,
                     f"{forest.feature_importances_[i]:.3f}", va="center")  # نكتب القيمة بجانب كل عمود
    axes[2].set_xlim(0, 0.26)                               # نترك مساحة لكتابة القيم
    axes[2].set_xticks([])                                  # القيم مكتوبة فلا نحتاج ارقام المحور
    axes[2].spines[["top", "right", "bottom"]].set_visible(False)   # نخفي الاطار غير الضروري
    axes[2].set_title("(c) RF importance")                  # عنوان الرسم
    figure.savefig(os.path.join(RESULTS_DIR, "report_figure.png"), dpi=300)     # نحفظ الشكل بدقة الطباعة
    plt.close(figure)                                       # نغلق الشكل
    plt.rcParams.update({"font.size": 10})                  # نعيد حجم الخط الاصلي لبقية الرسوم


# ==========================================================================
#  اختبار الثبات (Invariance check): تدوير وتكبير صور الاختبار
# ==========================================================================

def rotate_image(image, angle):
    """تدور الصورة بزاوية معينة حول مركزها بدون قص الورقة."""
    height, width = image.shape[:2]                         # ارتفاع وعرض الصورة
    pad = max(height, width) // 2                           # حجم الهامش الذي نضيفه حول الصورة
    padded = cv2.copyMakeBorder(image, pad, pad, pad, pad,
                                cv2.BORDER_CONSTANT, value=(255, 255, 255))   # نضيف هامشا ابيض حتى لا تنقص الورقة
    new_height, new_width = padded.shape[:2]                # الحجم الجديد بعد اضافة الهامش
    center = (new_width / 2, new_height / 2)                # مركز الصورة
    rotation = cv2.getRotationMatrix2D(center, angle, 1.0)  # مصفوفة التدوير بالزاوية المطلوبة وبدون تكبير
    return cv2.warpAffine(padded, rotation, (new_width, new_height),
                          borderValue=(255, 255, 255))      # ننفذ التدوير ونملا الفراغات بالابيض


def scale_image(image, factor):
    """تكبر او تصغر الصورة بمعامل معين."""
    # INTER_AREA هي الانسب للتصغير و INTER_CUBIC هي الانسب للتكبير
    method = cv2.INTER_AREA if factor < 1 else cv2.INTER_CUBIC
    return cv2.resize(image, None, fx=factor, fy=factor,
                      interpolation=method)                 # نغير حجم الصورة بنفس النسبة افقيا وعموديا


# التحويلات التي نختبرها: اسم التحويل ثم الدالة التي تنفذه
TRANSFORMS = {
    "Rotate 30":  lambda img: rotate_image(img, 30),        # تدوير 30 درجة
    "Rotate 90":  lambda img: rotate_image(img, 90),        # تدوير 90 درجة
    "Rotate 145": lambda img: rotate_image(img, 145),       # تدوير 145 درجة
    "Scale x0.5": lambda img: scale_image(img, 0.5),        # تصغير الى النصف
    "Scale x1.5": lambda img: scale_image(img, 1.5),        # تكبير مرة ونصف
    "Rotate 30 + Scale x0.5": lambda img: scale_image(rotate_image(img, 30), 0.5),   # الاثنان معا
}


def invariance_check(paths, y_true, X_original, models):
    """تعيد حساب الخصائص بعد كل تحويل وتقيس: تغير الخصائص ودقة المصنفين."""
    accuracy_rows = [["Original", 0.0] +
                     [round(100 * accuracy_score(y_true, model.predict(X_original)), 2)
                      for model in models.values()]]        # السطر الاول: الصور بدون تحويل للمقارنة
    feature_rows = []                                       # جدول تغير كل خاصية على حدة
    for name, transform in TRANSFORMS.items():              # نمر على كل تحويل
        # نقرا كل صورة اختبار ونطبق عليها التحويل ثم نستخرج خصائصها من جديد
        X_new = np.array([extract_features(transform(cv2.imread(path))) for path in paths])

        # نسبة تغير الخصائص عن قيمها الاصلية (كلما اقتربت من صفر كان الثبات افضل)
        change = 100 * np.abs(X_new - X_original) / (np.abs(X_original) + 1e-9)   # التغير النسبي المئوي
        feature_rows.append([name] + [round(v, 3) for v in change.mean(axis=0)])  # متوسط التغير لكل خاصية

        row = [name, round(change.mean(), 2)]               # بداية السطر: التحويل ومتوسط التغير العام
        for model in models.values():                       # نمر على المصنفين
            row.append(round(100 * accuracy_score(y_true, model.predict(X_new)), 2))   # الدقة بعد التحويل
        accuracy_rows.append(row)                           # نضيف السطر الى الجدول
    return accuracy_rows, feature_rows                      # نرجع الجدولين


def save_invariance_example(path):
    """تحفظ صورة لورقة واحدة بعد كل تحويل مع قيم بعض خصائصها."""
    image = cv2.imread(path)                                # نقرا الصورة
    versions = {"Original": image}                          # النسخة الاصلية اولا
    for name, transform in TRANSFORMS.items():              # نمر على التحويلات
        versions[name] = transform(image)                   # نضيف النسخة المحولة
    figure, axes = plt.subplots(1, len(versions), figsize=(20, 4))   # صورة لكل نسخة
    for axis, (name, version) in zip(axes, versions.items()):   # نمر على النسخ
        f = extract_features(version)                       # خصائص هذه النسخة
        axis.imshow(segment_leaf(version)[0], cmap="gray")  # نعرض القناع
        axis.set_title(f"{name}\n{version.shape[1]}x{version.shape[0]} px\narea ratio={f[0]:.3f}\n"
                       f"ecc={f[1]:.3f}  hu1={f[2]:.3f}", fontsize=11)   # القيم فوق الصورة
        axis.axis("off")                                    # نخفي المحاور
    figure.tight_layout()                                   # نرتب المسافات
    figure.savefig(os.path.join(RESULTS_DIR, "invariance_example.png"), dpi=150, bbox_inches="tight")   # نحفظ الشكل
    plt.close(figure)                                       # نغلق الشكل


# ==========================================================================
#  المصنفات
# ==========================================================================

def build_models():
    """تنشئ المصنفين المطلوبين (غير مدربين بعد)."""
    forest = RandomForestClassifier(n_estimators=300,
                                    random_state=RANDOM_SEED)   # غابة عشوائية من 300 شجرة قرار
    # SVM حساس لاختلاف مقياس الخصائص، لذلك نوحد المقياس اولا (StandardScaler) ثم نصنف
    svm = make_pipeline(StandardScaler(),
                        SVC(kernel="rbf", C=10, gamma="scale"))   # نموذج من خطوتين: توحيد المقياس ثم SVM
    return {"Random Forest": forest, "SVM": svm}            # نرجعهما في قاموس لتسهيل المرور عليهما


def build_baselines():
    """تنشئ طريقتين بسيطتين للمقارنة (baseline) حتى نعرف ماذا اضافت طريقتنا."""
    # الاولى: تختار دائما النوع الاكثر عددا في التدريب بدون النظر الى الورقة
    most_frequent = DummyClassifier(strategy="most_frequent")
    # الثانية: نفس الغابة العشوائية لكن باول خاصيتين فقط (area_ratio و eccentricity) وبدون عزوم Hu
    no_hu = make_pipeline(ColumnTransformer([("two_features", "passthrough", [0, 1])]),
                          RandomForestClassifier(n_estimators=300, random_state=RANDOM_SEED))
    return {"Most frequent": most_frequent, "RF without Hu": no_hu}     # نرجعهما في قاموس


def repeated_accuracy(X, y):
    """تكرر تقسيم 70/30 عدة مرات وترجع متوسط الدقة وانحرافها المعياري لكل مصنف."""
    # تقسيم واحد قد يكون محظوظا او سيئ الحظ، والتكرار يبين المدى الحقيقي للدقة
    splits = StratifiedShuffleSplit(n_splits=REPEATS, test_size=TEST_SIZE,
                                    random_state=RANDOM_SEED)   # 20 تقسيما عشوائيا مختلفا
    result = {}                                             # قاموس النتائج
    for name, model in {**build_baselines(), **build_models()}.items():     # نمر على طرق المقارنة ثم المصنفين
        scores = 100 * cross_val_score(model, X, y, cv=splits)  # ندرب ونختبر على كل تقسيم
        result[name] = (scores.mean(), scores.std())        # المتوسط والانحراف المعياري
    return result                                           # نرجع النتائج


# ==========================================================================
#  البرنامج الرئيسي
# ==========================================================================

def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))    # نعمل من داخل مجلد المشروع مهما كان مكان التشغيل
    os.makedirs(RESULTS_DIR, exist_ok=True)                 # ننشئ مجلد النتائج اذا لم يكن موجودا
    report = []                                             # قائمة نجمع فيها كل ما سنكتبه في ملف النتائج

    # ---------- الخطوة 0 و 1 و 2 ----------
    download_dataset()                                      # ننزل الصور اذا لم تكن موجودة
    print("Extracting features from images...")             # رسالة للمستخدم
    X, y, paths = load_dataset()                            # نقرا الصور ونحسب خصائصها
    print(f"Total: {len(X)} images, {X.shape[1]} features each")   # نطبع عدد الصور وعدد الخصائص

    # ---------- التقسيم 70 / 30 لكل نوع ----------
    # stratify=y تضمن ان كل نوع يقسم بنفس النسبة 70/30 وليس المجموع فقط
    index = np.arange(len(X))                               # ارقام تسلسلية للصور
    train, test = train_test_split(index, test_size=TEST_SIZE,
                                   stratify=y, random_state=RANDOM_SEED)   # نقسم الارقام الى تدريب واختبار
    X_train, y_train = X[train], y[train]                   # بيانات التدريب
    X_test, y_test = X[test], y[test]                       # بيانات الاختبار
    report.append(f"Train images: {len(train)}   Test images: {len(test)}")   # نسجل الاعداد في التقرير

    # ---------- الخطوة 3 : تدريب المصنفين ----------
    models = build_models()                                 # ننشئ المصنفين
    for model in models.values():                           # نمر عليهما
        model.fit(X_train, y_train)                         # ندرب كل مصنف على بيانات التدريب فقط
    forest = models["Random Forest"]                        # نحتاج الغابة وحدها لحساب اهمية الخصائص
    baselines = build_baselines()                           # ننشئ طريقتي المقارنة
    for model in baselines.values():                        # نمر عليهما
        model.fit(X_train, y_train)                         # ندربهما على نفس بيانات التدريب
    joblib.dump(models, MODEL_FILE)                         # نحفظ النموذجين حتى يستخدمهما predict.py

    # ---------- الخطوة 4 أ : الدقة ومصفوفة الالتباس ----------
    report.append("")                                       # سطر فارغ في التقرير
    report.append("=== Accuracy on test set ===")           # عنوان قسم الدقة
    for name, model in baselines.items():                   # طرق المقارنة اولا
        accuracy = 100 * accuracy_score(y_test, model.predict(X_test))  # دقتها على نفس صور الاختبار
        report.append(f"{name:14s}: {accuracy:.2f} %  (baseline)")      # نسجلها في التقرير
    names = list(SPECIES)                                   # اسماء الانواع بالترتيب
    predictions = {}                                        # نحفظ توقعات كل مصنف لجدول التوقعات
    for name, model in models.items():                      # نمر على المصنفين
        predicted = model.predict(X_test)                   # المصنف يتوقع انواع صور الاختبار
        accuracy = 100 * accuracy_score(y_test, predicted)  # نسبة التوقعات الصحيحة
        report.append(f"{name:14s}: {accuracy:.2f} %")      # نسجل الدقة في التقرير
        filename = "confusion_" + name.lower().replace(" ", "_") + ".png"   # اسم ملف رسم المصفوفة
        save_confusion_matrix(y_test, predicted,
                              f"{name} - accuracy {accuracy:.1f}%", filename)   # نرسم ونحفظ مصفوفة الالتباس
        predictions[name] = predicted                       # نحتفظ بالتوقعات
        per_class = classification_report(y_test, predicted, target_names=names,
                                          output_dict=True)  # precision و recall و F1 لكل نوع
        save_table("per_species_" + name.lower().replace(" ", "_") + ".csv",
                   ["species", "precision", "recall", "f1", "test_images"],
                   [[n] + [round(v, 3) for v in per_class[n].values()] for n in names])   # نحفظها في جدول

    # جدول بكل صور الاختبار وما توقعه كل مصنف (مفيد لمعرفة الصور التي اخطا فيها)
    save_table("test_predictions.csv", ["image", "true", "random_forest", "svm"],
               [[os.path.basename(paths[i]), names[y[i]], names[a], names[b]]
                for i, a, b in zip(test, predictions["Random Forest"], predictions["SVM"])])

    report.append("")                                       # سطر فارغ
    report.append(f"=== Accuracy over {REPEATS} random 70/30 splits ===")   # عنوان القسم
    for name, (mean, std) in repeated_accuracy(X, y).items():   # نكرر التجربة بتقسيمات مختلفة
        report.append(f"{name:14s}: {mean:.2f} +/- {std:.2f} %")    # المتوسط والانحراف المعياري

    # ---------- الخطوة 4 ب : اهمية الخصائص ----------
    report.append("")                                       # سطر فارغ
    report.append("=== Random Forest feature importance ===")   # عنوان القسم
    for i in np.argsort(forest.feature_importances_)[::-1]: # نمر على الخصائص من الاهم الى الاقل اهمية
        report.append(f"{FEATURE_NAMES[i]:14s}: {forest.feature_importances_[i]:.3f}")   # نسجل اسم الخاصية واهميتها
    save_report_figure(y_test, predictions, forest)         # الشكل المجمع للتقرير
    save_feature_importance(forest)                         # نرسم ونحفظ الاهمية
    save_segmentation_example(paths[y == 3][0])             # مراحل الفصل لاول ورقة من النوع الرابع في القائمة
    save_species_overview(paths, y)                         # ورقة من كل نوع مع قناعها

    # ---------- الخطوة 4 ج : اختبار الثبات ----------
    print("Running invariance check (rotating and scaling test leaves)...")   # رسالة للمستخدم
    report.append("")                                       # سطر فارغ
    report.append("=== Invariance check (test leaves) ===") # عنوان القسم
    compared = {**models, **baselines}                      # المصنفان ثم طريقتا المقارنة
    accuracy_rows, feature_rows = invariance_check(paths[test], y_test, X_test, compared)   # ننفذ الاختبار
    header = ["transform", "mean_feature_change_%"]         # اول عمودين في الجدول
    header += [name.lower().replace(" ", "_") + "_acc_%" for name in compared]      # عمود دقة لكل طريقة
    save_table("invariance_accuracy.csv", header, accuracy_rows)    # جدول الدقة بعد كل تحويل
    save_table("invariance_features_change_percent.csv", ["transform"] + FEATURE_NAMES, feature_rows)   # تغير كل خاصية
    report.append(f"{'Transform':24s}{'Feature change %':>17s}"
                  + "".join(f"{name:>15s}" for name in compared))   # عنوان الجدول النصي
    for name, change, *accuracies in accuracy_rows:         # نمر على اسطر الجدول
        report.append(f"{name:24s}{change:17.2f}"
                      + "".join(f"{value:15.2f}" for value in accuracies))  # نضيف السطر الى التقرير
    save_invariance_example(paths[y == 7][0])               # صورة توضح الثبات لاول ورقة من النوع الثامن

    # ---------- حفظ التقرير وطباعته ----------
    text = "\n".join(report)                                # نجمع كل الاسطر في نص واحد
    print("\n" + text)                                      # نطبع التقرير على الشاشة
    with open(os.path.join(RESULTS_DIR, "results.txt"), "w", encoding="utf-8") as file:   # نفتح ملف النتائج للكتابة
        file.write(text + "\n")                             # نكتب التقرير في الملف
    print(f"\nAll results saved in the '{RESULTS_DIR}' folder.")   # نخبر المستخدم بمكان النتائج


if __name__ == "__main__":                                  # هذا الشرط يتحقق عند تشغيل الملف مباشرة
    main()                                                  # نشغل البرنامج الرئيسي
