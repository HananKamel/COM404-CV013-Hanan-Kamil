<div align="center">

# 🍃 Plant Leaf Identification with Shape Moments

### التعرف على نوع النبات من شكل ورقته باستخدام عزوم الشكل

**COM404 · CV-013 · Recognition**

حنان كامل عبدالكاظم راضي · الدراسة المسائية

**[العربية](#arabic) · [English](#english) · [التقرير PDF / Report](report.pdf) · [النتائج / Results](results/)**

![Ten species and their masks](results/species_overview.png)

| | Random Forest | SVM |
|:---|:---:|:---:|
| **الدقة على صور الاختبار / Test accuracy** | **96.74%** | **97.28%** |

</div>

---

<a id="arabic"></a>

<div dir="rtl">

# العربية

**المحتويات:** [المشكلة](#ar-problem) · [البيانات](#ar-data) · [التشغيل](#ar-run) · [خطوات العمل](#ar-method) · [النتائج](#ar-results) · [القيود](#ar-limits) · [الملفات](#files) · [المصادر والذكاء الاصطناعي](#sources)

<a id="ar-problem"></a>

## 1. المشكلة

يحتاج المزارعون وعلماء النبات إلى معرفة نوع النبات من صورة ورقة واحدة. يحدد هذا المشروع النوع من **شكل الورقة فقط**، بلا لون ولا عروق، بخوارزميات رؤية حاسوبية كلاسيكية. ثم يقارن بين مصنفين: Random Forest وSVM.

<a id="ar-data"></a>

## 2. البيانات ومصدرها

- **المجموعة:** Flavia leaf dataset، وفيها 32 نوعاً و1907 صور حقيقية لأوراق على خلفية بيضاء.
- **الرابط:** https://flavia.sourceforge.net/
- **المستخدم هنا:** 10 أنواع، 611 صورة. قُسم كل نوع إلى 70% تدريب و30% اختبار.

| النوع | الاسم العلمي | شكل الورقة | أرقام الصور | المجموع | تدريب | اختبار |
|:---|:---|:---|:---:|:---:|:---:|:---:|
| Bamboo | *Phyllostachys edulis* | طويلة ورفيعة | <span dir="ltr">1001–1059</span> | 59 | 41 | 18 |
| Horse chestnut | *Aesculus chinensis* | بيضوية طويلة | <span dir="ltr">1060–1122</span> | 63 | 44 | 19 |
| Redbud | *Cercis chinensis* | بشكل قلب | <span dir="ltr">1123–1194</span> | 72 | 50 | 22 |
| Japanese maple | *Acer palmatum* | مفصصة مثل كف اليد | <span dir="ltr">1268–1323</span> | 56 | 39 | 17 |
| Castor aralia | *Kalopanax septemlobus* | مفصصة عريضة | <span dir="ltr">1386–1437</span> | 52 | 37 | 15 |
| Deodar | *Cedrus deodara* | إبرية رفيعة | <span dir="ltr">2347–2423</span> | 77 | 54 | 23 |
| Ginkgo | *Ginkgo biloba* | بشكل مروحة | <span dir="ltr">2424–2485</span> | 62 | 43 | 19 |
| Trident maple | *Acer buergerianum* | ثلاثة فصوص | <span dir="ltr">3282–3334</span> | 53 | 37 | 16 |
| Canadian poplar | *Populus × canadensis* | مثلثة الشكل | <span dir="ltr">3447–3510</span> | 64 | 45 | 19 |
| Tulip tree | *Liriodendron chinense* | قمتها مقطوعة | <span dir="ltr">3511–3563</span> | 53 | 37 | 16 |
| **المجموع** | | | | **611** | **427** | **184** |

الصور غير مرفوعة في المستودع لكبر حجمها (966 ميغابايت). ينزّلها البرنامج تلقائياً في أول تشغيل، ويتحقق من سلامتها ببصمة MD5 المنشورة في موقع Flavia.

<a id="ar-run"></a>

## 3. طريقة التشغيل

**المتطلبات:** Python 3.12 أو أحدث، واتصال بالإنترنت في أول تشغيل.

**1. تنزيل المشروع وتثبيت المكتبات**

</div>

```bash
git clone https://github.com/HananKamel/COM404-CV013-Hanan-Kamil.git
cd COM404-CV013-Hanan-Kamil
python -m pip install -r requirements.txt
```

<div dir="rtl">

**2. تشغيل المشروع كاملاً** (نحو دقيقة بعد اكتمال تنزيل الصور)

</div>

```bash
python leaf_project.py
```

<div dir="rtl">

تظهر هذه النتائج على الشاشة، وتُحفظ الأشكال والجداول في مجلد `results`:

</div>

```
=== Accuracy on test set ===
Most frequent : 12.50 %  (baseline)
RF without Hu : 91.30 %  (baseline)
Random Forest : 96.74 %
SVM           : 97.28 %

=== Accuracy over 20 random 70/30 splits ===
Most frequent : 12.50 +/- 0.00 %
RF without Hu : 90.08 +/- 1.48 %
Random Forest : 96.74 +/- 0.93 %
SVM           : 96.66 +/- 1.21 %
```

<div dir="rtl">

**3. تمييز ورقة واحدة** (بعد الخطوة 2)

</div>

```bash
python predict.py Leaves/Leaves/2367.jpg
```

<div dir="rtl">

يطبع الخصائص التسع والنوع المتوقع من كل مصنف (هنا Deodar)، ويحفظ صورة الورقة وحدودها في `results/last_prediction.jpg`.

**4. التجربة على الأنواع الـ32 كلها** (اختياري)

</div>

```bash
python extra_all_species.py
```

<div dir="rtl">

**إذا فشل التنزيل التلقائي:** نزّل `Leaves.tar.bz2` يدوياً من موقع Flavia، وضعه بجانب `leaf_project.py`، ثم أعد التشغيل.

<a id="ar-method"></a>

## 4. خطوات العمل بالتفصيل

</div>

```mermaid
flowchart LR
    A[صورة الورقة] --> B[رمادي + تنعيم]
    B --> C[عتبة Otsu]
    C --> D[Opening ثم Closing]
    D --> E[تسع خصائص للشكل]
    E --> F[Random Forest]
    E --> G[SVM]
    F --> H[نوع النبات]
    G --> H
```

<div dir="rtl">

### الخطوة 1: فصل الورقة عن الخلفية (`segment_leaf`)

1. تحويل الصورة الملونة إلى رمادية، ثم تنعيم خفيف بمرشح Gaussian ‏(5×5) لتقليل الضوضاء.
2. طريقة **Otsu** تختار تلقائياً العتبة التي تفصل بكسلات الورقة الداكنة عن الخلفية البيضاء أفضل فصل.
3. الناتج صورة أبيض وأسود: الورقة بيضاء والخلفية سوداء.

### الخطوة 2: التنظيف (`segment_leaf`)

1. عملية **Opening** تزيل النقاط الصغيرة الشاردة.
2. عملية **Closing** تسد الثقوب الصغيرة داخل الورقة.
3. يؤخذ أكبر جسم في الصورة، لأنه الورقة.

![مراحل الفصل](results/segmentation_example.png)

### الخطوة 3: استخراج تسع خصائص (`extract_features`)

| الخاصية | كيف تُحسب | ماذا تصف |
|:---|:---|:---|
| `area_ratio` | مساحة الورقة ÷ مساحة غلافها المحدب (convex hull) | التفصيص: قريبة من 1 للورقة الملساء، وأقل للمفصصة |
| `eccentricity` | من العزوم المركزية μ20 وμ02 وμ11 | الاستطالة: 0 للدائرة، وتقترب من 1 للشكل الطويل |
| `hu1` إلى `hu7` | عزوم Hu السبعة بعد أخذ اللوغاريتم | الشكل العام، ولا تتغير نظرياً بالتدوير والتكبير والإزاحة |

معادلة الاستطالة:

</div>

```math
\lambda_{1,2}=\frac{\mu_{20}+\mu_{02}\pm\sqrt{4\mu_{11}^{2}+(\mu_{20}-\mu_{02})^{2}}}{2}
\qquad
\text{eccentricity}=\sqrt{1-\frac{\lambda_2}{\lambda_1}}
```

<div dir="rtl">

- **لماذا الغلاف المحدب؟** مساحة المستطيل المحيط تتغير عند تدوير الورقة، ومساحة الغلاف المحدب لا تتغير.
- **لماذا اللوغاريتم؟** قيم عزوم Hu متباعدة جداً وبعضها بالغ الصغر، واللوغاريتم يقرّبها من بعضها.

### الخطوة 4: التدريب (`build_models`)

- **مصنف Random Forest:** يتكون من 300 شجرة قرار، والنوع هو الذي تختاره أغلب الأشجار.
- **مصنف SVM:** بنواة RBF و`C=10`. يسبقه `StandardScaler` لتوحيد مقياس الخصائص، لأن SVM يعتمد على المسافات.
- المصنفان يتدربان على صور التدريب فقط. إعداداتهما ثابتة ولم تُضبط على صور الاختبار.

### الخطوة 5: التقييم

- الدقة ومصفوفة الالتباس على 184 صورة لم يرها المصنفان.
- المقارنة بطريقتين أساسيتين (`build_baselines`): اختيار النوع الأكثر عدداً دائماً، وغابة عشوائية بلا عزوم Hu.
- تكرار التقسيم العشوائي 20 مرة (`repeated_accuracy`)، لأن تقسيماً واحداً قد يكون محظوظاً.
- تدوير صور الاختبار وتغيير حجمها، ثم إعادة الحساب (`invariance_check`).

<a id="ar-results"></a>

## 5. النتائج

### 5.1 الدقة

| الطريقة | دقة الاختبار | الأخطاء من 184 | متوسط 20 تقسيماً | الأنواع الـ32 كلها |
|:---|:---:|:---:|:---:|:---:|
| طريقة أساسية 1: النوع الأكثر عدداً دائماً | 12.50% | 161 | <span dir="ltr">12.50 ± 0.00%</span> | <span dir="ltr">4.01 ± 0.00%</span> |
| طريقة أساسية 2: الغابة بخاصيتين فقط، بلا عزوم Hu | 91.30% | 16 | <span dir="ltr">90.08 ± 1.48%</span> | <span dir="ltr">61.81 ± 1.29%</span> |
| **طريقتنا: Random Forest** | **96.74%** | 6 | <span dir="ltr">96.74 ± 0.93%</span> | <span dir="ltr">77.52 ± 1.30%</span> |
| **طريقتنا: SVM** | **97.28%** | 5 | <span dir="ltr">96.66 ± 1.21%</span> | <span dir="ltr">73.46 ± 1.44%</span> |

الطريقتان الأساسيتان (baseline) للمقارنة فقط. خفّضت عزوم Hu أخطاء الغابة العشوائية من 16 إلى 6.

المصنفان متكافئان عملياً، لأن الفرق بينهما أصغر من الانحراف المعياري بين التقسيمات.

### 5.2 مصفوفة الالتباس

الصف هو النوع الحقيقي، والعمود هو النوع المتوقع. الأرقام على القطر صحيحة، وما عداها أخطاء.

| Random Forest | SVM |
|:---:|:---:|
| ![](results/confusion_random_forest.png) | ![](results/confusion_svm.png) |

**كل الصور التي أخطأ فيها أحد المصنفين:**

| الصورة | النوع الحقيقي | Random Forest | SVM |
|:---:|:---|:---|:---|
| `1159` | Redbud | Canadian poplar ❌ | Redbud ✅ |
| `3549` | Tulip tree | Canadian poplar ❌ | Tulip tree ✅ |
| `1270` | Japanese maple | Castor aralia ❌ | Castor aralia ❌ |
| `1149` | Redbud | Redbud ✅ | Canadian poplar ❌ |
| `3558` | Tulip tree | Castor aralia ❌ | Tulip tree ✅ |
| `1156` | Redbud | Canadian poplar ❌ | Canadian poplar ❌ |
| `3307` | Trident maple | Tulip tree ❌ | Tulip tree ❌ |
| `3563` | Tulip tree | Tulip tree ✅ | Trident maple ❌ |

ثلاث صور أخطأ فيها المصنفان معاً: `1270` و`1156` و`3307`. كل أخطاء Redbud كانت لصالح Canadian poplar، لأن كلا النوعين عريض بقمة مدببة. ومعظم الأخطاء الباقية بين الأنواع المفصصة.

### 5.3 النتائج لكل نوع

| النوع | RF precision | RF recall | RF F1 | SVM precision | SVM recall | SVM F1 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Bamboo | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Horse chestnut | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Redbud | 1.000 | 0.909 | 0.952 | 1.000 | 0.909 | 0.952 |
| Japanese maple | 1.000 | 0.941 | 0.970 | 1.000 | 0.941 | 0.970 |
| Castor aralia | 0.882 | 1.000 | 0.938 | 0.938 | 1.000 | 0.968 |
| Deodar | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Ginkgo | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Trident maple | 1.000 | 0.938 | 0.968 | 0.938 | 0.938 | 0.938 |
| Canadian poplar | 0.864 | 1.000 | 0.927 | 0.905 | 1.000 | 0.950 |
| Tulip tree | 0.933 | 0.875 | 0.903 | 0.938 | 0.938 | 0.938 |

### 5.4 أهمية الخصائص في Random Forest

| الترتيب | الخاصية | الأهمية |
|:---:|:---|:---:|
| 1 | `area_ratio` | 0.191 |
| 2 | `hu1` | 0.180 |
| 3 | `eccentricity` | 0.155 |
| 4 | `hu2` | 0.146 |
| 5 | `hu3` | 0.103 |
| 6 | `hu4` | 0.069 |
| 7 | `hu6` | 0.066 |
| 8 | `hu5` | 0.046 |
| 9 | `hu7` | 0.044 |

![أهمية الخصائص](results/feature_importance.png)

أول ما يفرّق بين الأنواع هو التفصيص (`area_ratio`)، ثم الاستطالة (`hu1` و`eccentricity`).

### 5.5 اختبار الثبات

| التحويل على صور الاختبار | متوسط تغير الخصائص | دقة RF | دقة SVM |
|:---|:---:|:---:|:---:|
| الأصل بلا تحويل | 0.00% | 96.74% | 97.28% |
| تدوير 30° | 0.29% | 96.74% | 97.28% |
| تدوير 90° | 0.12% | 97.28% | 97.28% |
| تدوير 145° | 0.18% | 96.74% | 97.28% |
| تصغير إلى النصف | 1.23% | 96.74% | 97.28% |
| تكبير 1.5 مرة | 0.29% | 96.74% | 97.28% |
| تدوير 30° مع تصغير إلى النصف | 1.51% | 97.28% | 97.28% |

![الورقة نفسها بعد كل تحويل](results/invariance_example.png)

لم تنخفض الدقة بعد أي تحويل، وأكبر متوسط لتغير الخصائص 1.51%. سبب التغير الصغير أن التدوير والتصغير يعيدان حساب البكسلات عند حواف الورقة.

<a id="ar-limits"></a>

## 6. القيود

1. **الأنواع العشرة أشكالها متباعدة.** على الأنواع الـ32 كلها تنخفض الدقة إلى <span dir="ltr">77.52 ± 1.30%</span> (Random Forest) و<span dir="ltr">73.46 ± 1.44%</span> (SVM)، لأن الشكل وحده لا يفرّق بين الأوراق المتشابهة.
2. **الخلفية نظيفة.** لم تُختبر الطريقة على صور من الحقل، ويُتوقع أن يفشل Otsu مع خلفية معقدة.
3. **تدرّب البرنامج على 10 أنواع فقط.** إذا أُعطي ورقة من نوع آخر فلن يتعرف عليها، بل ينسبها خطأً إلى أقرب الأنواع العشرة شكلاً. مثال: صنّف ورقة خوخ (Peach) على أنها Horse chestnut.

**الخطوة التالية:** إضافة خصائص ملمس (LBP) تصف العروق إلى الخصائص التسع، وقياس أثرها على الأنواع الـ32.

</div>

---

<a id="english"></a>

# English

**Contents:** [Problem](#en-problem) · [Data](#en-data) · [How to run](#en-run) · [Method](#en-method) · [Results](#en-results) · [Limitations](#en-limits) · [Files](#files) · [Sources and AI use](#sources)

<a id="en-problem"></a>

## 1. Problem

Farmers and botanists need to identify plant species from a photo of a single leaf. This project identifies the species from the **leaf shape only**, without color or veins, using classical computer vision. It then compares two classifiers: a random forest and an SVM.

<a id="en-data"></a>

## 2. Data and source

- **Dataset:** Flavia leaf dataset, 32 species and 1,907 real leaf images on a white background.
- **Link:** https://flavia.sourceforge.net/
- **Used here:** 10 species, 611 images. Each species is split into 70% training and 30% test.

| Species | Scientific name | Leaf shape | Image numbers | Total | Train | Test |
|:---|:---|:---|:---:|:---:|:---:|:---:|
| Bamboo | *Phyllostachys edulis* | long and narrow | 1001–1059 | 59 | 41 | 18 |
| Horse chestnut | *Aesculus chinensis* | long oval | 1060–1122 | 63 | 44 | 19 |
| Redbud | *Cercis chinensis* | heart-shaped | 1123–1194 | 72 | 50 | 22 |
| Japanese maple | *Acer palmatum* | palm-like lobes | 1268–1323 | 56 | 39 | 17 |
| Castor aralia | *Kalopanax septemlobus* | broad lobes | 1386–1437 | 52 | 37 | 15 |
| Deodar | *Cedrus deodara* | thin needle | 2347–2423 | 77 | 54 | 23 |
| Ginkgo | *Ginkgo biloba* | fan-shaped | 2424–2485 | 62 | 43 | 19 |
| Trident maple | *Acer buergerianum* | three lobes | 3282–3334 | 53 | 37 | 16 |
| Canadian poplar | *Populus × canadensis* | triangular | 3447–3510 | 64 | 45 | 19 |
| Tulip tree | *Liriodendron chinense* | cut-off tip | 3511–3563 | 53 | 37 | 16 |
| **Total** | | | | **611** | **427** | **184** |

The images are not stored in this repository because of their size (966 MB). The program downloads them on the first run and checks them against the MD5 published on the Flavia website.

<a id="en-run"></a>

## 3. How to run

**Requirements:** Python 3.12 or newer, and an internet connection for the first run.

**1. Get the project and install the packages**

```bash
git clone https://github.com/HananKamel/COM404-CV013-Hanan-Kamil.git
cd COM404-CV013-Hanan-Kamil
python -m pip install -r requirements.txt
```

**2. Run the whole project** (about one minute once the images are downloaded)

```bash
python leaf_project.py
```

The program prints these results and saves the figures and tables in `results`:

```
=== Accuracy on test set ===
Most frequent : 12.50 %  (baseline)
RF without Hu : 91.30 %  (baseline)
Random Forest : 96.74 %
SVM           : 97.28 %

=== Accuracy over 20 random 70/30 splits ===
Most frequent : 12.50 +/- 0.00 %
RF without Hu : 90.08 +/- 1.48 %
Random Forest : 96.74 +/- 0.93 %
SVM           : 96.66 +/- 1.21 %
```

**3. Identify one leaf** (after step 2)

```bash
python predict.py Leaves/Leaves/2367.jpg
```

This prints the nine features and the species predicted by each classifier (Deodar here). It also saves the leaf with its outline in `results/last_prediction.jpg`.

**4. Try all 32 species** (optional)

```bash
python extra_all_species.py
```

**If the automatic download fails:** download `Leaves.tar.bz2` from the Flavia website, place it next to `leaf_project.py`, and run again.

<a id="en-method"></a>

## 4. Method, step by step

```mermaid
flowchart LR
    A[Leaf image] --> B[Grayscale + blur]
    B --> C[Otsu threshold]
    C --> D[Opening then closing]
    D --> E[9 shape features]
    E --> F[Random forest]
    E --> G[SVM]
    F --> H[Plant species]
    G --> H
```

### Step 1: Separate the leaf from the background (`segment_leaf`)

1. Convert the color image to grayscale and apply a light 5×5 Gaussian blur to reduce noise.
2. **Otsu's method** automatically picks the threshold that best separates the dark leaf pixels from the white background.
3. The result is a black-and-white mask: white leaf, black background.

### Step 2: Clean the mask (`segment_leaf`)

1. **Opening** removes small stray dots.
2. **Closing** fills small holes inside the leaf.
3. The largest object is kept, because it is the leaf.

![Segmentation stages](results/segmentation_example.png)

### Step 3: Extract nine features (`extract_features`)

| Feature | How it is computed | What it describes |
|:---|:---|:---|
| `area_ratio` | leaf area ÷ area of its convex hull | Lobes: close to 1 for a smooth leaf, lower for a lobed one |
| `eccentricity` | from the central moments μ20, μ02 and μ11 | Elongation: 0 for a circle, close to 1 for a long shape |
| `hu1` to `hu7` | the seven Hu invariants, on a log scale | Overall shape; in theory unchanged by rotation, scale and position |

Eccentricity is computed as:

```math
\lambda_{1,2}=\frac{\mu_{20}+\mu_{02}\pm\sqrt{4\mu_{11}^{2}+(\mu_{20}-\mu_{02})^{2}}}{2}
\qquad
\text{eccentricity}=\sqrt{1-\frac{\lambda_2}{\lambda_1}}
```

- **Why the convex hull?** The area of an upright bounding box changes when the leaf rotates. The convex hull area does not.
- **Why the logarithm?** The Hu values differ by many orders of magnitude, and the logarithm brings them onto a similar scale.

### Step 4: Train (`build_models`)

- **Random forest:** 300 decision trees; the species chosen by most trees wins.
- **SVM:** RBF kernel with `C=10`. `StandardScaler` comes first, because an SVM depends on distances.
- Both classifiers are trained on the training images only. Their settings are fixed and were not tuned on the test images.

### Step 5: Evaluate

- Accuracy and confusion matrix on 184 images that the classifiers have never seen.
- Two baselines for comparison (`build_baselines`): always the most frequent species, and a random forest without Hu moments.
- 20 repeated random splits (`repeated_accuracy`), because a single split can be lucky.
- Rotate and scale the test leaves, then measure again (`invariance_check`).

<a id="en-results"></a>

## 5. Results

### 5.1 Accuracy

| Method | Test accuracy | Errors out of 184 | Mean of 20 splits | All 32 species |
|:---|:---:|:---:|:---:|:---:|
| Baseline 1: always the most frequent species | 12.50% | 161 | 12.50 ± 0.00% | 4.01 ± 0.00% |
| Baseline 2: random forest on two features, no Hu moments | 91.30% | 16 | 90.08 ± 1.48% | 61.81 ± 1.29% |
| **Our method: random forest** | **96.74%** | 6 | 96.74 ± 0.93% | 77.52 ± 1.30% |
| **Our method: SVM** | **97.28%** | 5 | 96.66 ± 1.21% | 73.46 ± 1.44% |

The baselines are for comparison only. Hu moments cut the random forest errors from 16 to 6.

The two classifiers perform equally well in practice: the gap between them is smaller than the standard deviation across splits.

### 5.2 Confusion matrix

Rows are the true species and columns are the predicted species. Numbers on the diagonal are correct; all others are errors.

| Random forest | SVM |
|:---:|:---:|
| ![](results/confusion_random_forest.png) | ![](results/confusion_svm.png) |

**Every image that at least one classifier got wrong:**

| Image | True species | Random forest | SVM |
|:---:|:---|:---|:---|
| `1159.jpg` | Redbud | Canadian poplar ❌ | Redbud ✅ |
| `3549.jpg` | Tulip tree | Canadian poplar ❌ | Tulip tree ✅ |
| `1270.jpg` | Japanese maple | Castor aralia ❌ | Castor aralia ❌ |
| `1149.jpg` | Redbud | Redbud ✅ | Canadian poplar ❌ |
| `3558.jpg` | Tulip tree | Castor aralia ❌ | Tulip tree ✅ |
| `1156.jpg` | Redbud | Canadian poplar ❌ | Canadian poplar ❌ |
| `3307.jpg` | Trident maple | Tulip tree ❌ | Tulip tree ❌ |
| `3563.jpg` | Tulip tree | Tulip tree ✅ | Trident maple ❌ |

Three images are missed by both classifiers: `1270`, `1156` and `3307`. Every Redbud error was predicted as Canadian poplar, because both are broad with a pointed tip. Most of the other errors are between lobed species.

### 5.3 Results per species

| Species | RF precision | RF recall | RF F1 | SVM precision | SVM recall | SVM F1 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Bamboo | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Horse chestnut | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Redbud | 1.000 | 0.909 | 0.952 | 1.000 | 0.909 | 0.952 |
| Japanese maple | 1.000 | 0.941 | 0.970 | 1.000 | 0.941 | 0.970 |
| Castor aralia | 0.882 | 1.000 | 0.938 | 0.938 | 1.000 | 0.968 |
| Deodar | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Ginkgo | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Trident maple | 1.000 | 0.938 | 0.968 | 0.938 | 0.938 | 0.938 |
| Canadian poplar | 0.864 | 1.000 | 0.927 | 0.905 | 1.000 | 0.950 |
| Tulip tree | 0.933 | 0.875 | 0.903 | 0.938 | 0.938 | 0.938 |

### 5.4 Random forest feature importance

| Rank | Feature | Importance |
|:---:|:---|:---:|
| 1 | `area_ratio` | 0.191 |
| 2 | `hu1` | 0.180 |
| 3 | `eccentricity` | 0.155 |
| 4 | `hu2` | 0.146 |
| 5 | `hu3` | 0.103 |
| 6 | `hu4` | 0.069 |
| 7 | `hu6` | 0.066 |
| 8 | `hu5` | 0.046 |
| 9 | `hu7` | 0.044 |

![Feature importance](results/feature_importance.png)

Lobes (`area_ratio`) separate the species most, followed by elongation (`hu1` and `eccentricity`).

### 5.5 Invariance check

| Transform applied to the test leaves | Mean feature change | RF accuracy | SVM accuracy |
|:---|:---:|:---:|:---:|
| Original | 0.00% | 96.74% | 97.28% |
| Rotate 30° | 0.29% | 96.74% | 97.28% |
| Rotate 90° | 0.12% | 97.28% | 97.28% |
| Rotate 145° | 0.18% | 96.74% | 97.28% |
| Scale ×0.5 | 1.23% | 96.74% | 97.28% |
| Scale ×1.5 | 0.29% | 96.74% | 97.28% |
| Rotate 30° + scale ×0.5 | 1.51% | 97.28% | 97.28% |

![The same leaf after each transform](results/invariance_example.png)

Accuracy did not drop after any transform, and the largest mean feature change was 1.51%. The small change appears because rotating and resizing recompute the pixels along the leaf edge.

<a id="en-limits"></a>

## 6. Limitations

1. **The ten species have distinct shapes.** On all 32 species, accuracy falls to 77.52 ± 1.30% (random forest) and 73.46 ± 1.44% (SVM), because shape alone cannot separate similar leaves.
2. **The background is clean.** The method was not tested on field photos, where Otsu is expected to fail on a complex background.
3. **The program was trained on 10 species only.** It cannot recognize a leaf from another species and wrongly assigns it to the closest of the ten. Example: it classified a peach leaf as horse chestnut.

**Next step:** add texture features (LBP) that describe the veins to the nine shape features, and measure the effect on all 32 species.

---

<a id="files"></a>

# الملفات / Files

```
COM404-CV013-Hanan-Kamil
├── leaf_project.py          main program: download → features → training → results
├── predict.py               identify one leaf image
├── extra_all_species.py     extra experiment on all 32 species
├── requirements.txt         required Python packages
├── report.pdf               two-page report (Arabic)
├── README.md
└── results/
    ├── results.txt                              all numbers in one file
    ├── all_32_species.txt                       accuracy on 32 species
    ├── confusion_random_forest.png              confusion matrix
    ├── confusion_svm.png                        confusion matrix
    ├── report_figure.png                       combined figure used in the report
    ├── feature_importance.png                   random forest feature importance
    ├── species_overview.png                     one leaf per species + mask
    ├── segmentation_example.png                 segmentation stages
    ├── invariance_example.png                   one leaf after each transform
    ├── invariance_accuracy.csv                  accuracy after each transform
    ├── invariance_features_change_percent.csv   change of every feature
    ├── per_species_random_forest.csv            precision, recall, F1
    ├── per_species_svm.csv                      precision, recall, F1
    └── test_predictions.csv                     prediction for every test image
```

<a id="sources"></a>

# المصادر والذكاء الاصطناعي / Sources and AI use

<div dir="rtl">

**استخدام الذكاء الاصطناعي:** استُخدم Claude (Anthropic) في كتابة الكود والتقرير وهذا الملف ومراجعتها.

</div>

**AI use:** Claude (Anthropic) was used to write and review the code, the report and this file.

**Data:** S. G. Wu, F. S. Bao, E. Y. Xu, Y.-X. Wang, Y.-F. Chang and Q.-L. Xiang, "A Leaf Recognition Algorithm for Plant Classification Using Probabilistic Neural Network," *IEEE ISSPIT*, 2007. https://flavia.sourceforge.net/

**Hu invariants:** M.-K. Hu, "Visual Pattern Recognition by Moment Invariants," *IRE Transactions on Information Theory*, 1962.

**Libraries:** OpenCV, scikit-learn, NumPy, Matplotlib, joblib.
