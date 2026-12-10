# Career content: CreditIQ

Personal, independent project. Not work experience and not part of the SDAIA training programme.
Replace `<LIVE_DEMO_URL>` after deploying.

## CV (English)

**CreditIQ: Credit Risk Analytics**, personal project · Python, SQL, XGBoost, SHAP, Streamlit
- Built a probability-of-default model on 29,965 credit card accounts (UCI). XGBoost reached test ROC-AUC 0.779 and
  PR-AUC 0.564, against 0.752 / 0.517 for logistic regression and 0.221 PR-AUC for the baseline.
- Designed a SQLite star schema (2 fact, 4 dimension tables) with views and window-function analyses
  (roll rates, deciles), plus integrity checks enforced by automated tests.
- Excluded sex, marital status and age from the model at a cost of under 0.001 ROC-AUC, and audited group-level
  error rates; predicted and observed default rates agree within about one point across four risk tiers.
- Shipped a bilingual (Arabic/English) Streamlit dashboard with per-applicant SHAP explanations; 36 tests and CI.

## السيرة الذاتية (عربي)

**CreditIQ: تحليل مخاطر الائتمان**، مشروع شخصي · Python، SQL، XGBoost، SHAP، Streamlit
- بناء نموذج لاحتمالية التعثر على 29,965 حساب بطاقة ائتمانية (UCI). حقق XGBoost على مجموعة الاختبار ROC-AUC
  بقيمة 0.779 وPR-AUC بقيمة 0.564، مقابل 0.752 و0.517 للانحدار اللوجستي، و0.221 (PR-AUC) للنموذج الأساسي.
- تصميم قاعدة بيانات SQLite بنموذج النجمة (جدولا حقائق وأربعة أبعاد) مع Views وتحليلات بـ Window Functions
  (معدلات انتقال التأخر، الشرائح العشرية)، وفحوص سلامة تتحقق منها اختبارات آلية.
- استبعاد الجنس والحالة الاجتماعية والعمر من النموذج بتكلفة أقل من 0.001 في ROC-AUC، ومراجعة معدلات الخطأ
  لكل فئة. يتطابق المعدل المتوقع مع الفعلي بفارق نقطة تقريبًا في مستويات المخاطر الأربعة.
- لوحة معلومات Streamlit ثنائية اللغة مع تفسير SHAP لكل عميل، و36 اختبارًا آليًا وCI.

## LinkedIn: Projects section (English)

**Title:** CreditIQ: Credit Risk Analytics
**Description:**
Which credit card holders will miss next month's payment, and can a model say so fairly and with calibrated
probabilities? Using the UCI dataset of 30,000 Taiwanese accounts, I built the full workflow: data validation,
a SQL star schema, statistical testing, and a comparison of logistic regression, random forest and XGBoost tuned
with cross-validation.

The selected XGBoost model reaches ROC-AUC 0.779 and PR-AUC 0.564 on a held-out test set. Its probabilities are
calibrated: in the highest risk tier it predicts 68.0% default and 67.2% is observed. Sex, marital status and
age are excluded at almost no cost in accuracy, and group error rates are reported. A bilingual Streamlit app
explains each estimate with SHAP.

Skills: Python · SQL · Machine Learning · XGBoost · SHAP · Statistical Analysis · Streamlit · Data Modeling
Links: https://github.com/AAhmed339/CreditIQ-Risk-Analytics · <LIVE_DEMO_URL>

## LinkedIn: المشاريع (عربي)

**العنوان:** CreditIQ: تحليل مخاطر الائتمان
**الوصف:**
ما احتمال تعثر حامل البطاقة في سداد الشهر القادم؟ وهل يمكن تقديره بعدالة وباحتمالات معايرة؟
على بيانات UCI لـ 30,000 حساب، بنيت المسار كاملًا:
- التحقق من البيانات.
- قاعدة SQL بنموذج النجمة.
- اختبارات إحصائية.
- مقارنة ثلاث خوارزميات مع ضبط بالتحقق المتقاطع.

حقق النموذج المختار ROC-AUC بقيمة 0.779 على بيانات اختبار مستقلة، مع احتمالات معايرة. استُبعدت الخصائص الحساسة دون خسارة تُذكر في الدقة. يفسر تطبيق Streamlit ثنائي اللغة كل تقدير باستخدام SHAP.

## LinkedIn Featured

Post text (EN): "New project: CreditIQ. A credit default model that explains each estimate and leaves sex, marital
status and age out at almost no cost in accuracy (ROC-AUC 0.7798 → 0.7791). Code, SQL, statistics and a
bilingual dashboard: <GitHub link>"

## LinkedIn Skills to add

Machine Learning · XGBoost · Scikit-learn · SHAP · Credit Risk Modeling · SQL · Data Modeling · Statistical
Hypothesis Testing · Streamlit · Power BI (DAX, Power Query) · Model Fairness

## Portfolio website card

**CreditIQ: Credit Risk Analytics.** A probability-of-default model, SQL star schema and bilingual dashboard
for 29,965 credit card accounts. Test ROC-AUC 0.779, calibrated risk tiers and a fairness review.
Python · SQL · XGBoost · SHAP · Streamlit · [Code](https://github.com/AAhmed339/CreditIQ-Risk-Analytics) · [Demo](<LIVE_DEMO_URL>)

## GitHub profile README line

- **[CreditIQ](https://github.com/AAhmed339/CreditIQ-Risk-Analytics)**: credit default risk modelling with SQL,
  XGBoost, SHAP and a fairness review (ROC-AUC 0.779 on held-out data).
