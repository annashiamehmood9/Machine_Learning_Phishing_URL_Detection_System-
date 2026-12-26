Phishing URL Detection - project files (Unit 25 Machine Learning)

REQUIREMENTS
  Python 3.12 or newer (NumPy 2.5 needs 3.12; results were produced with Python 3.13)
  pip install pandas numpy scikit-learn matplotlib joblib pillow

DATASET (not included because of its 54 MB size)
  Download PhiUSIIL_Phishing_URL_Dataset.csv from
  https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
  (the same file is also on Kaggle: https://www.kaggle.com/datasets/ndarvind/phiusiil-phishing-url-dataset)
  and save it as  ../data/PhiUSIIL.csv  (a folder called data next to this project folder)

HOW TO RUN (from inside this folder)
  1. python activity1_algorithms.py          Activity 1B: KNN, SVM, Logistic Regression, Decision Tree, Linear Regression
  2. ITER=1 python activity2_phishing.py     Iteration 1 (full URL features)      - optional, about 2 minutes,
                                             saves outputs/iter1_phish_rf.joblib
  3. python activity2_phishing.py            Iteration 2 (final, host name only)  - about 2 minutes,
                                             saves outputs/phish_rf.joblib and the figures
  4. python predict_url.py                   checks the 12 built-in test URLs
     python predict_url.py "example.com"     checks any URL you type
     ITER=1 python predict_url.py            iteration 1 checker - needs step 2 first, because the
                                             iteration 1 model file is not included in the zip
     THRESHOLD=0.4 python predict_url.py     same check with a different decision threshold (default 0.5)
                                             (Windows: set THRESHOLD=0.4  then  python predict_url.py)
  5. python improvement_ngrams.py            second iteration n-gram experiment
     python check_collection_bias.py         collection bias check used in Section 8.3 (https://www. and paths)
  6. python make_screens.py                  rebuilds the log figures used in the report from the
                                             saved logs in outputs/ (works on Windows, macOS and Linux)
  On Windows use:  set ITER=1  then  python activity2_phishing.py

The saved final model outputs/phish_rf.joblib is included, so step 4 works straight away.

The two PyCharm screenshots in the report (Figures 15 and 16) are figures/pycharm_predict_1.png and figures/pycharm_predict_2.png.

The user feedback in Section 10.2 was collected with a Google Form built by feedback/create_feedback_form.gs
(paste it into script.google.com and run createFeedbackForm). The form summary screenshots are
figures/feedback_1_respondents.png to figures/feedback_5_q6_q8.png (Figures 22 to 26).
Screenshots of activity1_algorithms.py and activity2_phishing.py running in PyCharm on the student laptop
(Appendix D, Figures 27 to 31) are figures/pycharm_activity1_1.png to figures/pycharm_activity2_3.png.

SUPPLEMENTARY VERIFICATION (12–13 December 2026)
Report: Annashia_Unit25_Verified_Report.docx
Presentation: Annashia_Unit25_Verified_Presentation.pptx
Original saved model retained. Use Python 3.14.0 for the verified laptop environment;
install the exact recorded dependencies: python -m pip install -r requirements_verified.txt
From the project folder:
  python safe_predict.py --self-test
  python safe_predict.py "https://example.com"
  python explain_prediction.py --self-test
  python explain_prediction.py "https://example.com"
  python validate_ml.py
  python validate_ngrams.py
  python validate_grouped.py
  python validate_subgroups.py
The validation scripts need ../data/PhiUSIIL.csv; no websites are visited by the tests.
Raw terminal transcripts from the student laptop are included in the project root.
Cropped screenshots are in evidence/. The benchmark used 100 synthetic URLs.
The grouped experiment uses disjoint registered domains within historical data, not an
independent external dataset. The saved model is an advisory screening aid, not a safety guarantee.
The alternatives were not deployed. No additional peer review or external test was conducted.
Supplementary scripts and report edits were AI-assisted; student executed the documented runs.
