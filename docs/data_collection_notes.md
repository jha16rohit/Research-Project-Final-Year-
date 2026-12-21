We collected two datasets. The heart data came from four hospitals, and FLamby was only the toolkit that pointed us to it. The second is the CDC diabetes data. We cleaned the heart data into the 10 features and the 740 patients FLamby uses. For CDC we made 10 pretend hospitals of 1,000 patients each.

Each patient got one of four roles:

Training: each hospital trains its own local model on these patients.
Reference: a small set the server keeps to judge whether a hospital's update looks trustworthy.
Calibration: used later to tune the fix.
Test: locked away and used only for the final scores.


E1 results (mean over 5 seeds, plus/minus standard deviation):
            worst_site_f1        mean_f1        worst_site_auc        pooled_auc
                     mean    std    mean    std           mean    std       mean    std
method
centralized         0.678  0.012   0.828  0.005          0.642  0.031      0.871  0.002
fedavg              0.667  0.022   0.815  0.012          0.602  0.056      0.849  0.011
local_only          0.698  0.022   0.833  0.007          0.658  0.056      0.871  0.006

Per-site F1 (mean over seeds):
site         cleveland  hungary  switzerland     va
method
centralized      0.816    0.678        0.968  0.849
fedavg           0.816    0.667        0.930  0.847
local_only       0.794    0.698        0.968  0.871



===== kappa = 100  ->  cdc_kappa100_ready.csv =====
        patients  diabetic_rate
client
0           1000          0.143
1           1000          0.172
2           1000          0.127
3           1000          0.140
4           1000          0.132
5           1000          0.131
6           1000          0.178
7           1000          0.118
8           1000          0.118
9           1000          0.122
Patients per role: {'protected': 7000, 'test': 2000, 'calibration': 500, 'reference_pool': 500}
Reference sets: {'R1_balanced': 100, 'R2_proportional': 100, 'R3_skewed': 95}
Any missing values? False

===== kappa = 10  ->  cdc_kappa10_ready.csv =====
        patients  diabetic_rate
client
0           1000          0.136
1           1000          0.277
2           1000          0.098
3           1000          0.140
4           1000          0.111
5           1000          0.106
6           1000          0.312
7           1000          0.056
8           1000          0.073
9           1000          0.072
Patients per role: {'protected': 7000, 'test': 2000, 'calibration': 500, 'reference_pool': 500}
Reference sets: {'R1_balanced': 100, 'R2_proportional': 100, 'R3_skewed': 95}



Model inputs: 15 ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'sex', 'fbs', 'exang', 'cp_1', 'cp_2', 'cp_3', 'cp_4', 'restecg_0', 'restecg_1', 'restecg_2']
Mean of scaled numeric columns on training data (should be ~0):
age         0.0
trestbps   -0.0
chol       -0.0
thalach    -0.0
oldpeak    -0.0





Rows per site and split:
split        calibration  protected  reference_pool  test  All
site
cleveland             20        139              40   104  303
hungary               18        120              34    89  261
switzerland            3         21               6    16   46
va                     8         60              17    45  130
All                   49        340              97   254  740

Positives per site and split:
split        calibration  protected  reference_pool  test  All
site
cleveland              9         64              18    48  139
hungary                7         45              13    33   98
switzerland            3         21               6    15   45
va                     6         47              13    35  101
All                   25        177              50   131  383

Reference conditions (records drawn):
R1_balanced        24
R2_proportional    24
R3_skewed          24

All size checks passed.



cleveland    rule A (10 features):  303  pos=139 | rule B (9 features, no chol):  303  pos=139
hungary      rule A (10 features):  261  pos= 98 | rule B (9 features, no chol):  284  pos=103
switzerland  rule A (10 features):   46  pos= 45 | rule B (9 features, no chol):   46  pos= 45
va           rule A (10 features):  130  pos=101 | rule B (9 features, no chol):  134  pos=105



== Files under C:\Users\LENOVO\Desktop\FINAL YEAR\raw ==
  cdc\cdc_diabetes_10k.csv                                     455.6 KB
  cdc\cdc_diabetes_full.csv                                  11552.7 KB
  heart\license_agreement_fed_heart_disease                      0.0 KB
  heart\processed.cleveland.data                                18.0 KB
  heart\processed.hungarian.data                                10.0 KB
  heart\processed.switzerland.data                               4.0 KB
  heart\processed.va.data                                        6.6 KB
  heart_disease\ask-detrano                                      0.6 KB
  heart_disease\bak                                              6.6 KB
  heart_disease\cleve.mod                                       23.4 KB
  heart_disease\cleveland.data                                  59.2 KB
  heart_disease\costs\heart-disease.cost                         0.2 KB
  heart_disease\costs\heart-disease.delay                        0.2 KB
  heart_disease\costs\heart-disease.expense                      0.3 KB
  heart_disease\costs\heart-disease.group                        0.1 KB
  heart_disease\costs\heart-disease.README                       2.5 KB
  heart_disease\costs\Index                                      0.2 KB
  heart_disease\heart-disease.names                              9.8 KB
  heart_disease\heart_all_sites.csv                             59.6 KB
  heart_disease\hungarian.data                                  60.7 KB
  heart_disease\Index                                            0.6 KB
  heart_disease\long-beach-va.data                              39.0 KB
  heart_disease\new.data                                       380.6 KB
  heart_disease\processed.cleveland.data                        18.0 KB
  heart_disease\processed.hungarian.data                        10.0 KB
  heart_disease\processed.switzerland.data                       4.0 KB
  heart_disease\processed.va.data                                6.6 KB
  heart_disease\reprocessed.hungarian.data                      10.8 KB
  heart_disease\switzerland.data                                24.1 KB
  heart_disease\WARNING                                          0.4 KB

== Heart disease (4 hospitals) ==

  [cleveland] raw=303  complete rows=297  positives(target>0)=139
   missing per column: {'ca': 4, 'thal': 2}
   chol == 0 rows: 0 | trestbps == 0 rows: 0
  PASS  cleveland: raw rows 303 (expected 303)
  PASS  cleveland: 14 attribute columns present

  [hungary] raw=294  complete rows=1  positives(target>0)=106
   missing per column: {'trestbps': 1, 'chol': 23, 'fbs': 8, 'restecg': 1, 'thalach': 1, 'exang': 1, 'slope': 190, 'ca': 291, 'thal': 266}
   chol == 0 rows: 0 | trestbps == 0 rows: 0
  PASS  hungary: raw rows 294 (expected 294)
  PASS  hungary: 14 attribute columns present

  [switzerland] raw=123  complete rows=0  positives(target>0)=115
   missing per column: {'trestbps': 2, 'fbs': 75, 'restecg': 1, 'thalach': 1, 'exang': 1, 'oldpeak': 6, 'slope': 17, 'ca': 118, 'thal': 52}
   chol == 0 rows: 123 | trestbps == 0 rows: 0
  PASS  switzerland: raw rows 123 (expected 123)
  PASS  switzerland: 14 attribute columns present

  [va] raw=200  complete rows=1  positives(target>0)=149
   missing per column: {'trestbps': 56, 'chol': 7, 'fbs': 7, 'thalach': 53, 'exang': 53, 'oldpeak': 56, 'slope': 102, 'ca': 198, 'thal': 166}
   chol == 0 rows: 49 | trestbps == 0 rows: 1
  PASS  va: raw rows 200 (expected 200)
  PASS  va: 14 attribute columns present
  PASS  heart total raw rows 920 (expected 920)

  Complete rows per site (candidate counts for the split manifest):
site
cleveland    297
hungary        1
va             1

  Combined csv in raw/heart_disease: ['heart_all_sites.csv']

== CDC Diabetes Health Indicators ==
  PASS  full shape (253680, 22) (expected (253680, 22))
  PASS  all 22 expected columns present
  PASS  no missing values
  positives: 35346  rate: 0.139  (expected about 0.139)
  PASS  10k subset has 10000 rows
  PASS  10k subset columns match full file
  10k subset positive rate: 0.138

== Summary ==
All checks passed.