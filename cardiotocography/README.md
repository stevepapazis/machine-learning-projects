# Prediction of Maternal and Neonatal Clinical Variables from Cardiotocography Signals

This notebook investigates the predictive value of fetal Heart Rate Variability (HRV) features extracted from intrapartum cardiotocography (CTG) recordings. Using machine learning models, it evaluates whether these features can predict clinically relevant maternal and neonatal variables, including maternal age, birth weight, gestational age at delivery, and umbilical artery pH.

It was developed for the Biomedical Data Analysis graduate course in the Department of Computer Science at the University of Ioannina.

The analysis is based on the CTU-UHB Intrapartum Cardiotocography Database, compiled by the Czech Technical University (CTU) and University Hospital Brno, and distributed via **[PhysioNet](https://physionet.org/content/ctu-uhb-ctgdb/)**.

## Workflow

* **Signal preprocessing**
  * Load raw CTG recordings
  * Exclude cesarean deliveries, noisy or short signals and outliers
  * Select labor phases (Phase I and Phase II)
  * Detect and interpolate missing values using Akima splines
  * Convert fetal heart rate (FHR) signals to RR intervals

* **HRV feature extraction**
  * **Time-domain features**
    * Mean RR interval
    * SDNN
    * RMSSD
    * SDSD
    * pNN50
    * Mean heart rate
    * Heart rate standard deviation
  * **Wavelet-based features**
    * Haar Discrete Wavelet Transform (DWT) coefficients
    * Mean
    * Standard deviation
    * Energy
  * **Entropy features**
    * Sample Entropy
    * Shannon Entropy
    * Renyi Entropy
    * Bubble Entropy

* **Feature engineering**
  * Spearman correlation-based feature selection
  * Principal Component Analysis (PCA)

* **Model selection**
  * Train/test split
  * Cross-validation
  * Hyperparameter tuning
  * Models:
    * Logistic Regression
    * Support Vector Machine (SVM)
    * Multi-Layer Perceptron (MLP)
    * Random Forest
    * K-Nearest Neighbors (KNN)

* **Classification targets**
  * Maternal age
  * Birth weight
  * Gestational age
  * Umbilical artery pH

* **Performance evaluation**
  * Precision
  * Recall
  * f1-score
