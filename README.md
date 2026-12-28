USED CAR PRICE PREDICTION USING STACKING REGRESSOR
==================================================

PROBLEM STATEMENT
-----------------
The used car market is highly fragmented, and resale prices fluctuate based on
non-linear relationships between vehicle age, odometer usage, engine capacity,
power output, fuel type, transmission, and brand equity. Because individual
sellers and dealerships lack a standardized valuation benchmark, this project
frames resale pricing (selling_price) as a supervised continuous regression
problem.

The objective is to build a two-level Stacking Regressor ensemble that blends
bagging (Random Forest) and boosting (Gradient Boosting, XGBoost) base learners
with a regularized Level-1 meta-regressor (Ridge Regression) to reduce both
variance and bias and produce reliable, data-driven resale price estimates.


WHAT WAS DONE
-------------
1. Data Audit & Exploratory Data Analysis (Notebook 01)
   - Audited cardekho_imputated (1).csv: 15,411 rows x 14 columns, zero null
     values, 167 duplicate rows (excluding Unnamed: 0), 32 brands, 120 models.
   - Identified 2 invalid rows with seats == 0 (Honda City, Nissan Kicks) and
     12 rows with km_driven > 500,000 km.
   - Measured target skewness: raw selling_price = 10.05 (min INR 40,000,
     median INR 5,56,000, mean INR 7,74,971, max INR 3.95 Cr); after log1p
     transformation, skewness drops to 0.57.
   - Visualized price distribution, depreciation curve vs. vehicle_age,
     max_power vs. selling_price, top 12 brand equity premiums (n >= 15),
     fuel-type medians, and the Pearson correlation matrix.
   - Key verified findings: max_power (r = +0.75) and engine (r = +0.59) have
     the strongest positive linear association with selling_price; Automatic
     listings carry a median price of INR 10.57 L vs. INR 5.00 L for Manual.

2. Preprocessing & Feature Engineering (Notebook 01 & Notebook 02)
   - Dropped exported index column (Unnamed: 0), removed 167 duplicate rows
     (leaving 15,244 unique listings: 12,195 train / 3,049 test at 80/20).
   - Replaced invalid seats == 0 entries with the mode (5 seats).
   - Included a reusable numeric unit parser (cc, bhp, kmpl) for raw inputs,
     even though cardekho_imputated (1).csv is already numeric.
   - Built a leakage-free ColumnTransformer:
       * StandardScaler for numeric features
       * OneHotEncoder for seller_type, fuel_type, transmission_type
       * 5-fold TargetEncoder for high-cardinality brand and model
   - Dropped redundant car_name in favor of decomposed brand and model fields.

3. Ensemble Modeling, Explainability & Inference (Notebook 02)
   - Configured Level-0 base learners:
       * RandomForestRegressor (parallel bagging)
       * GradientBoostingRegressor (sequential boosting)
       * XGBRegressor (regularized boosting)
   - Combined Level-0 out-of-fold (5-fold CV) predictions using a Level-1
     Ridge Regression meta-estimator trained on log1p(selling_price).
   - Added evaluation code for RMSE, MAE, and R^2 on the INR scale via expm1.
   - Added Random Forest Gini feature-importance extraction for explainability.
   - Wrapped preprocessing and prediction into predict_car_price(raw_car) and
     persisted the full pipeline with joblib.


DATASET FEATURES
----------------
- car_name          : Full vehicle name (brand + model); dropped in modeling
- brand             : Manufacturer / brand name (32 unique)
- model             : Specific vehicle model (120 unique)
- vehicle_age       : Age of the car in years
- km_driven         : Total odometer distance driven (present in uploaded CSV)
- seller_type       : Dealer, Individual, or Trustmark Dealer
- fuel_type         : Petrol, Diesel, CNG, LPG, or Electric
- transmission_type : Manual or Automatic
- mileage           : Fuel efficiency (km/l)
- engine            : Engine displacement (cc)
- max_power         : Maximum power output (BHP)
- seats             : Seating capacity
- selling_price     : Target resale price (INR)


WHAT IS NEEDED (REQUIREMENTS & TECH STACK)
------------------------------------------
- Python 3.10+
- Data & Visualization : pandas, numpy, matplotlib, seaborn
- Machine Learning     : scikit-learn, xgboost, joblib
- Environment          : Jupyter Notebook or Google Colab

Install dependencies:
  pip install pandas numpy matplotlib seaborn scikit-learn xgboost joblib


REPOSITORY STRUCTURE
--------------------
used-car-price-stacking-regressor/
  data/
    cardekho_imputated (1).csv
  notebooks/
    01_Used_Car_EDA_and_Preprocessing.ipynb
    02_Stacking_Regressor_Modeling_and_Inference.ipynb
  docs/
    01_Used_Car_EDA_and_Preprocessing.pdf
    02_Stacking_Regressor_Modeling_and_Inference.pdf
  artifacts/
    used_car_stacking_pipeline.joblib   (created after running Notebook 02)
  README.md


HOW TO RUN
----------
1. Place cardekho_imputated (1).csv in the working directory (or data/).
2. Run Notebook 01 to reproduce EDA charts and generate cardekho_cleaned.csv.
3. Run Notebook 02 to train the Stacking Regressor, record live RMSE / MAE / R^2
   metrics, inspect feature importances, test sample car predictions, and save
   the serialized joblib pipeline.
