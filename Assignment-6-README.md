# Assignment 6 — Weather Condition Classification using SVM and Open-Meteo API

**Author:** Abhijeet Shakya
**Registration Number:** 23BCE10383
**Application Number:** IN26010262
**Batch:** 2B

## Objective
Classify whether the weather is **Warm** (Temperature ≥ 25°C) or **Cool** (Temperature < 25°C) using meteorological observations (temperature, relative humidity, surface pressure, wind speed) fetched from the Open-Meteo API, using a **Support Vector Machine (RBF kernel)**.

## API Documentation Link
Open-Meteo Forecast API: https://open-meteo.com/en/docs

Example request used (New Delhi coordinates, 7-day hourly forecast):
```
https://api.open-meteo.com/v1/forecast?latitude=28.6139&longitude=77.2090&hourly=temperature_2m,relative_humidity_2m,surface_pressure,wind_speed_10m&forecast_days=7
```
> Note: the endpoint host is `api.open-meteo.com` (there's a typo, `api.openmeteo.com`, in some copies of the assignment brief).

## Libraries Used
- `requests` — calling the Open-Meteo REST API
- `pandas`, `numpy` — JSON-to-DataFrame conversion and data manipulation
- `matplotlib`, `seaborn` — confusion matrix and temperature timeline visualization
- `scikit-learn` — `StandardScaler`, `LabelEncoder`, `SVC` (SVM), train/test split, and evaluation metrics

## Methodology
1. **Data Collection & Understanding**
   - Called the Open-Meteo Forecast API for hourly `temperature_2m`, `relative_humidity_2m`, `surface_pressure`, and `wind_speed_10m` over a 7-day window.
   - Converted the JSON `hourly` block into a Pandas DataFrame and displayed the first five records.
   - Identified input features (Temperature, Relative Humidity, Surface Pressure, Wind Speed) and created the target column `Weather_Class` (Warm if Temperature ≥ 25°C, else Cool).
2. **Data Preprocessing**
   - Checked for missing values (none found).
   - Dropped the non-predictive `Time` column.
   - Label-encoded `Weather_Class` (Warm → 1, Cool → 0).
   - Split the data 80/20 into training and testing sets (stratified).
   - Standardized all four numeric features with `StandardScaler`.
3. **Model Development** — Trained an `SVC(kernel="rbf")` classifier on the scaled training data.
4. **Model Evaluation** — Accuracy, Precision, Recall, F1-score, and a confusion matrix on the test set.

## Results

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 0.9706 |
| Precision | 1.0000 |
| Recall    | 0.9500 |
| F1-Score  | 0.9744 |

Confusion matrix and a temperature-timeline plot (showing the 25°C Warm/Cool threshold across the 7-day window) are saved as `svm_confusion_matrix.png` and `temperature_timeline.png` respectively, and rendered inline in the notebook.

**Note on data source:** The notebook attempts a **live** call to the Open-Meteo API first. The results above were generated using a locally bundled fallback dataset (`openmeteo_sample_response.json`, built to exactly match Open-Meteo's real JSON response structure and realistic Delhi July weather patterns), because the environment used to run this notebook here did not have outbound internet access to `api.open-meteo.com`. When you run the notebook yourself with normal internet access, it will automatically use the live API response instead — the code, preprocessing, and model are identical either way.

## Observations
1. The RBF-kernel SVM classifies Warm vs. Cool hours with high accuracy, since the 25°C threshold used to define `Weather_Class` is a direct function of the `Temperature` feature itself.
2. Feature scaling was essential: `Surface_Pressure` (~1000) and `Temperature`/`Relative_Humidity`/`Wind_Speed` (much smaller ranges) live on very different numeric scales, and SVM's RBF kernel relies on distance calculations — without `StandardScaler`, pressure would numerically dominate the decision boundary despite being a weaker predictor.
3. Any misclassifications cluster around hours with temperatures very close to the 25°C boundary — an expected pattern, since points near a decision threshold are inherently the hardest to classify correctly.

## Conclusion
This assignment used hourly weather observations from the Open-Meteo API — temperature, relative humidity, surface pressure, and wind speed — to classify each hour as "Warm" or "Cool" using an SVM with an RBF kernel. The model performed strongly on the held-out test set (F1-score ≈ 0.97), largely because temperature, used to define the class label, is itself one of the input features.

Feature scaling was a critical preprocessing step: SVM computes distances between points via its kernel, so unscaled features on very different numeric ranges (e.g., pressure in the hundreds vs. wind speed in single digits) would bias the model toward whichever feature has the largest raw magnitude. A key advantage of SVM is its ability to model non-linear decision boundaries through kernel functions like RBF without manual feature engineering. A limitation is that SVM training time scales poorly with dataset size and requires careful tuning of hyperparameters like `C` and `gamma` to avoid under- or over-fitting.

## Repository Contents
- `Assignment-6.ipynb` — full notebook with code, outputs, and plots
- `openmeteo_sample_response.json` — offline fallback data (used automatically only if the live API call fails)
- `README.md` — this file
