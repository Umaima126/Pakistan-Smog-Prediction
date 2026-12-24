# pakistan-smog-prediction
Next-day smog prediction for 10 Pakistani cities using Apache Spark
# Next-Day Smog Prediction for 10 Pakistani Cities

Predicts whether next-day average PM2.5 will reach 55.5 µg/m³, using Apache Spark.

** 10 Pearls Internship project.** Team: Umaima, Sonia Madad, Hajar Razzaque Bhatti, Nimra Jabbar

**My contribution:** preprocessing, feature engineering, modelling, evaluation and Tableau dashboards

## Data
Hourly air quality and weather data from Open-Meteo (CAMS and ERA5), 2022–2026.

## Results (balanced accuracy, test year)
- Random Forest: 0.897
- Logistic Regression: 0.886
- Persistence baseline: 0.860

## Files
- `run_all.py`: full pipeline
- `dashboard/`: Tableau workbook and its data

## Limitations
Air quality values are modelled estimates, not ground sensor readings.