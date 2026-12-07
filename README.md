# Integrated-ML-Framework-for-Carbon-Monitoring-and-Prediction
CarbonGuardian AI: End-to-end ML framework for real-time carbon monitoring, CO₂ forecasting &amp; explainable decision support using Sentinel-5P, OCO-2, Open-Meteo, Kafka, Spark, PostGIS, XGBoost, DBSCAN, MLP Digital Twins, SHAP &amp; rule-based MCDA.


# CarbonGuardian AI — Integrated ML Framework for Carbon Monitoring and Prediction

**Real-Time Monitoring, Intelligent Forecasting, and Evidence-Based Recommendations.**

CarbonGuardian AI is a modular, five-layer machine learning and geospatial decision-support framework designed to transform continuous satellite and meteorological observations into explainable forecasts and prioritized emission-reduction actions.

## Key Capabilities
- **Offline Model Training:** Preprocesses historical **OCO-2**, **Sentinel-5P (TROPOMI)**, and **Open-Meteo** datasets to train versioned **XGBoost** and **Multi-Layer Perceptron (MLP)** models.
- **Real-Time Geospatial Streaming:** Ingests live atmospheric and weather feeds via **Apache Kafka**, aggregates imagery in **Google Earth Engine (GEE)**, transforms streams with **Apache Spark**, and indexes spatial records in **PostgreSQL + PostGIS**.
- **Live Analytical Pipeline:** Executes per-request regional adaptation alongside five parallel analytical modules:
  1. **CO₂ & Pollutant Trend Forecasting** (XGBoost)
  2. **Spatial Hotspot Detection** (DBSCAN with Haversine distance)
  3. **Activity-Based Carbon Footprint & Credit Accounting**
  4. **Regional State Simulation** (MLP Digital Twin)
  5. **Model Explainability** (SHAP feature attribution)
- **Deterministic Rule-Based Recommendation Engine:** Filters interventions against domain constraints, evaluates risk–benefit trade-offs, and ranks preventive, corrective, and monitoring actions via Multi-Criteria Decision Analysis (weighted scoring)—with zero reliance on generative AI or LLMs.
- **Decision Support Outputs:** Interactive GIS dashboard, automated PDF analysis reports, and threshold-based alerts.



Architecture diagram:
<img width="1466" height="1600" alt="Arch diagram" src="https://github.com/user-attachments/assets/282ff4c5-136d-4739-b3e0-9151ba45f052" />

