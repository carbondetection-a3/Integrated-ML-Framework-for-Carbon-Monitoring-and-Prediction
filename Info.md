# CarbonGuardian AI — Integrated ML Framework for Carbon Monitoring and Prediction

> **Real-Time Monitoring, Intelligent Forecasting, and Evidence-Based Recommendations.**

**CarbonGuardian AI** is an end-to-end, five-section machine learning and geospatial decision-support framework designed to transform continuous satellite and meteorological observations into explainable forecasts, spatial hotspot maps, carbon-footprint calculations, digital-twin simulations, and prioritized emission-reduction actions.

> **LLM / Developer Quick Context Note:**  
> This repository implements a **deterministic, non-generative AI** architecture. It explicitly **does NOT use LLMs, RAG, or generative AI** anywhere in its runtime pipeline. All recommendations are produced by a rule-based Multi-Criteria Decision Analysis (MCDA) engine with weighted scoring.

---

## System Architecture

![CarbonGuardian AI Architecture Diagram](docs/architecture_diagram.png)

*(Place your exported architecture image at `docs/architecture_diagram.png` or update the relative path above to match your repository folder.)*

### Inter-Layer Data Flow Summary

| From | To | Data / Artifact Passed |
| :--- | :--- | :--- |
| **Saved Models** (Offline Training) | **Fetch & Load Step** (Live Inference) | Versioned XGBoost & MLP model files |
| **PostgreSQL + PostGIS** (Data Streaming) | **Fetch & Load Step** (Live Inference) | Recent and processed spatial observations |
| **Fetch & Load Step** (Live Inference) | **5 Parallel Analytical Modules** | Prepared model and region-specific dataset |
| **Forecast (XGBoost)** | **Digital Twin (MLP)** | Predicted CO₂ / pollutant trends |
| **Digital Twin (MLP)** ↔ **Explainability (SHAP)** | Bidirectional Exchange | Model behavior and feature attribution insights |
| **Live Inference Layer** | **Recommendation Engine** | Consolidated analysis results |
| **Final Recommendation** | **Output / Decision Support** | Ranked preventive, corrective, and monitoring actions |

---

## Detailed Layer Specification

### 1. Offline Training Layer (`Train once, retrain occasionally`)
- **Data Sources:** Historical **Sentinel-5P (TROPOMI)**, **Open-Meteo**, and **OCO-2** datasets.
- **Preprocessing:** Removes invalid records, handles missing values (imputation/interpolation), applies feature scaling (Min–Max normalisation or Z-score standardisation computed on training data and reused at inference), and performs a **chronological** train/validation/test split.
- **Training:** Fits an **XGBoost** regression model (for tabular forecasting) and a **Multi-Layer Perceptron (MLP)** (for digital-twin regional state modelling).
- **Artifacts:** Saves both models as **versioned files** (`OT-4`) for reproducibility and traceability.

### 2. Data Streaming Layer (`Real-Time Data Ingestion`)
- **Real-Time Sources:** Acquires live observations from Sentinel-5P (trace gases/aerosols, ~1-day revisit), OCO-2 (column-averaged CO₂ / `XCO2` along ground tracks), and Open-Meteo (temperature, humidity, wind speed/direction, pressure, cloud cover).
- **Apache Kafka:** Buffers raw observations into partitioned topics, decoupling producers from downstream consumers for fault tolerance.
- **Google Earth Engine (GEE):** Executes cloud-based geospatial processing, regional/temporal filtering, masking, and area aggregation.
- **Apache Spark:** Performs distributed cleaning, joining, alignment, and enrichment.
- **PostgreSQL + PostGIS:** Stores recent and processed observations with spatial geometries and indexes for fast regional queries.

### 3. Live Inference Layer (`Executed Per User Request`)
1. **User Input:** Accepts `City / Region` and `Query / Scenario`.
2. **Fetch Data & Load Model:** Queries PostGIS for recent regional data and loads the latest versioned model (with optional per-request adaptation on fetched data).
3. **Parallel Analytical Modules:**
   - **Forecast (`XGBoost`):** Predicts future CO₂ and pollutant trends.
   - **Hotspot Detection (`DBSCAN`):** Clusters dense spatial observations using great-circle (**haversine**) distance with parameters `ε` and `MinPts`; marks isolated points as noise.
   - **Carbon Footprint (`Formula / Credits`):** Activity-based calculation (`Gross = Σ Aᵢ × EFᵢ`, converted via `GWPⱼ` to `CO₂e`) minus applied carbon credits (`E_net = E − C`).
   - **Digital Twin (`MLP`):** Learned virtual representation of regional state consuming the XGBoost forecast.
   - **Explainability (`SHAP`):** Computes additive Shapley feature contributions (`f(x) = φ₀ + Σ φᵢ`) for both local explanations and global mean `|SHAP|` importance.

### 4. Recommendation Engine (`Rule-Based Approach`)
- **Intervention Knowledge Base:** Curated store of best practices and mitigation strategies.
- **Rule-Based Filtering:** Removes candidate actions that violate feasibility, cost, or regulatory constraints and applies priority rules.
- **Scenario Evaluation:** Performs risk–benefit analysis under the user's scenario.
- **Optimization (`Weighted Scoring MCDA`):** Ranks candidate actions via `Score(a) = Σ wₖ · sₖ(a)` where `wₖ ≥ 0` and `Σ wₖ = 1`.
- **Final Recommendations:** Groups ranked actions into **Preventive / Mitigation**, **Corrective / Priority-Based**, and **Monitoring Actions**.

### 5. Output / Decision Support
- **Interactive GIS Dashboard:** Displays real-time maps, hotspot clusters, trend charts, and SHAP explanations.
- **PDF Report:** Generates downloadable reports containing analysis, forecasts, and ranked recommendations.
- **Alerts & Notifications:** Triggers threshold-based and dashboard alerts when monitored or predicted values cross configured thresholds.

---

## Mathematical Formulation & Evaluation Metrics

| Module | Formulation / Core Equation | Planned Evaluation Metrics |
| :--- | :--- | :--- |
| **XGBoost Forecast** | `ŷᵢ = Σₖ fₖ(xᵢ)` with regularised objective `Obj = Σ l(yᵢ, ŷᵢ) + Σ Ω(fₖ)` | `RMSE`, `MAE`, `R²` (chronological split) |
| **MLP Digital Twin** | `a⁽ˡ⁾ = σ(W⁽ˡ⁾a⁽ˡ⁻¹⁾ + b⁽ˡ⁾)` minimising `MSE` via back-propagation | `RMSE`, `MAE`, `R²` (held-out data) |
| **DBSCAN Hotspots** | `N_ε(p) = { q ∈ D : d_haversine(p, q) ≤ ε }`, core point if `\|N_ε(p)\| ≥ MinPts` | Silhouette coefficient `s(i)`, cluster/noise ratio |
| **Carbon Footprint** | `E = Σ (Aᵢ × EFᵢ)`, `CO₂e = Σ (mⱼ × GWPⱼ)`, `E_net = E − C` | Absolute / relative difference vs. manual checks |
| **SHAP Explainability** | `φᵢ = Σ [\|S\|!(\|F\|−\|S\|−1)!/\|F\|!] [f(S ∪ {i}) − f(S)]` | Additivity check, Mean `\|SHAP\|` ranking |
| **Weighted Scoring** | `Score(a) = Σ wₖ · sₖ(a)`, `Σ wₖ = 1` | Qualitative domain-expert review |
| **End-to-End System** | `Output = O ∘ Rec ∘ A ∘ U ∘ Q` | Latency (seconds per request) |

---

## Functional Requirements Reference Codes

| Layer | Requirement IDs | Summary |
| :--- | :--- | :--- |
| **Offline Training** | `OT-1` to `OT-4` | Load historical data → clean/scale/split → train XGBoost & MLP → save versioned files |
| **Data Streaming** | `DS-1` to `DS-5` | Acquire real-time data → Kafka → GEE → Spark → PostgreSQL + PostGIS |
| **Live Inference** | `LI-1` to `LI-9` | Validate input → query PostGIS → load/adapt model → run 5 modules → pass to Recommendation Engine |
| **Recommendation** | `RE-1` to `RE-5` | Maintain KB → filter by rules → evaluate scenarios → weighted scoring → group actions |
| **Output / Support** | `OD-1` to `OD-3` | Render GIS dashboard → generate PDF report → raise threshold-based alerts |

---

## Repository Structure

```text
CarbonGuardian-AI/
├── docs/
│   ├── architecture_diagram.png     # System architecture diagram
│   └── Final_Project_Report.pdf     # Complete academic report & SRS
├── offline_training/                # Data cleaning, scaling, XGBoost & MLP training scripts
├── streaming_pipeline/              # Kafka producers/consumers, GEE scripts, Spark jobs
├── database/                        # PostgreSQL + PostGIS schemas and spatial indexes
├── live_inference/                  # Forecast, DBSCAN hotspot, footprint, digital twin, SHAP
├── recommendation_engine/           # Intervention KB, rule filters, and weighted scoring MCDA
├── frontend_dashboard/              # Interactive GIS dashboard, PDF report builder, alerts
├── .gitignore
└── README.md
```

---

## Technology Stack

- **Data Sources:** Sentinel-5P (TROPOMI), OCO-2, Open-Meteo API
- **Streaming & Big Data:** Apache Kafka, Google Earth Engine (GEE), Apache Spark
- **Database:** PostgreSQL with PostGIS
- **ML & XAI:** Python, Pandas, NumPy, Scikit-learn, XGBoost, Keras (MLP), DBSCAN, SHAP
- **Decision Support:** Rule-Based Engine (MCDA / Weighted Scoring), GIS Dashboard, PDF Report Generator, Threshold Alerts

---

## Project Status & Academic Context

- **Status:** **Stage I Complete** (Problem definition, literature survey, SRS, architecture, mathematical design, feasibility assessment, and test plan). **Stage II** (Full implementation, integration testing, and quantitative evaluation) is scheduled for December 2026 – April 2027.
- **Authors:** Mansi Ballore (`42005`), Kanka Sutavane (`42060`), Himanshu Bhagare (`42007`), Om Pawar (`42046`)
- **Guide:** Prof. Mrs. J. M. Kanase
- **Department:** Computer Engineering, P.E.S. Modern College of Engineering, Pune – 411005 (Savitribai Phule Pune University, 2026–27)