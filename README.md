# AI-SIEM — Artificial Intelligence Security Information and Event Management System

A full-stack security analytics platform that uses **dual-machine learning pipelines** (Random Forest + Deep Neural Network) to detect network intrusions in real time. Built with Flask, React/Vite, MongoDB, and trained on the KDD Cup 1999 network intrusion dataset.

---

## Table of Contents

1. [Overview](#overview)
2. [Problem Statement](#problem-statement)
3. [Key Features](#key-features)
4. [System Architecture](#system-architecture)
5. [Complete Event Processing Workflow](#complete-event-processing-workflow)
6. [Technology Stack](#technology-stack)
7. [Repository Structure](#repository-structure)
8. [Dataset Description](#dataset-description)
9. [Machine Learning Pipeline](#machine-learning-pipeline)
10. [Deep Learning Pipeline](#deep-learning-pipeline)
11. [ML vs DL Comparison](#ml-vs-dl-comparison)
12. [Backend Architecture](#backend-architecture)
13. [Frontend Architecture](#frontend-architecture)
14. [API Reference](#api-reference)
15. [Deployment Architecture](#deployment-architecture)
16. [Local Installation](#local-installation)
17. [Environment Variables](#environment-variables)
18. [Running the Application](#running-the-application)
19. [Model Training](#model-training)
20. [Testing](#testing)
21. [Performance Metrics](#performance-metrics)
22. [Limitations](#limitations)
23. [Troubleshooting](#troubleshooting)
24. [Academic Project Information](#academic-project-information)
25. [Contributors](#contributors)

---

## Overview

Traditional SIEM (Security Information and Event Management) systems rely on static rule-based detection that struggles with novel attack patterns. AI-SIEM implements a **dual-model ensemble approach** that combines:

- **Random Forest (ML)**: Primary classifier for known attack types
- **Deep Neural Network (DL)**: Supplementary detector for pattern recognition
- **Isolation Forest**: Anomaly signal for outlier detection

The system ingests network traffic features, performs real-time inference, stores results in MongoDB, and provides a live dashboard with threat visualization, attack chain detection, and ML/DL comparison metrics.

---

## Problem Statement

Modern网络安全 faces three critical challenges:

1. **Volume**: Thousands of network events per second overwhelm traditional rule-based systems
2. **Novelty**: Zero-day attacks evade signature-based detection
3. **Complexity**: Multi-stage attacks (probing → exploitation → lateral movement) require pattern recognition across time

AI-SIEM addresses these challenges by:
- Automating threat classification using trained ML/DL models
- Detecting anomalies regardless of known attack signatures
- Identifying coordinated multi-step attack patterns using temporal analysis

---

## Key Features

| Feature | Description |
|---------|-------------|
| **Real-time Inference** | Processes events every 1–2 seconds with sub-second response times |
| **Dual Model Pipeline** | Random Forest (authoritative) + DNN (informational) + Isolation Forest (anomaly signal) |
| **22 Attack Types** | Detects neptune, smurf, ipsweep, satan, nmap, portsweep, back, teardrop, and 14 more |
| **Attack Chain Detection** | Identifies coordinated multi-step attacks (e.g., portsweep → neptune) |
| **Severity Scoring** | CRITICAL/HIGH/MEDIUM/LOW based on confidence and frequency |
| **Live Dashboard** | Real-time logs, anomaly trends, attack distribution, alerts |
| **Dark/Light Theme** | User preference persists in session |
| **Test Mode** | Automatic database isolation using `TEST_MODE=true` |

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                              Browser                                    │
│                    React + Vite (Frontend)                              │
│  ┌──────────────┬──────────────┬──────────────┬────────────────────┐  │
│  │   Dashboard  │  Logs Table  │   Charts     │  Alert Interface   │  │
│  │  (Live Poll) │              │ (Recharts)   │   (Real-time)      │  │
│  └──────┬───────┴──────┬───────┴──────┬───────┴────────┬───────────┘  │
│         │              │              │                 │                │
│         │ HTTP GET/POST│              │ HTTP GET        │ HTTP DELETE  │
│         └──────────────┴──────────────┴─────────────────┴────────────────┘
│                                │                                         │
│                                ▼                                         │
┌─────────────────────────────────────────────────────────────────────────┐
│                         Flask Backend (Gunicorn)                        │
│  ┌──────────────┬──────────────┬──────────────┬────────────────────┐  │
│  │   /predict   │   /logs      │   /alerts    │  /attack-chains    │  │
│  │   POST       │   GET        │   GET        │     GET            │  │
│  └──────┬───────┴──────┬───────┴──────┬───────┴────────┬───────────┘  │
│         │              │              │                 │                │
│         ▼              ▼              ▼                 ▼                │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │                    Services Layer                                │  │
│  │  ┌──────────────┐  ┌──────────────┐  ┌────────────────────────┐ │  │
│  │  │ ML Service   │  │ DNN Service  │  │  Intelligence (Alerts) │ │  │
│  │  │ RandomForest │  │   DNN Model  │  │  Attack Chains       │ │  │
│  │  │ IsolationForest││              │  │  Severity Scoring    │ │  │
│  │  └──────┬───────┘  └──────┬───────┘  └─────────┬─────────────┘ │  │
│  │         │                 │                    │                 │  │
│  └─────────┴─────────────────┴────────────────────┴─────────────────┘  │
│                                │                                         │
│                                ▼                                         │
│                    ┌───────────────────────┐                            │
│                    │    MongoDB Atlas      │                            │
│                    │  ┌─────────────────┐  │                            │
│                    │  │  logs           │  │                            │
│                    │  │  alerts         │  │                            │
│                    │  │  attack_chains  │  │                            │
│                    │  └─────────────────┘  │                            │
│                    └───────────────────────┘                            │
└─────────────────────────────────────────────────────────────────────────┘
                                ▲
                                │
                    ┌───────────┴──────────────┐
                    │  Log Generator (scripts/ │
                    │  log_generator.py)       │
                    │  • Simulates traffic     │
                    │  • Sends to /predict     │
                    │  • 75% normal / 25% attacks │
                    └──────────────────────────┘
```

---

## Complete Event Processing Workflow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         Event Processing Pipeline                           │
└─────────────────────────────────────────────────────────────────────────────┘

1.  [Log Generator] → Generates synthetic network traffic features
    │
    │  ┌───────────────────────────────────────────────────────────────┐
    │  │  • test_known_only.csv (22 attack types)                      │
    │  │  • 75% normal, 25% attacks                                    │
    │  │  • 10% chance of burst (8 consecutive attacks)                │
    │  └───────────────────────────────────────────────────────────────┘
    │
    ▼
2.  [POST /predict] → REST API endpoint
    │
    │  ┌───────────────────────────────────────────────────────────────┐
    │  │  Request Body: {"features": [41 numeric/categorical values]}  │
    │  └───────────────────────────────────────────────────────────────┘
    │
    ▼
3.  [Preprocessing] → Feature transformation
    │
    │  ┌───────────────────────────────────────────────────────────────┐
    │  │  • OrdinalEncoder: protocol_type, service, flag               │
    │  │  • StandardScaler: 38 numeric features                        │
    │  │  • Output: normalized (41,) array                             │
    │  └───────────────────────────────────────────────────────────────┘
    │
    ▼
4.  [ML Inference] → Random Forest + Isolation Forest
    │
    │  ┌───────────────────────────────────────────────────────────────┐
    │  │  RandomForestClassifier:                                       │
    │  │    • Input: normalized (41,) array                            │
    │  │    • Output: attack_type (22 classes), confidence (0–1)       │
    │  │                                                                 │
    │  │  IsolationForest:                                              │
    │  │    • Input: normalized (41,) array                            │
    │  │    • Output: -1 (anomaly) or 1 (inlier)                       │
    │  └───────────────────────────────────────────────────────────────┘
    │
    ▼
5.  [DL Inference] → Deep Neural Network (independent)
    │
    │  ┌───────────────────────────────────────────────────────────────┐
    │  │  • DNNPreprocessor: same categorical encoding                 │
    │  │  • DNN (41→128→64→32→22):                                     │
    │  │    • 3 hidden layers with ReLU, BatchNorm, Dropout           │
    │  │    • Output: class probabilities (22,)                        │
    │  └───────────────────────────────────────────────────────────────┘
    │
    ▼
6.  [Result Combination]
    │
    │  anomaly = True  if  RF predicts attack  OR  IF flags anomaly
    │  anomaly = False only when BOTH agree traffic is normal
    │
    │  Response includes:
    │    • anomaly (bool)
    │    • attack_type (from RF)
    │    • confidence (max RF probability)
    │    • dnn_prediction, dnn_confidence (informational)
    │
    ▼
7.  [Database Storage] → MongoDB
    │
    │  ┌───────────────────────────────────────────────────────────────┐
    │  │  db.logs.insert_one({                                         │
    │  │    timestamp, features, anomaly, attack_type,                 │
    │  │    confidence, severity, dnn_prediction,                      │
    │  │    dnn_confidence, timing                                     │
    │  │  })                                                           │
    │  └───────────────────────────────────────────────────────────────┘
    │
    ▼
8.  [Alert Generation] → Intelligence service
    │
    │  • Detects frequency in last 5 minutes
    │  • Calculates severity: CRITICAL/HIGH/MEDIUM/LOW
    │  • Generates human-readable reason string
    │  • Stores in db.alerts
    │
    ▼
9.  [Frontend Display] → React Dashboard
    │
    │  • Live logs table (100 recent entries)
    │  • Anomaly trend chart (last 50 events)
    │  • Attack distribution (vertical bar chart)
    │  • Alert feed (6 most recent)
    │  • Attack chains (multi-step patterns)
    │  • ML/DL model comparison metrics
```

---

## Technology Stack

### Backend
| Library | Version | Purpose |
|---------|---------|---------|
| **Flask** | 3.0.3 | Web framework and routing |
| **flask-cors** | 4.0.1 | Cross-origin resource sharing |
| **scikit-learn** | 1.8.0 | RandomForest, IsolationForest, preprocessing |
| **pandas** | 2.2.2 | Data loading and manipulation |
| **numpy** | latest | Numerical operations |
| **joblib** | 1.4.2 | Model serialization |
| **pymongo** | 4.7.2 | MongoDB driver |
| **gunicorn** | 22.0.0 | Production WSGI server |
| **python-dotenv** | 1.0.1 | Environment variable loading |

### Frontend
| Library | Version | Purpose |
|---------|---------|---------|
| **React** | 18.3.1 | UI framework |
| **Vite** | 5.4.1 | Build tool and dev server |
| **Recharts** | 3.8.1 | Charting library |

### Infrastructure
| Service | Purpose |
|---------|---------|
| **MongoDB Atlas** | Cloud database for logs, alerts, attack chains |
| **Render** | Backend hosting (free tier) |
| **Vercel** | Frontend hosting (free tier) |

---

## Repository Structure

```
ai-siem-system/
│
├── backend/                          # Flask application
│   ├── app.py                        # Flask entry point, log generator startup
│   ├── __init__.py
│   ├── config/
│   │   ├── __init__.py
│   │   └── db_config.py            # MongoDB connection + test isolation
│   ├── models/
│   │   ├── __init__.py
│   │   ├── load_models.py          # ML model loader
│   │   ├── anomaly.pkl             # IsolationForest (saved model)
│   │   ├── classifier.pkl          # RandomForestClassifier (saved model)
│   │   ├── columns.pkl             # Feature column order (41 columns)
│   │   ├── encoders.pkl            # OrdinalEncoder (categorical)
│   │   ├── label_encoder.pkl       # LabelEncoder (22 classes)
│   │   ├── scaler.pkl              # StandardScaler (numeric)
│   │   └── dnn_model.pth           # PyTorch DNN checkpoint
│   ├── routes/
│   │   ├── __init__.py             # /stats endpoint
│   │   ├── predict.py              # POST /predict
│   │   ├── logs.py                 # GET /logs, DELETE /clear
│   │   ├── alerts.py               # GET /alerts, CSV exports
│   │   └── attack_chains.py        # GET /attack-chains
│   └── services/
│       ├── __init__.py
│       ├── ml_service.py           # RF + IF inference
│       ├── dnn_service.py          # Deep learning inference
│       ├── db_service.py           # Database CRUD operations
│       ├── intelligence.py         # Alert generation + severity
│       └── __init__.py
│
├── frontend/                         # React application
│   ├── src/
│   │   ├── App.jsx                 # Main dashboard component
│   │   ├── main.jsx                # React entry point
│   │   └── index.css               # Theme styles (dark/light)
│   ├── src/components/             # Reusable components
│   │   ├── DynamicMLDLStats.jsx    # Model comparison metrics
│   │   ├── ModelComparisonSection.jsx
│   │   └── UnifiedTable.jsx
│   ├── dist/                       # Production build output
│   ├── index.html                  # HTML template
│   ├── package.json
│   ├── vercel.json                 # Vercel deployment config
│   └── vite.config.js              # Vite configuration
│
├── ml/                               # Machine learning code
│   ├── data/
│   │   ├── train.csv               # Training set (~15k rows)
│   │   ├── test.csv                # Test set (~21k rows)
│   │   ├── test_known_only.csv     # Filtered test (22 classes, ~17k rows)
│   │   ├── cic_ids2017/            # CIC-IDS2017 dataset files
│   │   └── New Data/               # Archive with original CIC-IDS2017
│   ├── models/
│   │   ├── dnn_model.py            # DNN architecture (41→128→64→32→22)
│   │   └── __init__.py
│   ├── train_model.py              # RandomForest training
│   ├── train_dnn.py                # Deep learning training
│   ├── dl_preprocessing.py         # DNN preprocessing pipeline
│   ├── dl_config.py                # DNN configuration constants
│   ├── dnn_preprocessor.py         # DNN preprocessor class
│   ├── dnn_label_mapping.json      # Class name ↔ index mapping
│   ├── preprocessing.py            # Historical (legacy)
│   ├── prep_cic_data.py            # CIC-IDS2017 preprocessing
│   ├── compare_pipelines.py        # RF vs DNN comparison
│   ├── evaluate_comparison.py      # Evaluation metrics
│   ├── run_training.py             # Training orchestrator
│   ├── main.py                     # Convenience entry point
│   ├── test_dnn.py                 # Quick DNN validation
│   └── reports/
│       ├── classification_report.txt
│       ├── metrics.json
│       ├── confusion_matrix.csv
│       ├── cic_data_quality_report.txt
│       ├── cic_class_distribution.csv
│       ├── cic_deduplication_report.txt
│       └── dl_reports/
│           ├── classification_report.txt
│           ├── confusion_matrix.csv
│           ├── rf_vs_dnn_comparison_metrics.json
│           ├── rf_vs_dnn_summary.txt
│           ├── dnn_confusion_matrix.csv
│           └── rf_confusion_matrix.csv
│
├── scripts/                          # Utility scripts
│   ├── log_generator.py            # Traffic simulator (auto-started)
│   ├── filter_test_data.py         # Dataset filter utility
│   └── test_detection.py           # Model sanity check
│
├── docs/                             # Documentation
│   └── deployment_guide.md
│
├── tests/                            # Unit and integration tests
│   ├── __init__.py
│   ├── test_dnn_integration.py
│   └── test_safety_audit.py
│
├── app_diff.txt                      # Development diff log
├── stats_response.json               # Example API response
├── .env                              # secrets (not committed)
├── .env.example                      # Environment template
├── .env.test                         # Test environment config
├── .gitignore
├── Procfile                          # Gunicorn startup command
├── render.yaml                       # Render deployment config
├── runtime.txt                       # Python version (3.12.7)
├── requirements.txt                  # Python dependencies
├── run.py                            # One-command startup script
└── README.md                         # This file
```

---

## Dataset Description

### Source: KDD Cup 1999

The KDD Cup 1999 dataset is a standard benchmark for network intrusion detection. The project uses a **filtered subset** containing 22 known attack classes.

#### Dataset Statistics

| Metric | Value |
|--------|-------|
| Training samples | ~15,000 rows |
| Test samples | ~21,398 rows |
| Features | 41 network connection attributes |
| Attack classes | 22 known types |
| Normal traffic | ~75% of dataset |
| Attack traffic | ~25% of dataset |

#### Attack Classes (22 total)

```
Normal:
  • normal (legitimate traffic)

Denial of Service (DoS):
  • back (Ping of Death)
  • neptune (Smurf attack)
  • pod (Ping of Death variant)
  • teardrop (Fragmentation attack)

User-to-Root (U2R):
  • buffer_overflow (Buffer overflow attempt)
  • loadmodule (Module loading attack)
  • perl (Perl interpreter attack)
  • rootkit (Rootkit installation attempt)

Remote-to-Local (R2L):
  • ftp_write (FTP authentication attack)
  • guess_passwd (Password guessing)
  • imap (IMAP exploit)
  • ipsweep (Port sweep)
  • multihop (Multi-hop attack)
  • nmap (Port scanner)
  • portsweep (Port scanner)
  • satan (Port scanner)
  • smurf (Smurf attack)
  • warezclient (Warez client)
  • warezmaster (Warez master)
```

#### Feature Categories

**Categorical (3 features)**:
- `protocol_type`: tcp, udp, icmp
- `service`: 11 different services (http, ftp, ssh, etc.)
- `flag`: Connection state (SF, S0, S1, S2, S3, REJ, etc.)

**Numerical (38 features)**:
- Basic connection: duration, src_bytes, dst_bytes, land, wrong_fragment, urgent
- Host activity: hot, num_failed_logins, logged_in, num_compromised
- Privilege escalation: root_shell, su_attempted, num_root
- File access: num_file_creations, num_shells
- Network activity: num_access_files, num_outbound_cmds, is_host_login, is_guest_login
- Traffic rate: count, srv_count, serror_rate, srv_serror_rate, rerror_rate, srv_rerror_rate
- Host variation: same_srv_rate, diff_srv_rate, srv_diff_host_rate
- Destination analysis: dst_host_count, dst_host_srv_count, dst_host_same_srv_rate, dst_host_diff_srv_rate, dst_host_same_src_port_rate, dst_host_srv_diff_host_rate, dst_host_serror_rate, dst_host_srv_serror_rate, dst_host_rerror_rate, dst_host_srv_rerror_rate

---

## Machine Learning Pipeline

### Architecture

```
Input (41 features)
    │
    ├──▶ [OrdinalEncoder] ──▶ protocol_type, service, flag (encoded as integers)
    │                          │
    │                          ▼
    │                   [Numerical Features (38)]
    │                          │
    │                          ▼
    │                   [StandardScaler] ──▶ Normalized features
    │                          │
    │                          ▼
    │                   [RandomForestClassifier]
    │                          │
    │                          ├──▶ attack_type (22 classes)
    │                          └──▶ confidence (max probability)
    │
    └──▶ [IsolationForest]
              │
              └──▶ anomaly_score (-1 outlier, +1 inlier)
```

### Training Process

1. **Load datasets**: train.csv (15k rows), test.csv (21k rows)
2. **Balance dataset**: 50% normal, 50% attacks to reduce false positives
3. **Fit encoders**: OrdinalEncoder on categorical columns (train only)
4. **Fit scaler**: StandardScaler on numeric columns (train only)
5. **Train RandomForest**:
   - 100 estimators
   - max_depth=None
   - min_samples_split=2
   - random_state=42
6. **Train IsolationForest**:
   - n_estimators=100
   - contamination=0.1
   - random_state=42
7. **Save artifacts** to `backend/models/`:
   - `classifier.pkl` (RandomForest)
   - `anomaly.pkl` (IsolationForest)
   - `encoders.pkl` (OrdinalEncoder)
   - `scaler.pkl` (StandardScaler)
   - `columns.pkl` (Feature order)
   - `label_encoder.pkl` (22-class decoder)

### Detection Logic

```python
def predict(features):
    # Preprocess
    data = preprocess_input(features)
    
    # RandomForest classification
    attack_type = rf.predict(data)[0]
    confidence = max(rf.predict_proba(data)[0])
    
    # IsolationForest anomaly detection
    if_anomaly = isolation_forest.predict(data)[0] == -1
    
    # Combine: anomaly if RF predicts attack OR IF flags anomaly
    anomaly = (attack_type != "normal") or if_anomaly
    
    return {
        "anomaly": anomaly,
        "attack_type": attack_type,
        "confidence": confidence
    }
```

---

## Deep Learning Pipeline

### Architecture

```
Input (41 features)
    │
    ├──▶ [DNNPreprocessor]
    │       ├── OrdinalEncoder (categorical)
    │       └── StandardScaler (numeric)
    │
    ▼
[Linear 41→128] → [BatchNorm] → [ReLU] → [Dropout(0.3)]
    │
    ▼
[Linear 128→64] → [BatchNorm] → [ReLU] → [Dropout(0.2)]
    │
    ▼
[Linear 64→32]  → [BatchNorm] → [ReLU]
    │
    ▼
[Linear 32→22]  → Output logits
    │
    ▼
[Softmax] → Class probabilities (22)
```

### Training Process

1. **Load KDD data** from train.csv and test.csv
2. **Create label mapping** (22 classes, excludes 'spy' class)
3. **Split data**: 80% train, 10% val, 10% test (from training data only)
4. **Fit preprocessors** on training data only
5. **Train DNN**:
   - Loss: CrossEntropyLoss with class weights
   - Optimizer: Adam (lr=0.001, weight_decay=1e-5)
   - Scheduler: CosineAnnealingLR
   - Batch size: 256
   - Epochs: Up to 50 with early stopping (patience=5)
   - Early stopping: Based on validation Macro F1 score
6. **Save best checkpoint** to `backend/models/dnn_model.pth`
7. **Generate reports** in `ml/reports/dl_reports/`

### Key Configuration

```python
# ml/dl_config.py
INPUT_DIM = 41
OUTPUT_DIM = 22
BATCH_SIZE = 256
MAX_EPOCHS = 50
EARLY_STOP_PATIENCE = 5
LEARNING_RATE = 0.001
```

---

## ML vs DL Comparison

### Model Comparison

| Metric | Random Forest | Deep Neural Network |
|--------|---------------|---------------------|
| **Architecture** | Ensemble of decision trees | 3-layer neural network |
| **Training Time** | ~30 seconds | ~5-10 minutes |
| **Inference Speed** | ~5-10ms | ~15-25ms |
| **Accuracy** | 96.27% | 92.26% |
| **Macro F1** | 69.88% | 62.13% |
| **Weighted F1** | 94.75% | 92.92% |
| **Binary TPR** | 93.0% | N/A |
| **Binary FPR** | 0.71% | N/A |
| **Best For** | Known attack types | Pattern recognition |

### Strengths and Weaknesses

**Random Forest**:
- ✅ Superior accuracy and F1 scores
- ✅ Faster inference (better for real-time)
- ✅ Better at detecting known attack types
- ✅ Interpretable feature importance
- ❌ struggles with complex non-linear patterns

**Deep Neural Network**:
- ✅ Better at finding complex non-linear patterns
- ✅ Can learn from higher-order feature interactions
- ✅ More robust to feature noise (with proper preprocessing)
- ❌ Slower inference
- ❌ Requires more training data and tuning
- ❌ Less interpretable

### Recommendation

**Use Random Forest as the primary classifier** for production deployment due to its superior performance metrics and faster inference time. The Deep Neural Network serves as a **supplementary signal** for cross-verification and can help identify patterns that RF might miss.

---

## Backend Architecture

### Flask Application Structure

```python
# backend/app.py - Main application
app = Flask(__name__)
CORS(app)

# Register blueprints
app.register_blueprint(predict_bp)      # /predict
app.register_blueprint(logs_bp)         # /logs, /clear
app.register_blueprint(alerts_bp)       # /alerts, /alerts/export
app.register_blueprint(attack_chains_bp) # /attack-chains
app.register_blueprint(stats_bp)        # /stats
```

### Request Handling Flow

```
Client Request
    │
    ▼
Flask Router
    │
    ├──▶ /predict POST
    │      │
    │      ▼
    │   ml_service.predict() → dnn_service.predict()
    │      │                  │
    │      ▼                  ▼
    │   Intelligence.generate_alert()
    │      │
    │      ▼
    │   db_service.insert_log() → db_service.insert_alert()
    │
    ├──▶ /logs GET
    │      │
    │      ▼
    │   db_service.get_logs()
    │
    ├──▶ /alerts GET
    │      │
    │      ▼
    │   db_service.get_alerts()
    │
    ├──▶ /attack-chains GET
    │      │
    │      ▼
    │   intelligence.detect_attack_chains()
    │
    └──▶ /stats GET
           │
           ▼
        Compute RF/DL statistics from recent logs
```

### Key Services

**ml_service.py**:
- `predict(features)` → RF classification + IF anomaly
- `preprocess_input(features)` → Encoding + scaling
- Handles unseen categorical values (returns -1)

**dnn_service.py**:
- `predict(features)` → DNN inference
- Feature order conversion (CSV → DNN format)
- Returns probabilities for all 22 classes

**intelligence.py**:
- `generate_alert(data, db)` → Create alert with severity
- `detect_attack_chains(db, window_minutes)` → Pattern detection
- `calculate_severity()` → CRITICAL/HIGH/MEDIUM/LOW

**db_service.py**:
- `insert_log(data, db)` → MongoDB insert
- `get_logs(limit, filters)` → Query with pagination
- `clear_all(db)` → Test-only database reset

---

## Frontend Architecture

### React Component Hierarchy

```
App.jsx (Dashboard)
    │
    ├──▶ Header (Logo, ThemeToggle, Clear Button, Status)
    │
    ├──▶ Overview (4 Metric Cards)
    │    ├── Total Logs
    │    ├── Anomaly Rate
    │    ├── High Alerts
    │    └── Top Attack
    │
    ├──▶ DynamicMLDLStats.jsx
    │    ├── RFCard (Random Forest stats)
    │    ├── DNNCard (Deep Neural Network stats)
    │    └── (Model comparison removed)
    │
    ├──▶ Alerts + Distribution (Two-column)
    │    ├── Recent Alerts (list)
    │    └── Attack Distribution (vertical bar chart)
    │
    ├──▶ Anomaly Trend (Line chart)
    │
    ├──▶ Attack Chains (List)
    │
    ├──▶ Log Entries (Table)
    │    └── 100 most recent entries
    │
    └──▶ Model Evaluation Summary (Static at bottom)
```

### State Management

| State | Purpose |
|-------|---------|
| `logs` | Array of log entries |
| `alerts` | Array of alert entries |
| `chains` | Detected attack chains |
| `stats` | ML/DL model statistics |
| `darkMode` | Theme preference |
| `loading` | Initial connection state |
| `errorMsg` | Error messages |
| `clearing` | Clear operation state |
| `clearResult` | Clear operation result |

### API Polling

- **Main data**: Every 3 seconds (logs, alerts, chains)
- **ML/DL stats**: Every 5 seconds

### Response to Backend Changes

The frontend uses `AbortController` with 10-second timeouts to prevent hanging requests. Failed requests show meaningful errors and automatically retry on the next poll cycle.

---

## API Reference

### Authentication

No authentication required. Access control is handled by environment variable (`TEST_MODE`) for database operations.

### Rate Limiting

None. Production deployments should implement rate limiting via Gunicorn or a reverse proxy.

---

### `POST /predict`

**Purpose**: Classify a network connection using ML/DL models.

**Request Body**:
```json
{
  "features": [0, "tcp", "http", "SF", 215, 45076, 0, 0, ...]
}
```
41 feature values in KDD Cup column order. Categorical columns can be strings or encoded integers.

**Response (200 OK)**:
```json
{
  "anomaly": true,
  "attack_type": "neptune",
  "confidence": 0.9978,
  "dnn_prediction": "neptune",
  "dnn_confidence": 0.9821,
  "dnn_model_version": "1.0.0",
  "timestamp": "2025-01-15T10:30:00Z",
  "severity": "HIGH",
  "alert": {
    "severity": "HIGH",
    "reason": "neptune detected with 99.78% confidence — elevated threat level",
    "frequency": 3
  },
  "timing": {
    "rf_inference_ms": 8.2,
    "dnn_inference_ms": 18.5,
    "db_write_ms": 12.3,
    "total_ms": 39.0
  }
}
```

**Error Response (400 Bad Request)**:
```json
{
  "error": "Missing or invalid 'features' list in request body"
}
```

---

### `GET /logs`

**Purpose**: Retrieve log entries with optional filtering.

**Query Parameters**:
- `limit` (default: 100) - Maximum entries to return
- `search` - Search pattern for attack_type (regex)
- `start` - Start timestamp filter (ISO 8601)
- `end` - End timestamp filter (ISO 8601)
- `severity` - Severity filter (comma-separated: CRITICAL,HIGH,MEDIUM,LOW)

**Response (200 OK)**:
```json
[
  {
    "timestamp": "2025-01-15T10:30:00Z",
    "anomaly": true,
    "attack_type": "neptune",
    "confidence": 0.9978,
    "severity": "HIGH",
    "dnn_prediction": "neptune",
    "dnn_confidence": 0.9821,
    "timing": {
      "rf_inference_ms": 8.2,
      "dnn_inference_ms": 18.5,
      "db_write_ms": 12.3
    }
  }
]
```

---

### `GET /alerts`

**Purpose**: Retrieve alerts (anomalous events only).

**Query Parameters**:
- `limit` (default: 100)
- `severity` - Severity filter (comma-separated)
- `search` - Search pattern (regex for attack_type, reason, message)
- `start` - Start timestamp
- `end` - End timestamp

**Response (200 OK)**:
```json
[
  {
    "timestamp": "2025-01-15T10:30:00Z",
    "severity": "HIGH",
    "attack_type": "neptune",
    "confidence": 0.9978,
    "frequency": 3,
    "reason": "neptune detected with 99.78% confidence — elevated threat level"
  }
]
```

---

### `GET /attack-chains`

**Purpose**: Detect coordinated multi-step attack patterns.

**Query Parameters**:
- `window` (default: 10) - Lookback window in minutes

**Response (200 OK)**:
```json
{
  "chains": [
    {
      "pattern": "Probe → DoS",
      "steps": ["satan", "neptune"],
      "severity": "CRITICAL",
      "log_count": 12,
      "first_seen": "2025-01-15T10:25:00Z",
      "last_seen": "2025-01-15T10:30:00Z",
      "logs": [...]
    }
  ],
  "count": 1
}
```

**Detected Patterns**:
- portsweep → neptune (Recon → DoS)
- portsweep → smurf (Recon → Flood)
- satan → neptune (Probe → DoS)
- nmap → neptune (Scan → DoS)
- neptune → smurf (DoS Escalation)
- Full recon → DoS (ipsweep + portsweep + neptune)

---

### `GET /stats`

**Purpose**: Get live operational statistics for ML/DL models.

**Response (200 OK)**:
```json
{
  "rf": {
    "count": 1250,
    "normal": 920,
    "attack": 330,
    "avg_confidence": 0.8734,
    "avg_inference_ms": 8.5,
    "distribution": {
      "neptune": 450,
      "normal": 920,
      "satan": 85,
      "nmap": 60,
      "ipsweep": 45
    },
    "agreement_with_dnn": 86.5,
    "agreement_count": 1081,
    "disagreement_count": 169
  },
  "dnn": {
    "count": 1250,
    "normal": 905,
    "attack": 345,
    "avg_confidence": 0.8421,
    "avg_inference_ms": 19.2,
    "distribution": {
      "neptune": 445,
      "normal": 905,
      "satan": 90,
      "nmap": 55,
      "ipsweep": 55
    },
    "agreement_with_rf": 86.5,
    "agreement_count": 1081,
    "disagreement_count": 169
  },
  "offline": {
    "rf": {
      "accuracy": 0.9627,
      "precision": 0.8893,
      "recall": 0.6666,
      "f1": 0.6988,
      "weighted_f1": 0.9475,
      "binary_tpr": 0.93,
      "binary_fpr": 0.0071
    },
    "dnn": {
      "accuracy": 0.9226,
      "precision": 0.6078,
      "recall": 0.7822,
      "f1": 0.6213,
      "weighted_f1": 0.9292
    }
  },
  "last_updated": "Just now"
}
```

---

### `DELETE /clear`

**Purpose**: Clear all logs and alerts from the database.

**Important**: This operation is **restricted to test databases only**. Attempting to clear production data returns a 403 Forbidden error.

**Request**: No body required.

**Response (200 OK)**:
```json
{
  "message": "All logs and alerts cleared"
}
```

**Error Response (403 Forbidden)**:
```json
{
  "error": "CRITICAL: clear_all() is not allowed on production database. This operation can only be performed on test databases.",
  "protection": true
}
```

---

### `GET /health` (Backend Only)

**Purpose**: Health check endpoint for load balancers and uptime monitors.

**Response (200 OK)**:
```json
{
  "status": "healthy",
  "database": "connected",
  "timestamp": "2025-01-15T10:30:00Z"
}
```

**Error Response (503 Service Unavailable)**:
```json
{
  "status": "unhealthy",
  "database": "disconnected",
  "error": "MongoDB connection failed",
  "timestamp": "2025-01-15T10:30:00Z"
}
```

---

### Export Endpoints

**`GET /alerts/export`** - Export alerts as CSV
**`GET /logs/export`** - Export logs as CSV

Both endpoints support the same query parameters as their GET counterparts and return CSV with proper Content-Disposition headers.

---

## Deployment Architecture

### Deployment Options

#### Option 1: Render (Backend) + Vercel (Frontend)

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                            Deployed Architecture                             │
└──────────────────────────────────────────────────────────────────────────────┘

                    ┌───────────────────────┐
                    │    Vercel (Frontend)  │
                    │  • React Build         │
                    │  • Static Hosting      │
                    │  • SPA Routing         │
                    └──────────┬────────────┘
                               │ HTTPS
                               ▼
    ┌──────────────────────────────────────────────────┐
    │                Render (Backend)                  │
    │  • Gunicorn (WSGI)                               │
    │  • Flask App                                     │
    │  • ML/DL Models                                  │
    │  • Database Connection                           │
    └──────────┬───────────────────────────────────────┘
               │ MongoDB Atlas (HTTPS)
               ▼
    ┌──────────────────────────────────────────────────┐
    │          MongoDB Atlas (Cloud)                   │
    │  • siem database                                 │
    │  • logs collection                               │
    │  • alerts collection                             │
    └──────────────────────────────────────────────────┘
```

#### Option 2: Local Development (Cloud Tunnel)

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                     Local Development with Cloudflare Tunnel                 │
└──────────────────────────────────────────────────────────────────────────────┘

                    ┌───────────────────────┐
                    │    Vercel (Frontend)  │
                    │  • Local: http://localhost:5173 │
                    └──────────┬────────────┘
                               │
                    ┌──────────▼────────────┐
                    │  Cloudflare Tunnel    │
                    │  cflocal → public URL │
                    └──────────┬────────────┘
                               │
                    ┌──────────▼────────────┐
                    │   Local Flask Backend │
                    │  • http://localhost:5000 │
                    └──────────┬────────────┘
                               │
                    ┌──────────▼────────────┐
                    │     MongoDB Atlas     │
                    └───────────────────────┘
```

---

## Local Installation

### Prerequisites

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.12.x | Backend and ML scripts |
| Node.js | 18+ | Frontend development |
| MongoDB Atlas | Free Tier | Cloud database |

### Installation Steps

#### 1. Clone the Repository

```bash
git clone https://github.com/raghavmulay/ai-siem-system.git
cd ai-siem-system
```

#### 2. Create Python Virtual Environment

```powershell
# Windows PowerShell
python -m venv venv_final
.\venv_final\Scripts\Activate.ps1
```

#### 3. Install Python Dependencies

```powershell
# Still in PowerShell with venv active
pip install -r requirements.txt
```

#### 4. Install Frontend Dependencies

```bash
cd frontend
npm install
cd ..
```

#### 5. Configure Environment Variables

**Backend (project root)** - Create `.env`:
```env
PORT=5000
MONGO_URI=mongodb+srv://<username>:<password>@cluster.mongodb.net/siem
```

**Frontend** - Create `frontend/.env`:
```env
VITE_API_URL=http://127.0.0.1:5000
```

#### 6. Start the Application

```powershell
# From project root with venv active
python run.py
```

Expected startup output:
```
[*] Verifying database isolation...
    [OK] Connected to test database: siem_test

[*] Starting Flask backend...
    [OK] Flask started

[*] Waiting for Flask health endpoint...
[*] Flask is ready

[*] Starting log generator...
[*] Starting log generator (interval=1s)
[*] Target API: http://127.0.0.1:5000/predict
[*] Dataset: test_known_only.csv (22 known attack types)
[*] Traffic ratio: 75% normal, 25% attacks
[*] Burst probability: 10% (8 consecutive attacks)
    [OK] Log generator started

[*] Starting React/Vite frontend...
    [OK] Frontend started

==================================================
AI-SIEM Demo is Running!
==================================================

Dashboard: http://127.0.0.1:5173
API: http://127.0.0.1:5000
Generator: Auto-started (logs every 1 second)

Press Ctrl+C to stop all services
```

#### 7. Verify Backend Health

```powershell
# In a new terminal
curl http://127.0.0.1:5000/health
```

Expected response:
```json
{
  "status": "healthy",
  "database": "connected",
  "timestamp": "2025-01-15T10:30:00Z"
}
```

#### 8. Open Dashboard

Open your browser and navigate to: **http://127.0.0.1:5173**

#### 9. Stop the Application

Press `Ctrl+C` in the terminal where `run.py` is running. All services (Flask, log generator, frontend) will stop gracefully.

---

## Environment Variables

### Backend (`.env` in project root)

| Variable | Description | Required | Example |
|----------|-------------|----------|---------|
| `PORT` | Backend server port | No (default: 5000) | `5000` |
| `MONGO_URI` | MongoDB Atlas connection string | Yes | `mongodb+srv://user:pass@cluster.mongodb.net/siem` |
| `TEST_MODE` | Enable test database mode | No (auto-set by run.py) | `true` |

### Frontend (`frontend/.env`)

| Variable | Description | Required | Example |
|----------|-------------|----------|---------|
| `VITE_API_URL` | Backend base URL | Yes | `http://127.0.0.1:5000` or `https://your-backend.onrender.com` |

### Important Notes

- **`VITE_API_URL`** must point to the correct backend URL in production
- **`MONGO_URI`** should use MongoDB Atlas for production deployments
- **`TEST_MODE`** is automatically set by `run.py` and should not be manually configured

---

## Running the Application

### Development Mode

```powershell
# Terminal 1: Start backend and log generator
python run.py

# Terminal 2: Start frontend separately (optional)
cd frontend
npm run dev
```

### Production Build

```bash
# Backend (Render/production server)
gunicorn backend.app:app --workers 1 --threads 2 --timeout 120

# Frontend (build then serve)
cd frontend
npm run build
npx serve -s dist
```

### Standalone Components

```bash
# Start log generator only
python scripts/log_generator.py

# Test model detection
python scripts/test_detection.py

# Start Flask backend only
python backend/app.py
```

---

## Model Training

### Retrain Random Forest

```bash
# With venv active
python ml/train_model.py
```

### Retrain Deep Neural Network

```bash
# With venv active
python ml/train_dnn.py
```

### Preprocess CIC-IDS2017 Dataset

```bash
# With venv active
python ml/prep_cic_data.py
```

### Generate Test Filtered Dataset

```bash
# With venv active
python scripts/filter_test_data.py
```

---

## Testing

### Backend Tests

```bash
# With venv active
python -m pytest backend/tests/ -v
```

Tests included:
- `test_dnn_integration.py` - DNN inference validation
- `test_safety_audit.py` - Production database protection

### Manual Testing

```bash
# Test prediction endpoint
curl -X POST http://127.0.0.1:5000/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"features\": [0, \"tcp\", \"http\", \"SF\", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]}"

# Test logs endpoint
curl http://127.0.0.1:5000/logs

# Test health endpoint
curl http://127.0.0.1:5000/health
```

---

## Performance Metrics

### Random Forest (ML)

| Metric | Value | Interpretation |
|--------|-------|----------------|
| Accuracy | 96.27% | 96.27% of predictions correct |
| Macro Precision | 88.93% | Average precision across all classes |
| Macro Recall | 66.66% | Average recall across all classes |
| Macro F1 | 69.88% | Balanced F1 across all classes |
| Weighted F1 | 94.75% | F1 weighted by class frequency |
| Binary TPR | 93.0% | True positive rate for anomaly detection |
| Binary FPR | 0.71% | False positive rate for anomaly detection |

### Deep Neural Network (DL)

| Metric | Value | Interpretation |
|--------|-------|----------------|
| Accuracy | 92.26% | 92.26% of predictions correct |
| Macro Precision | 60.78% | Lower than RF due to class imbalance |
| Macro Recall | 78.22% | Higher recall for some classes |
| Macro F1 | 62.13% | Lower than RF overall |
| Weighted F1 | 92.92% | Good performance on frequent classes |

### Inference Performance

| Model | Average Inference Time | Peak Inference Time |
|-------|----------------------|-------------------|
| RandomForest | 5-10ms | 20ms |
| DNN | 15-25ms | 50ms |

---

## Limitations

### Known Limitations

1. **Training/Test Overlap**: 15,791 test rows are exact duplicates of training rows. Metrics are optimistic and not representative of real-world performance on unseen data.

2. **Unseen Classes**: The KDD Cup 1999 dataset contains 14 attack classes not present in the filtered 22-class test set:
   - apache2, httptunnel, mailbomb, mscan, named, processtable, ps, saint, sendmail, snmpgetattack, snmpguess, xlock, xsnoop, xterm

3. **Synthetic Traffic**: The log generator uses minimal noise to preserve attack signatures, which may not reflect real-world traffic variance.

4. **No Feature Engineering**: Uses raw KDD Cup features without domain-specific transformations.

5. **Evaluation on Historical Data**: Models trained and evaluated on 1999 network traffic. Performance on modern attack patterns may vary.

6. **Resource Constraints**: Free-tier deployments have limited compute resources, which may affect response times during high traffic.

7. **No Authentication**: Current implementation lacks user authentication and authorization.

### Future Work

- Implement real-time log generation from actual network traffic (PCAP processing)
- Add feature engineering for modern network protocols (HTTP/2, QUIC)
- Implement real authentication and authorization
- Add automated model retraining pipeline
- Implement alert correlation and deduplication
- Add support for multi-stage attack attribution
- Create custom threat intelligence integration

---

## Troubleshooting

### Common Issues

#### 1. Backend Connection Failed

**Error**: `Cannot reach backend — retrying…`

**Solutions**:
- Verify MongoDB Atlas connection string in `.env`
- Check MongoDB Atlas Network Access includes your IP
- Ensure `gunicorn` is installed: `pip install gunicorn`
- Check Flask backend is running: `python backend/app.py`

#### 2. Frontend Cannot Connect to Backend

**Error**: `Cannot fetch model statistics`

**Solutions**:
- Verify `VITE_API_URL` in `frontend/.env`
- Check CORS settings in `backend/app.py`
- Ensure backend is running on the configured URL

#### 3. Model Loading Error

**Error**: `Classifier file not found`

**Solutions**:
- Run `python ml/train_model.py` to train the model
- Check `backend/models/` directory contains required files
- Verify Python version: 3.12.x required

#### 4. Database Isolation Failure

**Error**: `Database isolation failed`

**Solutions**:
- Run `python run.py` which sets `TEST_MODE=true`
- Check `.env` does not contain conflicting settings

#### 5. Port Already in Use

**Error**: `Address already in use: 5000`

**Solutions**:
- Kill existing process: `netstat -ano | findstr :5000`
- Change PORT in `.env` file
- Stop any running `run.py` instances

### Debug Mode

```bash
# Enable verbose logging
export FLASK_DEBUG=1  # Linux/macOS
$env:FLASK_DEBUG=1    # PowerShell

# Run Flask directly
python backend/app.py

# Run log generator with verbose output
python scripts/log_generator.py
```

---

## Academic Project Information

### Course Details

- **Course**: Machine Learning (SY Semester II)
- **Institution**: VIT Pune
- **Project Type**: Course Project

### Project Objectives

1. Implement a real-time intrusion detection system using machine learning
2. Compare Random Forest and Deep Neural Network approaches
3. Create a production-ready full-stack application
4. Demonstrate understanding of ML pipeline, model evaluation, and deployment

### Key Learnings

- Machine learning model training and evaluation
- Flask REST API development
- React dashboard development with Recharts
- MongoDB database integration
- Real-time data processing and visualization
- Model ensemble approaches
- Production deployment considerations

---

## Contributors

**Raghav Mulay**

- VIT Pune · SY · Semester II
- Machine Learning Course Project

---

## License

This project is provided as-is for educational purposes. No license is granted for commercial use.

---

*Last updated: January 2025*
