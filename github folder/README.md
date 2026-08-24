# Urban Traffic Intelligence & Congestion Prediction System

A simple smart-city traffic analytics dashboard built with Python, Streamlit, Pandas, NumPy, Scikit-learn and Matplotlib.

## Features

- CSV upload or built-in synthetic demo data
- Data cleaning and validation
- Date/time feature engineering
- Traffic pattern analysis
- Peak traffic period detection
- Random Forest congestion prediction
- Accuracy, precision, recall and F1 metrics
- Confusion matrix
- Feature importance chart
- Interactive congestion prediction scanner
- Futuristic smart-city dashboard UI

## Input data

The CSV should contain these fields:

- `DateTime`
- `VehicleCount`
- `AverageSpeed`
- `RoadOccupancy`
- `Weather`
- `PreviousVehicleCount`

Optional fields:

- `Temperature`
- `Rainfall`
- `CongestionLevel`

If `CongestionLevel` is missing, the application derives a simple target from traffic conditions.

### Example

```csv
DateTime,VehicleCount,AverageSpeed,RoadOccupancy,Weather,Temperature,Rainfall,PreviousVehicleCount,CongestionLevel
2026-01-05 08:00,520,31.5,0.62,Rainy,24.5,4.2,490,High
2026-01-05 12:00,260,49.2,0.31,Clear,28.1,0,245,Low
2026-01-05 18:00,610,27.8,0.71,Cloudy,26.0,1.0,580,High
```

## Installation

Create a virtual environment if desired:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

```bash
python -m streamlit run app.py
```

The dashboard will open in your browser.

## Project structure

```text
urban-traffic-intelligence/
├── app.py
├── requirements.txt
└── README.md
```

## Model

The basic version uses a Scikit-learn Random Forest classifier.

Time features:

- Hour
- Day of week
- Weekend flag
- Month

Prediction features include traffic volume, speed, road occupancy, weather-related measurements and previous traffic conditions.

## Important note

This is a basic demonstration system. The generated data and congestion thresholds are synthetic and illustrative. For real smart-city deployment, the model should be trained and validated on actual traffic sensor data and calibrated for the target road network.
