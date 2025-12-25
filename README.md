# Predictive Maintenance Reminder (India Context) – Final

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Dataset
- `data/synthetic_maintenance_data_1000.csv` (1000 rows, includes target: `days_to_next_service`)
- Features include star rating (1–5), voltage fluctuations, power outages, water hardness, city tier, etc.
- Dust level is excluded.

## Train (optional)
```bash
python data/train_model.py
```

## Current metrics (synthetic test split)
- MAE (days): 28.2
- R²: 0.747
