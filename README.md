# MLOps Pipeline – Rolling Mean Signal Generator

A reproducible batch ML pipeline that computes rolling mean signals on cryptocurrency OHLCV data, emits structured JSON metrics, and runs fully containerised via Docker.

---

## Project Structure

```
mlops-task/
├── run.py           # Main pipeline script
├── config.yaml      # Pipeline configuration
├── data.csv         # Input OHLCV dataset (10 000 rows)
├── requirements.txt # Python dependencies
├── Dockerfile       # Container definition
├── metrics.json     # Example metrics output
├── run.log          # Example log output
└── README.md        # This file
```

---

## Dependencies

| Package  | Version  | Purpose                    |
|----------|----------|----------------------------|
| pandas   | 2.2.2    | Data loading & rolling mean |
| numpy    | 1.26.4   | Seed & numerical ops        |
| pyyaml   | 6.0.1    | Config file parsing         |

---

## Setup Instructions

```bash
# Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## Local Execution

```bash
python run.py --input data.csv --config config.yaml \
              --output metrics.json --log-file run.log
```

---

## Docker Instructions

```bash
# Build the Docker image
docker build -t mlops-task .

# Run the container
docker run --rm mlops-task
```

The container will execute the pipeline automatically and print metrics to stdout.

---

## Expected Output

### metrics.json

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4977,
  "latency_ms": 22,
  "seed": 42,
  "status": "success"
}
```

### Error output (if something goes wrong)

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong"
}
```

---

## Configuration (config.yaml)

| Field   | Type    | Description                          |
|---------|---------|--------------------------------------|
| seed    | int     | NumPy random seed for reproducibility |
| window  | int     | Rolling mean window size              |
| version | string  | Pipeline version tag                  |

---

## Reproducibility

The pipeline sets `numpy.random.seed(seed)` at startup. Running the script multiple times against the same input will always produce identical results.
