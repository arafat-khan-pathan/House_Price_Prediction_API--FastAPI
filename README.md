# California House Price Prediction API

A FastAPI application that predicts California house values with a trained
`RandomForestRegressor` and the California Housing dataset.

## Requirements

- Python 3.14 or newer
- [uv](https://docs.astral.sh/uv/getting-started/installation/)

## Setup

Open a terminal in the project directory and install the dependencies:

```powershell
uv sync
```

The API loads `house_model.joblib` and `house_features.joblib` from the project
directory when it starts. These files are included in the project. To
regenerate them, run:

```powershell
uv run python 02_train.py
```

Training fetches the California Housing dataset, so an internet connection is
required. The script prints the model's test-set mean absolute error and
R-squared score.

## Run the API

Choose **one** API variant to run:

### Single-house API

```powershell
uv run uvicorn 03_main:app --reload
```

### CSV API

```powershell
uv run uvicorn 04_main:app --reload
```

Both variants run at <http://127.0.0.1:8000>. Interactive documentation is
available at <http://127.0.0.1:8000/docs>.

## Endpoints

Both variants provide:

- `GET /` — basic API status and usage information.
- `GET /health` — reports the model name, expected feature names, and the
  displayed average error.
- `POST /predict` — predicts the value of one house.

The request body for `POST /predict` must include all eight features:

```json
{
  "MedInc": 8.3,
  "HouseAge": 25,
  "AveRooms": 6.2,
  "AveBedrms": 1.1,
  "Population": 850,
  "AveOccup": 3.0,
  "Latitude": 37.5,
  "Longitude": -122.2
}
```

For example, using PowerShell:

```powershell
$body = @{
    MedInc = 8.3
    HouseAge = 25
    AveRooms = 6.2
    AveBedrms = 1.1
    Population = 850
    AveOccup = 3.0
    Latitude = 37.5
    Longitude = -122.2
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri http://127.0.0.1:8000/predict `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
```

### `POST /predict-file` (CSV API only)

Start the `04_main.py` variant, then upload a CSV containing these columns:
`MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`,
`Latitude`, and `Longitude`.

For example, save this as `houses.csv`:

```csv
MedInc,HouseAge,AveRooms,AveBedrms,Population,AveOccup,Latitude,Longitude
8.3,25,6.2,1.1,850,3.0,37.5,-122.2
```

Upload it with `curl.exe` from the project directory:

```powershell
curl.exe -X POST `
    -F "file=@houses.csv" `
    http://127.0.0.1:8000/predict-file `
    -o predictions.csv
```

The response is a downloadable CSV with a `predicted_price_usd` column.

The prediction is based on the California Housing dataset, whose target is
measured in hundreds of thousands of dollars. The API formats the predicted
value as dollars. Its `confidence_range` response field is a fixed range of
plus or minus $39,000; it is not a statistical confidence interval.

## Project files

- `01_explore.py` — loads and displays summary information about the dataset.
- `02_train.py` — trains the model and saves its model and feature files.
- `03_main.py` — single-house prediction API.
- `04_main.py` — API variant that also defines a CSV prediction endpoint.
