from pathlib import Path

import cdsapi

dataset = "derived-era5-single-levels-daily-statistics"
input_dir = Path("/scratch/users/leiduan/ERA5_daily")
years = [str(year) for year in range(1960, 2026)]
request = {
    "product_type": "reanalysis",
    "variable": ["total_precipitation"],
    "month": [
        "01", "02", "03",
        "04", "05", "06",
        "07", "08", "09",
        "10", "11", "12"
    ],
    "day": [
        "01", "02", "03",
        "04", "05", "06",
        "07", "08", "09",
        "10", "11", "12",
        "13", "14", "15",
        "16", "17", "18",
        "19", "20", "21",
        "22", "23", "24",
        "25", "26", "27",
        "28", "29", "30",
        "31"
    ],
    "daily_statistic": "daily_sum",
    "time_zone": "utc+00:00",
    "frequency": "1_hourly"
}

input_dir.mkdir(parents=True, exist_ok=True)
client = cdsapi.Client()

for year in years:
    target = input_dir / f"era5_daily_mean_total_precipitation_{year}.nc"
    if target.exists():
        print(f"Skipping {target.name}; file already exists")
        continue

    year_request = {**request, "year": year}
    print(f"Downloading {target.name}")
    client.retrieve(dataset, year_request).download(str(target))
    print(f"Saved {target}")