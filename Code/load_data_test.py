"""Download a reproducible sample of the monthly BTS files."""

import io
import zipfile

import pandas as pd
import requests

from Code.Reading_file import DATA_DIR

COLUMNS = {
    "Month": "month",
    "DayofMonth": "day",
    "DayOfWeek": "weekday",
    "Reporting_Airline": "airline",
    "Origin": "origin",
    "Dest": "dest",
    "CRSDepTime": "dep time",
    "CRSArrTime": "arr time",
    "CRSElapsedTime": "flight duration",
    "DepDelay": "dep delay",
    "ArrDelay": "arr delay",
    "Distance": "distance",
}
BASE_URL = "https://transtats.bts.gov/PREZIP/"


def download_month(year, month):
    filename = f"On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip"
    print(f"Downloading {month}/{year}...", flush=True)
    buffer = io.BytesIO()
    with requests.get(BASE_URL + filename, stream=True, timeout=(15, 60)) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        print("Connected!", flush=True)
        for chunk in response.iter_content(chunk_size=65536):
            buffer.write(chunk)
            if total:
                print(f"\rDownloaded {buffer.tell() / total:.1%}", end="", flush=True)
            else:
                print(f"\rDownloaded {buffer.tell() / 1_000_000:.1f} MB", end="", flush=True)
        print()
    print("Download completed; reading CSV...", flush=True)
    buffer.seek(0)
    with zipfile.ZipFile(buffer) as archive:
        csv_file = next(name for name in archive.namelist() if name.lower().endswith(".csv"))
        with archive.open(csv_file) as file:
            df = pd.read_csv(file, usecols=list(COLUMNS) + ["Cancelled", "Diverted"])
    df = df[(df["Cancelled"] == 0) & (df["Diverted"] == 0)]
    return df[list(COLUMNS)].rename(columns=COLUMNS).dropna()


def download_year(year, samples_per_month=25000):
    monthly_data = []
    for month in range(1, 13):
        df = download_month(year, month)
        if samples_per_month is not None:
            df = df.sample(n=min(samples_per_month, len(df)), random_state=42)
        monthly_data.append(df)
        print(f"Loaded {len(df)} flights", flush=True)
    df = pd.concat(monthly_data, ignore_index=True)
    df = df.sort_values(["month", "day"]).reset_index(drop=True)
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(DATA_DIR / f"data_{year}.csv", sep=";", index=False)
    return df


if __name__ == "__main__":
    download_year(2025)
