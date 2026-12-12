"""Interactively predict a California census-block median house value."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / "outputs" / "best_model.joblib"
FEATURE_PROMPTS = (
    ("MedInc", "Pendapatan median (satuan $10.000)"),
    ("HouseAge", "Umur median rumah (tahun)"),
    ("AveRooms", "Rata-rata jumlah kamar per rumah tangga"),
    ("AveBedrms", "Rata-rata jumlah kamar tidur per rumah tangga"),
    ("Population", "Jumlah penduduk wilayah"),
    ("AveOccup", "Rata-rata jumlah penghuni per rumah tangga"),
)
FEATURE_ORDER = (
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
)
TARGET_SCALE_USD = 100_000


def lookup_city_coordinates(city: str) -> tuple[float, float]:
    """Look up one California city using OpenStreetMap Nominatim."""
    query = urlencode(
        {
            "q": f"{city}, California, United States",
            "format": "jsonv2",
            "addressdetails": 1,
            "limit": 1,
            "countrycodes": "us",
        }
    )
    request = Request(
        f"https://nominatim.openstreetmap.org/search?{query}",
        headers={"User-Agent": "TIF701-HousingPrediction/1.0 (educational project)"},
    )

    try:
        with urlopen(request, timeout=15) as response:
            results = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        raise RuntimeError(
            f"Layanan pencarian lokasi menolak permintaan (HTTP {error.code})."
        ) from error
    except (URLError, TimeoutError) as error:
        raise RuntimeError(
            "Tidak dapat menghubungi layanan pencarian lokasi. "
            "Periksa koneksi internet lalu coba lagi."
        ) from error
    except json.JSONDecodeError as error:
        raise RuntimeError(
            "Layanan pencarian lokasi mengirim respons yang tidak dapat dibaca."
        ) from error

    if not results:
        raise ValueError(
            f"Kota '{city}' tidak ditemukan. Periksa ejaan nama kota di California."
        )

    result = results[0]
    state = result.get("address", {}).get("state", "")
    latitude = float(result["lat"])
    longitude = float(result["lon"])
    if state.casefold() != "california" or not (
        32.0 <= latitude <= 42.5 and -125.0 <= longitude <= -114.0
    ):
        raise ValueError(
            f"Hasil '{city}' bukan lokasi yang dikenali di California. "
            "Masukkan nama kota di California."
        )

    return latitude, longitude


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model terlatih tidak ditemukan di {MODEL_PATH}. Jalankan train.py terlebih dahulu."
        )

    model = joblib.load(MODEL_PATH)
    city = input("Nama kota di California: ").strip()
    if not city:
        raise ValueError("Nama kota tidak boleh kosong.")

    latitude, longitude = lookup_city_coordinates(city)
    print(f"Koordinat perkiraan {city}: {latitude:.5f}, {longitude:.5f}")
    print("Masukkan data wilayah (gunakan titik untuk desimal):")
    values = {"Latitude": latitude, "Longitude": longitude}
    for feature, prompt in FEATURE_PROMPTS:
        values[feature] = float(input(f"{prompt}: "))

    features = pd.DataFrame([values], columns=FEATURE_ORDER)
    prediction = float(model.predict(features)[0]) * TARGET_SCALE_USD
    print(f"\nPerkiraan median nilai rumah per wilayah: ${prediction:,.2f}")
    print(
        "Catatan: ini perkiraan median nilai tingkat blok sensus di California, "
        "bukan harga rumah individual atau harga pasar terkini."
    )
    print("Pencarian lokasi menggunakan OpenStreetMap Nominatim.")


if __name__ == "__main__":
    main()
