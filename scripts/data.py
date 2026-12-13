import gzip
import json
import shutil
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen


PUBLIC_URL = "https://disk.yandex.ru/d/j5Z5loitHyjUjg"
API_URL = "https://cloud-api.yandex.net/v1/disk"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def get_json(url: str) -> dict:
    with urlopen(url) as response:
        return json.load(response)


def unpack_gzip(path: Path) -> None:
    unpacked_path = path.with_suffix("")
    if not unpacked_path.exists():
        print(f"Unpacking {path.name}...")
        with gzip.open(path, "rb") as source, unpacked_path.open("wb") as output:
            shutil.copyfileobj(source, output)
    path.unlink()


def main() -> None:
    params = urlencode({"public_key": PUBLIC_URL})
    files = get_json(f"{API_URL}/public/resources?{params}")["_embedded"]["items"]
    DATA_DIR.mkdir(exist_ok=True)

    for item in files:
        destination = DATA_DIR / item["name"]
        if destination.suffix == ".gz" and destination.with_suffix("").exists():
            destination.unlink(missing_ok=True)
            continue

        if not destination.exists() or destination.stat().st_size != item["size"]:
            params = urlencode({"public_key": PUBLIC_URL, "path": item["path"]})
            download_url = get_json(f"{API_URL}/public/resources/download?{params}")["href"]
            print(f"Downloading {item['name']}...")
            with urlopen(download_url) as response, destination.open("wb") as output:
                shutil.copyfileobj(response, output)
            print(f"Saved to {destination}")

        if destination.suffix == ".gz":
            unpack_gzip(destination)


if __name__ == "__main__":
    main()
