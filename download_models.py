"""Download the pretrained files required by the optional webcam features."""

from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

MODEL_DIR = Path(__file__).resolve().parent / "data" / "models"
MODEL_URLS = {
    "fer2013_mini_XCEPTION.110-0.65.hdf5": (
        "https://raw.githubusercontent.com/oarriaga/face_classification/master/"
        "trained_models/emotion_models/fer2013_mini_XCEPTION.110-0.65.hdf5", 100_000
    ),
    "age_deploy.prototxt": (
        "https://raw.githubusercontent.com/spmallick/learnopencv/master/AgeGender/age_deploy.prototxt", 1_000
    ),
    "age_net.caffemodel": (
        "https://raw.githubusercontent.com/GilLevi/AgeGenderDeepLearning/master/models/age_net.caffemodel", 1_000_000
    ),
    "gender_deploy.prototxt": (
        "https://raw.githubusercontent.com/spmallick/learnopencv/master/AgeGender/gender_deploy.prototxt", 1_000
    ),
    "gender_net.caffemodel": (
        "https://raw.githubusercontent.com/GilLevi/AgeGenderDeepLearning/master/models/gender_net.caffemodel", 1_000_000
    ),
}


def download_file(name, url, minimum_size):
    destination = MODEL_DIR / name
    if destination.is_file() and destination.stat().st_size >= minimum_size:
        print(f"Already present: {name}")
        return

    temporary = destination.with_name(destination.name + ".download")
    print(f"Downloading {name} ...")
    try:
        request = Request(url, headers={"User-Agent": "FaceRecognitionGUI/1.0"})
        with urlopen(request, timeout=60) as response, temporary.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        if temporary.stat().st_size < minimum_size:
            raise RuntimeError(f"Downloaded file is too small ({temporary.stat().st_size} bytes).")
        temporary.replace(destination)
    except (OSError, URLError, RuntimeError) as exc:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Could not download {name} from {url}: {exc}") from exc
    print(f"Saved {destination} ({destination.stat().st_size:,} bytes)")


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for filename, (url, minimum_size) in MODEL_URLS.items():
        download_file(filename, url, minimum_size)
    print("Model setup complete. Restart the app and open Emotion or Age & Gender again.")


if __name__ == "__main__":
    main()
