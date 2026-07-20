import os
import urllib.request
import shutil

EASYOCR_DIR = r"D:\Document_Based_Chatbot\offline_chatbot\local_models\easyocr_models"
os.makedirs(EASYOCR_DIR, exist_ok=True)

models = {
    "craft_mlt_25k.pth": "https://github.com/JaidedAI/EasyOCR/releases/download/pre-v1.1.6/craft_mlt_25k.zip",
    "english_g2.pth": "https://github.com/JaidedAI/EasyOCR/releases/download/v1.3/english_g2.zip",
    "devanagari.pth": "https://github.com/JaidedAI/EasyOCR/releases/download/v1.3/devanagari.zip"
}

import zipfile
import io

for model_name, url in models.items():
    dest_path = os.path.join(EASYOCR_DIR, model_name)
    if not os.path.exists(dest_path):
        print(f"Downloading {model_name}...")
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req) as resp:
                with zipfile.ZipFile(io.BytesIO(resp.read())) as z:
                    z.extractall(EASYOCR_DIR)
            print(f"Successfully downloaded and extracted {model_name}")
        except Exception as e:
            print(f"Error downloading {model_name}: {e}")
            # Try copying from user's cache if download fails
            cache_path = os.path.join(os.path.expanduser("~"), ".EasyOCR", "model", model_name)
            if os.path.exists(cache_path):
                shutil.copy(cache_path, dest_path)
                print(f"Copied {model_name} from cache.")
    else:
        print(f"{model_name} already exists.")

print("EasyOCR offline models setup complete.")
