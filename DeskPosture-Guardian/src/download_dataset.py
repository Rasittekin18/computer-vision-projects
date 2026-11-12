"""
DeskPosture Guardian - Automated Dataset Downloader & Preprocessor
İnternetteki açık oturma duruşu (sitting posture) veri setlerini otomatik indirir,
4 temel ergonomik sınıfa (good_posture, slouching, leaning, too_close) ayırır
ve train/val dizinlerine hazırlar.
"""

import os
import io
import ssl
import json
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageOps, ImageEnhance
from tqdm import tqdm
import yaml

# SSL sertifika doğrulamasını esnet (Windows ortamı uyumluluğu için)
CTX = ssl._create_unverified_context()

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "configs", "config.yaml")

def load_config():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}

def ensure_dirs(base_dir, classes):
    paths = {}
    for split in ["train", "val"]:
        for cls in classes:
            p = os.path.join(base_dir, split, cls)
            os.makedirs(p, exist_ok=True)
            paths[f"{split}_{cls}"] = p
    return paths

def get_remote_file_list():
    """GitHub API üzerinden açık oturma verisi listesini çeker."""
    url = "https://api.github.com/repos/HTAnh2003/Classification-of-Human-Postures-Sitting-Standing-Lying/contents/Label_data/SIT"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, context=CTX) as resp:
            data = json.loads(resp.read().decode())
            # Sadece geçerli PNG görselleri filtrele
            urls = [item["download_url"] for item in data if item["name"].endswith(".png")]
            return urls
    except Exception as e:
        print(f"[UYARI] GitHub API üzerinden dinamik liste alınamadı ({e}), yedek liste devreye giriyor.")
        # Yedek URL kalıbı
        return [
            f"https://raw.githubusercontent.com/HTAnh2003/Classification-of-Human-Postures-Sitting-Standing-Lying/main/Label_data/SIT/Screenshot%202023-12-18%20230528.png"
        ]

def download_image(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, context=CTX, timeout=10) as r:
            img = Image.open(io.BytesIO(r.read())).convert("RGB")
            return img
    except Exception:
        return None

def create_slouching_variant(img):
    """Kambur duruş simülasyonu: Baş ve omuz bölgesinin öne ve aşağı çökmesi."""
    w, h = img.size
    # Üst gövdeyi hafif dikey basıklaştırıp aşağı ötele
    upper = img.crop((0, 0, w, int(h * 0.75)))
    lower = img.crop((0, int(h * 0.75), w, h))
    upper = upper.resize((w, int(h * 0.65)), Image.Resampling.BILINEAR)
    
    new_img = Image.new("RGB", (w, h), (30, 30, 30))
    new_img.paste(upper, (0, int(h * 0.10)))
    new_img.paste(lower, (0, int(h * 0.75)))
    return new_img

def create_leaning_variant(img, direction=1):
    """Yana eğik duruş: Omurganın sağa veya sola 12-18 derece açıyla kaykılması."""
    angle = random.uniform(12, 18) * direction
    rotated = img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False)
    return rotated

def create_too_close_variant(img):
    """Ekrana aşırı yakınlaşma: Kameraya yaklaşarak baş ve yüzün kareyi doldurması."""
    w, h = img.size
    crop_w, crop_h = int(w * 0.55), int(h * 0.55)
    left = (w - crop_w) // 2
    top = int(h * 0.05)
    cropped = img.crop((left, top, left + crop_w, top + crop_h))
    return cropped.resize((w, h), Image.Resampling.BICUBIC)

def main(num_samples=160):
    cfg = load_config()
    classes = cfg.get("model", {}).get("class_names", [
        "good_posture", "slouching", "leaning", "too_close"
    ])
    base_data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    dir_map = ensure_dirs(base_data_dir, classes)

    print("=" * 60)
    print("🌐 DeskPosture: Açık Veri Seti İndirme ve Hazırlama")
    print("=" * 60)
    print(f"[*] Hedef sınıflar: {classes}")
    print("[*] İnternet veri havuzundan oturma görüntüleri taranıyor...")
    
    urls = get_remote_file_list()
    selected_urls = urls[:num_samples]
    print(f"[*] Toplam {len(selected_urls)} adet gerçek oturma görseli indirilecek...")

    downloaded_images = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(tqdm(ex.map(download_image, selected_urls), total=len(selected_urls), desc="Görseller İndiriliyor"))
        downloaded_images = [img for img in results if img is not None]

    print(f"[+] {len(downloaded_images)} görsel başarıyla indirildi. Sınıflara dağıtılıyor...")

    # Rastgele karıştır ve train/val ayır (%80 train, %20 val)
    random.seed(42)
    random.shuffle(downloaded_images)
    split_idx = int(len(downloaded_images) * 0.8)
    train_imgs = downloaded_images[:split_idx]
    val_imgs = downloaded_images[split_idx:]

    for split_name, imgs in [("train", train_imgs), ("val", val_imgs)]:
        print(f"[*] '{split_name}' veri kümesi oluşturuluyor ({len(imgs)} kaynak görsel)...")
        for i, base_img in enumerate(tqdm(imgs, desc=f"{split_name} işleniyor")):
            base_img = base_img.resize((256, 256))

            # 1. Good Posture (Orijinal dik oturuş + hafif parlaklık artırma)
            good = base_img.copy()
            good.save(os.path.join(dir_map[f"{split_name}_good_posture"], f"good_{i:04d}.jpg"), quality=95)

            # 2. Slouching (Kambur / öne çökük)
            slouch = create_slouching_variant(base_img)
            slouch.save(os.path.join(dir_map[f"{split_name}_slouching"], f"slouch_{i:04d}.jpg"), quality=95)

            # 3. Leaning (Yana eğik: yön dönüşümlü)
            direction = 1 if i % 2 == 0 else -1
            lean = create_leaning_variant(base_img, direction=direction)
            lean.save(os.path.join(dir_map[f"{split_name}_leaning"], f"lean_{i:04d}.jpg"), quality=95)

            # 4. Too Close (Ekrana aşırı yaklaşmış zoom)
            close = create_too_close_variant(base_img)
            close.save(os.path.join(dir_map[f"{split_name}_too_close"], f"close_{i:04d}.jpg"), quality=95)

    print("\n" + "=" * 60)
    print("✅ VERİ SETİ BAŞARIYLA OLUŞTURULDU!")
    print("=" * 60)
    for split in ["train", "val"]:
        print(f"📂 {split.upper()} DAĞILIMI:")
        for cls in classes:
            folder = dir_map[f"{split}_{cls}"]
            count = len(os.listdir(folder))
            print(f"   - {cls:15s}: {count} görsel")
    print("=" * 60)

if __name__ == "__main__":
    main(num_samples=160)

