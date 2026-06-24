import cv2
import numpy as np
import torch
import os
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer
try:
    from gfpgan import GFPGANer
    GFPGAN_AVAILABLE = True
except ImportError:
    GFPGAN_AVAILABLE = False

# Konfigurasi
MODEL_CONFIG = {
    'RealESRGAN_x4plus': {
        'url': 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth',
        'min_size_mb': 60
    },
    'GFPGANv1.4': {
        'url': 'https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth',
        'min_size_mb': 340
    }
}

def robust_download(model_name, save_dir):
    config = MODEL_CONFIG[model_name]
    url = config['url']
    min_size = config['min_size_mb']
    save_path = os.path.join(save_dir, f'{model_name}.pth')
    
    # Jika file ada, cek validitasnya
    if os.path.exists(save_path):
        file_size_mb = os.path.getsize(save_path) / (1024 * 1024)
        if file_size_mb < min_size:
            print(f"[WARNING] File {model_name} rusak ({file_size_mb:.1f}MB < {min_size}MB). Hapus & Unduh ulang...")
            os.remove(save_path)
        else:
            print(f"[INFO] Model {model_name} ditemukan dan valid.")
            return save_path

    # Jika file tidak ada, download
    print(f"[INFO] Mengunduh {model_name}... (Ini mungkin lama jika koneksi lambat)")
    print(f"[TIP] Jika terlalu lama, tekan Ctrl+C dan unduh manual dari: {url}")
    try:
        torch.hub.download_url_to_file(url, save_path, progress=True)
    except Exception as e:
        print(f"[ERROR] Download gagal: {e}")
        return None
    
    return save_path

def auto_gamma_correction(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mid = 0.5
    mean = np.mean(gray) / 255.0
    if mean == 0: mean = 0.01
    gamma = np.log(mid) / np.log(mean)
    if gamma > 2.5: gamma = 2.5
    if gamma < 0.5: gamma = 0.5
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table), gamma

def unsharp_mask(image, sigma=1.0, strength=0.5):
    blurred = cv2.GaussianBlur(image, (0, 0), sigma)
    sharpened = cv2.addWeighted(image, 1.0 + strength, blurred, -strength, 0)
    return sharpened

def enhance_cctv_image(input_path, output_path, use_gpu=False):
    device = torch.device('cuda' if (use_gpu and torch.cuda.is_available()) else 'cpu')
    print(f"[INFO] Mode Proses: {str(device).upper()}")

    img = cv2.imread(input_path, cv2.IMREAD_COLOR)
    if img is None:
        print(f"[ERROR] Gambar tidak ditemukan: {input_path}")
        return

    # 1. Pre-processing
    print("[INFO] Tahap 1: Analisis Pencahayaan...")
    img_gamma, _ = auto_gamma_correction(img)
    lab = cv2.cvtColor(img_gamma, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    img_processed = cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)

    # 2. Upscale
    weights_dir = 'weights'
    if not os.path.exists(weights_dir): os.makedirs(weights_dir)

    model_path_sr = robust_download('RealESRGAN_x4plus', weights_dir)
    if not model_path_sr: return

    print("[INFO] Tahap 2: Upscaling AI...")
    model_sr = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
    upsampler = RealESRGANer(
        scale=4, model_path=model_path_sr, model=model_sr,
        tile=0, tile_pad=10, pre_pad=0, half=False, device=device
    )
    try:
        img_upscaled, _ = upsampler.enhance(img_processed, outscale=4)
    except Exception as e:
        print(f"[ERROR] Upscale gagal: {e}")
        return

    # 3. Face Restoration
    final_img = img_upscaled
    if GFPGAN_AVAILABLE:
        print("[INFO] Tahap 3: Face Restoration...")
        model_path_face = robust_download('GFPGANv1.4', weights_dir)
        if model_path_face:
            try:
                restorer = GFPGANer(
                    model_path=model_path_face, upscale=1, arch='clean',
                    channel_multiplier=2, bg_upsampler=None, device=device
                )
                _, _, restored_img = restorer.enhance(img_upscaled, has_aligned=False, paste_back=True)
                final_img = cv2.addWeighted(restored_img, 0.6, img_upscaled, 0.4, 0)
                print("       -> Wajah diperbaiki.")
            except Exception as e:
                print(f"[WARNING] GFPGAN skip: {e}")

    # 4. Sharpening
    print("[INFO] Tahap 4: Final Sharpening...")
    final_img = unsharp_mask(final_img, sigma=1.0, strength=0.3)

    # Simpan (Bug fix di sini)
    cv2.imwrite(output_path, final_img)
    print(f"\n[SUCCESS] PROSES SELESAI.")
    print(f"Gambar hasil disimpan di: {output_path}")

if __name__ == "__main__":
    INPUT_FILE = 'cctv_blur.jpg'
    OUTPUT_FILE = 'cctv_hasil_final_clear.jpg'
    enhance_cctv_image(INPUT_FILE, OUTPUT_FILE, use_gpu=False)