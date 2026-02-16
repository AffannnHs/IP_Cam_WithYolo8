# IP Cam Monitoring + YOLOv8

Aplikasi Python untuk menampilkan CCTV (HLS `.m3u8`) secara fullscreen, menjalankan deteksi objek real-time menggunakan Ultralytics YOLOv8, lalu menggambar bounding box di video.

![Demo](screenshots/Titik_Nol_KM_20260216_153616.jpg)

## Fitur

- Fullscreen window (OpenCV)
- Deteksi otomatis pakai GPU (CUDA) jika tersedia, kalau tidak pakai CPU
- Bisa ganti sumber CCTV dengan tombol `N`
- Jika stream offline/putus, tampilkan layar “CCTV OFFLINE” dan bisa pindah CCTV
- Deteksi hanya kelas tertentu (default: person/kendaraan)

## Kebutuhan

- Python 3.9+ (disarankan)
- OpenCV
- Ultralytics
- Torch (CPU atau CUDA)

## Instalasi

Buat virtual environment (opsional tapi disarankan):

```bash
python -m venv .venv
```

Aktifkan:

- Windows PowerShell

```bash
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install ultralytics opencv-python torch
```

Catatan:

- Torch untuk CUDA biasanya butuh command khusus sesuai versi CUDA. Kalau `torch.cuda.is_available()` masih `False`, install Torch versi CUDA dari instruksi resmi PyTorch.
- Model `yolov8n.pt` akan diunduh otomatis oleh Ultralytics saat pertama kali dijalankan (jika belum ada).

## Menjalankan

```bash
python main.py
```

## Kontrol

- `N` : Next CCTV (pindah ke sumber berikutnya)
- `Q` : Quit

## Konfigurasi

Semua konfigurasi ada di [main.py](main.py):

- **Daftar CCTV**: edit list `SOURCES` (nama + url `.m3u8`)
- **Model**: `MODEL_NAME = "yolov8n.pt"`
- **Kelas yang dideteksi**: `TARGET_CLASSES = [0, 1, 2, 3, 5, 7]`
- **Confidence & ukuran input**: `conf=0.35`, `imgsz=1280`

## Troubleshooting

- Jika video sering freeze saat connect, app sudah memaksa timeout OpenCV FFmpeg 5 detik lewat `OPENCV_FFMPEG_CAPTURE_OPTIONS`.
- Jika window fullscreen mengganggu, nonaktifkan baris fullscreen pada `cv2.setWindowProperty(...)`.

## Lisensi

MIT License — lihat [LICENSE](LICENSE).
