import cv2
import torch
from ultralytics import YOLO
import time
import os

# --- SETTING AGAR TIDAK FREEZE (PENTING!) ---
# Paksa OpenCV timeout jika 5 detik tidak ada respon
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "timeout;5000"

# --- DAFTAR SUMBER CCTV KAMU ---
SOURCES = [
    {"nama": "Malioboro DPRD", "url": "https://cctvjss.jogjakota.go.id/malioboro/Malioboro_4_Depan_DPRD.stream/playlist.m3u8"},
    {"nama": "Simpang Tugu", "url": "https://cctvjss.jogjakota.go.id/malioboro/Malioboro_3_Depan_Dispar.stream/playlist.m3u8"},
    {"nama": "Titik Nol KM", "url": "https://cctvjss.jogjakota.go.id/malioboro/Malioboro_2_Depan_Toko_Subur.stream/playlist.m3u8"}
]

MODEL_NAME = "yolov8n.pt"
TARGET_CLASSES = [0, 1, 2, 3, 5, 7]

def main():
    # Cek GPU
    device = 0 if torch.cuda.is_available() else 'cpu'
    print(f"Device: {torch.cuda.get_device_name(0) if device==0 else 'CPU'}")
    
    model = YOLO(MODEL_NAME)

    current_idx = 0
    window_name = "CCTV Monitoring"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def open_camera(index):
        data = SOURCES[index]
        print(f"\n[MENCOBA CONNECT] {data['nama']}...")
        print(f"URL: {data['url']}")
        
        cap = cv2.VideoCapture(data['url'])
        
        # Cek apakah berhasil dibuka
        if not cap.isOpened():
            print(f"[GAGAL] {data['nama']} tidak bisa dibuka/offline.")
            return None, data['nama']
            
        print(f"[BERHASIL] Terhubung ke {data['nama']}")
        return cap, data['nama']

    # Buka kamera pertama
    cap, cctv_name = open_camera(current_idx)

    while True:
        # Jika kamera gagal/None (link mati), tampilkan layar hitam & tunggu tombol N
        if cap is None or not cap.isOpened():
            blank_screen = torch.zeros((720, 1280, 3), dtype=torch.uint8).numpy()
            cv2.putText(blank_screen, f"CCTV OFFLINE: {SOURCES[current_idx]['nama']}", (50, 360), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.putText(blank_screen, "Tekan 'N' untuk Ganti CCTV Lain", (50, 400), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1)
            cv2.imshow(window_name, blank_screen)
            
            key = cv2.waitKey(100) & 0xFF
            if key == ord('n'):
                current_idx = (current_idx + 1) % len(SOURCES)
                cap, cctv_name = open_camera(current_idx)
            elif key == ord('q'):
                break
            continue

        # Baca Frame
        success, frame = cap.read()
        
        # Jika stream putus di tengah jalan
        if not success:
            print("[BUFFERING] Stream terputus, mencoba reconnect...")
            cap.release()
            cap, cctv_name = open_camera(current_idx)
            time.sleep(1) # Beri jeda biar gak spam
            continue

        # Deteksi AI
        results = model(frame, classes=TARGET_CLASSES, conf=0.35, imgsz=1280, device=device, verbose=False)

        # Visualisasi (Kotak Tipis & Font Kecil)
        annotated_frame = results[0].plot(labels=True, conf=False, line_width=1, font_size=1)
        
        # Info Nama CCTV
        cv2.putText(annotated_frame, f"CAM: {cctv_name} (N: Next)", (20, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        cv2.imshow(window_name, annotated_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('n'): # Ganti CCTV
            print("Ganti CCTV...")
            current_idx = (current_idx + 1) % len(SOURCES)
            cap.release()
            cap, cctv_name = open_camera(current_idx)
        elif key == ord('q'): # Keluar
            break

    if cap: cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()