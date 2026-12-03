---
tags: [görüntü-işleme, opencv, kod]
---

# OpenCV Video İşlemleri

Video = arka arkaya dizilmiş kareler (frame), yani matrisler.
- `cv2.VideoCapture`: video / kamera **okur**
- `cv2.VideoWriter`: kareleri video dosyasına **yazar**

## VideoWriter
```python
import cv2

cap = cv2.VideoCapture(0)   # 0 = webcam
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter("cikti.mp4", fourcc, 30.0, (w, h))
#                     dosya adı   codec  fps   (genişlik, yükseklik)

if not out.isOpened():
    print("VideoWriter açılamadı, codec/uzantıyı kontrol et")

while True:
    ok, frame = cap.read()
    if not ok:
        break
    out.write(frame)
    cv2.imshow("kamera", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()          # unutursan dosya bozuk kalabilir
cv2.destroyAllWindows()
```

**FourCC + uzantı eşleşmeleri:** `"mp4v"` ↔ `.mp4`, `"XVID"` ↔ `.avi`, `"MJPG"` ↔ `.avi`
**FPS:** Gerçek hızdan farklı verilirse video hızlı ya da ağır çekim oynar.

> [!warning] Sık hatalar
> 1. **Boyut sırası ters:** `frame.shape` = `(yükseklik, genişlik, kanal)`, VideoWriter `(genişlik, yükseklik)` ister. Boyut uymazsa OpenCV **hata vermez**, kareyi sessizce atlar → 0 KB'lık dosya.
> 2. **Tek kanallı (gri / threshold) kare:** VideoWriter varsayılan olarak 3 kanal bekler:
>    `cv2.VideoWriter(..., isColor=False)` ya da `cv2.cvtColor(kare, cv2.COLOR_GRAY2BGR)`
> 3. **`isOpened()` kontrolü yok:** Codec yoksa yine sessizce başarısız olur.

## Kamera filtre kodu (kurstan)
Tuşlarla filtre değiştiren canlı kamera: **P** normal, **B** blur (13×13), **C** Canny (80/150), **F** köşe tespiti (`goodFeaturesToTrack`, yeşil çemberler), **Q / Esc** çıkış.

Çalışması için:
- `pip install opencv-python` (**headless** sürümde `imshow` / `namedWindow` çalışmaz). Kontrol: `pip list | findstr opencv`
- Kamerayı Teams / Zoom / Discord kullanıyorsa önce onları kapat.

Düzeltmeler:
```python
# 1) Komut satırı argümanı string gelir: "1" → video dosyası sanılır
if len(sys.argv) > 1:
    s = sys.argv[1]
    if s.isdigit():
        s = int(s)

# 2) Kamera açılmazsa sessizce kapanmasın
source = cv2.VideoCapture(s)            # Windows'ta yavaşsa: cv2.VideoCapture(s, cv2.CAP_DSHOW)
if not source.isOpened():
    print("Kamera açılamadı")
    sys.exit()

# 3) Pencere X ile kapatılınca döngü de bitsin (döngü sonuna)
if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
    break
```

## Hava savunma işinde
Döngü içinde kareyi işle (threshold, YOLO tespiti, kutu çizimi) → `out.write()` ile kaydet → hocaya / takıma demo videosu.

İlgili: [[Kenar Tespiti]], [[Thresholding]]
