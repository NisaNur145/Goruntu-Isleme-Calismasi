---
tags: [görüntü-işleme, opencv, video]
kaynak: OpenCV Bootcamp (courses.opencv.org), notebook 11_objectTracking
oluşturma: 2026-12-09
aliases: [Object Tracking, Tracker, Takip]
---

# Nesne Takibi (Object Tracking)

**Amaç:** Bir nesnenin **ilk karedeki** konumu verildiğinde, sonraki karelerde nerede olduğunu bulmak.

## Tespit (detection) ile farkı
| | Tespit (YOLO gibi) | Takip (tracker) |
|---|---|---|
| Ne yapar? | Her karede "ne var, nerede?" diye **sıfırdan** arar | İlk kutudan başlar, **bir sonraki karede nereye kaydı** diye bakar |
| Nesnenin türünü bilir mi? | Evet (araba, drone...) | Hayır, sadece "şu kutudaki şey" |
| Hız | Daha yavaş | Genelde çok hızlı |
| Kimlik | Kareler arası bağlantı yok | Aynı nesneyi kareler boyunca izler |

Gerçek sistemlerde **ikisi birlikte** kullanılır: YOLO arada bir tespit yapar, tracker aradaki karelerde hızlıca izler ve kimliği korur.

## İki model
Tracker'lar iki bilgiyi birleştirir:
- **Hareket modeli (motion model):** Nesne nereye gidiyor, ne hızla? → bir sonraki karede **nerede arayacağını** tahmin eder.
- **Görünüm modeli (appearance model):** Nesne neye benziyor? → aranan bölgede **nesneyi tanır**.

## OpenCV tracker'ları
| Tracker    | Not                                                                    |
| ---------- | ---------------------------------------------------------------------- |
| BOOSTING   | En eski, yavaş, artık pek kullanılmıyor                                |
| MIL        | BOOSTING'den iyi                                                       |
| KCF        | Hızlı, makul doğru                                                     |
| **CSRT**   | Daha **doğru** ama daha yavaş (notebook'ta seçilen)                    |
| TLD        | Nesne kısa süre **kaybolup (occlusion) geri gelince** toparlanabiliyor |
| MEDIANFLOW | Yavaş ve **tahmin edilebilir** hareketlerde iyi                        |
| GOTURN     | **Derin öğrenme** tabanlı, en doğru (model dosyası ister)              |
| MOSSE      | **En hızlı**                                                           |

Notebook'taki markdown'da "CRST" yazıyor, doğrusu **CSRT**.

## Kod akışı
```python
tracker = cv2.TrackerCSRT_create()

video = cv2.VideoCapture("race_car.mp4")
ok, frame = video.read()                 # 1. kare

bbox = (1300, 405, 160, 120)             # (x, y, genişlik, yükseklik)
# bbox = cv2.selectROI(frame, False)     # ya da fareyle seç
tracker.init(frame, bbox)                # 1 kare + 1 kutu ile başlat

while True:
    ok, frame = video.read()
    if not ok:
        break
    timer = cv2.getTickCount()
    ok, bbox = tracker.update(frame)     # yeni karede kutuyu bul
    fps = cv2.getTickFrequency() / (cv2.getTickCount() - timer)
    if ok:
        drawRectangle(frame, bbox)
    else:
        drawText(frame, "Tracking failure detected", (80, 140), (0, 0, 255))
    video_out.write(frame)
```
- `bbox` formatı **(x, y, w, h)**: sol üst köşe + boyut. `drawRectangle` bunu iki köşe noktasına çeviriyor: `(x, y)` ve `(x + w, y + h)`.
- `tracker.update` → `ok=False` ise nesne kaybedildi.
- FPS: `getTickCount` farkı / `getTickFrequency` → bir karenin kaç saniye sürdüğü.
- Video okuma / yazma → [[OpenCV Video İşlemleri]]

Test (sentetik video, sağa kayan kutu, 49 kare sonra beklenen x ≈ 216):
CSRT → 216, MOSSE → 215, KCF → 212. Üçü de takip etti.

## Colab kurulum hatası (benim karşılaştığım)
Notebook başta `numpy==1.26.4` ve `opencv-contrib-python==4.9.0.80` kuruyor → Colab'da `ModuleNotFoundError: No module named 'numpy.core'` hatası.

**Neden:** Colab Python 3.13 ve NumPy 2 kullanıyor. Eski NumPy 1.26 bu Python'a uymuyor, OpenCV 4.9 de NumPy 2'yi desteklemiyor.

**Çözüm:**
1. Runtime → **Disconnect and delete runtime** (temiz başla)
2. NumPy kurulum hücresini **çalıştırma** (NumPy'ye dokunma)
3. Sadece:
   ```python
   !pip uninstall -y opencv-python
   !pip install -q opencv-contrib-python
   ```
4. Runtime → **Restart session**, sonra devam et

Not: OpenCV 5'te **GOTURN yok**, diğer 7 tracker var (BOOSTING, TLD, MEDIANFLOW, MOSSE → `cv2.legacy` altında). GOTURN şart ise NumPy 2 destekli son 4.x sürümü: `opencv-contrib-python==4.10.0.84`.

> [!warning] Colab kuralı
> pip ile NumPy / OpenCV sürümü değiştirdikten sonra **mutlaka Restart session**. Yoksa eski modül bellekte kalır, garip import hataları çıkar.

> [!tip] Hava savunma bağlantısı
> Drone'u her karede YOLO ile aramak yavaş olabilir. YOLO tespit eder → tracker (CSRT / KCF) aradaki karelerde izler → kaybedilince (`ok=False`) YOLO tekrar arar. YOLOv11 kursunda **13. bölüm (Nesne Takip Uygulamaları)** bunun YOLO'lu hâli.

## MEDIANFLOW nasıl çalışır?
1. Kutunun içine bir **ızgara şeklinde noktalar** yerleştirir.
2. **Optical flow** (optik akış) ile her noktanın bir sonraki karede nereye kaydığını hesaplar.
3. Bütün noktaların kaymalarının **medyanını** (ortanca değerini) alır → kutu o kadar kaydırılır.
4. İleri-geri kontrol: noktayı ileri takip edip sonra geri takip eder. Başladığı yere dönmeyen noktalar güvenilmez sayılıp atılır.

**Neden medyan, ortalama değil?** Birkaç nokta yanlış takip edilse (örneğin arka plana kaysa) ortalamayı bozar, medyanı bozmaz.
Bu yüzden **yavaş ve tahmin edilebilir** harekette iyi; ani, hızlı harekette ve nesne kaybolunca zorlanır.

## Quiz özeti
- MEDIANFLOW nasıl çalışır? → **Optical flow ile keypoint'lerin hareketini tahmin eder, noktaların kaymasının medyanını alır.** (Otomatik tespit yapmaz, makine öğrenmesi / hazır sinir ağı kullanmaz. Sinir ağı kullanan GOTURN.)

İlgili: [[OpenCV Video İşlemleri]] · [[Özellik Eşleme ve Homografi]] · [[00 YOLOv11 - Ana Sayfa]]
