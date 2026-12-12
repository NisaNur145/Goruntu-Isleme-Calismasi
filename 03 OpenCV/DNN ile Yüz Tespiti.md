---
tags: [görüntü-işleme, opencv, derin-öğrenme, nesne-tespiti]
kaynak: OpenCV Bootcamp (courses.opencv.org), ders 12 (Face Detection)
oluşturma: 2026-12-09
aliases: [Yüz Tespiti, Face Detection, cv2.dnn]
---

# DNN ile Yüz Tespiti

Kameradan gelen görüntüde **hazır eğitilmiş bir derin öğrenme modeliyle** yüzleri bulup kutu içine alan kod. OpenCV'nin `dnn` modülü, PyTorch/TensorFlow kurmadan hazır modelleri çalıştırmayı sağlıyor.

**Model:** ResNet-10 tabanlı **SSD** (Single Shot Detector), Caffe formatında, 300×300 giriş.
SSD de YOLO gibi "tek bakışta" tespit yapan bir model ([[CNN Katmanları]]).

## 1. Kaynağı seç
```python
s = 0
if len(sys.argv) > 1:
    s = sys.argv[1]
source = cv2.VideoCapture(s)
```
- `0` = bilgisayarın **kamerası**
- Terminalden `python yuz.py video.mp4` diye çalıştırırsan `sys.argv[1]` = `"video.mp4"` → videodan okur.

> [!warning] Küçük hata
> `sys.argv[1]` her zaman **string**. `python yuz.py 1` yazarsan `"1"` adında bir **dosya** arar, 1 numaralı kamerayı açmaz. Düzeltme: `s = int(arg) if arg.isdigit() else arg`

## 2. Modeli yükle
```python
net = cv2.dnn.readNetFromCaffe("deploy.prototxt",
                               "res10_300x300_ssd_iter_140000_fp16.caffemodel")
```
| Dosya | İçinde ne var? |
|---|---|
| `deploy.prototxt` | Ağın **mimarisi**: katmanlar, sırası (metin dosyası) |
| `.caffemodel` | Eğitilmiş **ağırlıklar** (`fp16` = 16 bit float, yarı boyut) |

Mimari + ağırlık = çalışan model ([[Eğitim ve Çıkarım]]: burada sadece **çıkarım** yapılıyor).

## 3. Model parametreleri
```python
in_width, in_height = 300, 300        # model 300×300 bekliyor
mean = [104, 117, 123]                # B, G, R ortalamaları
conf_threshold = 0.7                  # %70'ten emin değilse çizme
```
- `mean`: Model eğitilirken her pikselden bu ortalamalar çıkarılmış. Aynı ön işlemi burada da yapmak **zorunlu** ([[Veri Tipi ve Normalleştirme]]).
- `conf_threshold`: YOLO'daki `conf` ile aynı fikir ([[Non-Maximum Suppression#YOLOv11'de kullanımı|conf]]).

## 4. Döngü
```python
while cv2.waitKey(1) != 27:           # 27 = ESC tuşu
    has_frame, frame = source.read()
    if not has_frame:
        break
    frame = cv2.flip(frame, 1)        # ayna görüntüsü (selfie gibi)
```
→ [[OpenCV Video İşlemleri]]

## 5. Blob oluştur ve modeli çalıştır
```python
blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), mean, swapRB=False, crop=False)
net.setInput(blob)
detections = net.forward()
```
`blobFromImage` modele vermeden önceki **bütün ön işlemi** tek satırda yapıyor ([[Blob|blob nedir?]]):
| Parametre | Yaptığı |
|---|---|
| `1.0` | Ölçek (piksellerle çarp; burada değiştirme) |
| `(300, 300)` | **Yeniden boyutlandır** ([[Yeniden Boyutlandırma ve İnterpolasyon]]) |
| `mean` | Her kanaldan ortalamayı **çıkar** |
| `swapRB=False` | BGR'yi RGB'ye **çevirme**, çünkü model zaten BGR ile eğitilmiş |
| `crop=False` | Kırpma, direkt sıkıştır |

Sonuç 4 boyutlu: **(1, 3, 300, 300)** = (batch, kanal, yükseklik, genişlik) → [[HWC ve CHW]] (NCHW).

## 6. Çıktıyı oku
`detections` şekli: **(1, 1, N, 7)** → N tane tespit, her biri 7 sayı:

| İndeks | Anlamı |
|---|---|
| 0 | Resim no (batch içinde) |
| 1 | Sınıf (tek sınıf: yüz) |
| **2** | **Güven puanı** |
| **3, 4** | Sol üst köşe (x, y) |
| **5, 6** | Sağ alt köşe (x, y) |

```python
for i in range(detections.shape[2]):           # N tespit üzerinde dön
    confidence = detections[0, 0, i, 2]
    if confidence > conf_threshold:
        x1 = int(detections[0, 0, i, 3] * frame_width)
        y1 = int(detections[0, 0, i, 4] * frame_height)
        x2 = int(detections[0, 0, i, 5] * frame_width)
        y2 = int(detections[0, 0, i, 6] * frame_height)
```
Koordinatlar **0–1 arası** (normalize) geliyor → resmin genişlik / yüksekliğiyle çarpıp piksele çeviriyoruz. Bu sayede model 300×300'de çalışsa bile kutu orijinal kareye doğru oturuyor.

SSD'nin son katmanı NMS'i zaten kendisi yapıyor, kodda ayrıca NMS yok ([[Non-Maximum Suppression]]).

## 7. Çiz
```python
cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0))          # yeşil kutu
label = "Confidence: %.4f" % confidence
label_size, base_line = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
cv2.rectangle(frame, (x1, y1 - label_size[1]), (x1 + label_size[0], y1 + base_line),
              (255, 255, 255), cv2.FILLED)                      # beyaz arka plan
cv2.putText(frame, label, (x1, y1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0))
```
`getTextSize`: yazının kaç piksel yer kaplayacağını ölçer → arkasına tam o boyutta beyaz kutu çizilir, yazı okunur olur.

## 8. Çıkarım süresi
```python
t, _ = net.getPerfProfile()                                    # süre, tick cinsinden
label = "Inference time: %.2f ms" % (t * 1000.0 / cv2.getTickFrequency())
```
Tick → saniye için `getTickFrequency()`'ye böl, × 1000 → milisaniye. [[Nesne Takibi]]'ndeki FPS hesabıyla aynı mantık.

## Çalıştırma notu
`cv2.imshow` pencere açtığı için bu kod **Colab'da değil, kendi bilgisayarında** (VS Code / terminal) çalışır. Kamera erişimi de yerel bilgisayar ister.

> [!tip] YOLO bağlantısı
> Akış YOLO ile birebir aynı: **ön işleme → modeli çalıştır → güven eşiğiyle filtrele → koordinatları piksele çevir → çiz**. Ultralytics bunların hepsini `model.predict()` içinde yapıyor; burada adımları tek tek görüyoruz.

## Quiz özeti
- `cv2.flip(img, 1)` ile aynı sonucu veren? → **`img[:, ::-1, :]`** (yatay aynalama)

Resim **(yükseklik, genişlik, kanal)** = (H, W, C) ([[HWC ve CHW]]). `::-1` hangi eksene yazılırsa o eksen ters çevrilir:
| Dilimleme | Ters çevrilen eksen | Sonuç | Eşdeğeri |
|---|---|---|---|
| `img[:, ::-1, :]` | Genişlik (W) | **Sağ ↔ sol** | `cv2.flip(img, 1)` |
| `img[::-1, :, :]` | Yükseklik (H) | Baş aşağı | `cv2.flip(img, 0)` |
| `img[:, :, ::-1]` | Kanal (C) | BGR → RGB, renk değişir | `cvtColor(..., BGR2RGB)` |
| `img[:, :1, :]` | — | Sadece ilk sütun (1 piksel genişlik) | — |

`cv2.flip(img, -1)` = iki eksen birden = `img[::-1, ::-1, :]` (180° döndürme)

İlgili: [[Nesne Takibi]] · [[OpenCV Video İşlemleri]] · [[CNN Katmanları]] · [[00 YOLOv11 - Ana Sayfa]]
