---
tags: [görüntü-işleme, opencv, derin-öğrenme, nesne-tespiti]
kaynak: OpenCV Bootcamp (courses.opencv.org), notebook 13_tf_object_detection
oluşturma: 2026-12-12
aliases: [Object Detection, SSD MobileNet, TensorFlow nesne tespiti]
---

# DNN ile Nesne Tespiti (TensorFlow SSD-MobileNet)

[[DNN ile Yüz Tespiti]]'nin genişletilmiş hâli: bu sefer tek sınıf (yüz) değil, **80 farklı nesne** (insan, araba, bisiklet, top...) tespit ediliyor. Akış neredeyse aynı.

![[ssd_mobilenet_sokak.png]]
*Sokak resminde insan, araba, bisiklet, trafik ışığı tespitleri.*

## Model
- **Mimari:** SSD (Single Shot MultiBox Detector) + **MobileNet** gövde
  - MobileNet: telefon gibi zayıf cihazlar için tasarlanmış **hafif** bir CNN ([[CNN Katmanları]])
  - SSD: tek bakışta kutu + sınıf tahmini (YOLO gibi)
- **Çerçeve:** TensorFlow
- **Eğitildiği veri:** **COCO** (YOLO'nun hazır ağırlıklarının da eğitildiği veri seti)

## Yüz tespitiyle farkları
| | [[DNN ile Yüz Tespiti\|Yüz tespiti]] | Bu ders |
|---|---|---|
| Çerçeve | Caffe | **TensorFlow** |
| Yükleme | `readNetFromCaffe(prototxt, caffemodel)` | `readNetFromTensorflow(pb, pbtxt)` |
| Sınıf | 1 (yüz) | **80** (COCO) → `classId` önemli |
| `mean` | (104, 117, 123) | **(0, 0, 0)** — ortalama çıkarılmıyor |
| `swapRB` | False (model BGR ile eğitilmiş) | **True** (TensorFlow modeli **RGB** ile eğitilmiş) |
| Giriş | 300×300 | 300×300 |

> [!important] Ön işleme modele göre değişir
> `mean` ve `swapRB` gibi değerler keyfi değil: **model nasıl eğitildiyse** öyle verilmeli. Yanlış verirsen kod hata vermez ama tespitler kötüleşir. Yeni bir model kullanırken ilk bakılacak şey bu.

## 1. Sınıf isimleri
```python
with open("coco_class_labels.txt") as fp:
    labels = fp.read().split("\n")
# ['unlabeled', 'person', 'bicycle', 'car', ...]
```
Model sınıfı **sayı** olarak verir (`classId`). Bu liste sayıyı isme çevirir: `labels[1]` = `'person'`.

> [!note] Neden 80 sınıf ama listede ~90 isim var?
> COCO'nun orijinal ID'leri 1–90 arası, ama aradaki bazı ID'ler (`street sign`, `hat`, `shoe` gibi) **hiç kullanılmamış**. Liste bu boşlukları da tutuyor ki `labels[classId]` doğrudan doğru ismi versin. `0` = `unlabeled` (arka plan).

## 2. Modeli yükle
```python
modelFile  = "models/ssd_mobilenet_v2_coco_2018_03_29/frozen_inference_graph.pb"
configFile = "models/ssd_mobilenet_v2_coco_2018_03_29.pbtxt"
net = cv2.dnn.readNetFromTensorflow(modelFile, configFile)
```
| Dosya | İçinde ne var? |
|---|---|
| `frozen_inference_graph.pb` | **Ağırlıklar + hesaplama grafiği** ("frozen" = eğitim kısımları atılmış, sadece çıkarım için) |
| `.pbtxt` | OpenCV'nin modeli anlaması için **metin hâlinde yapı** (`tf_text_graph_ssd.py` ile `.pb`'den üretiliyor) |

## 3. Tespit
```python
def detect_objects(net, im, dim=300):
    blob = cv2.dnn.blobFromImage(im, 1.0, size=(dim, dim), mean=(0, 0, 0), swapRB=True, crop=False)
    net.setInput(blob)
    return net.forward()
```
Blob hazırlama → [[Blob]]. Çıktı yine **(1, 1, N, 7)** ([[DNN ile Yüz Tespiti#6. Çıktıyı oku|yüz tespitindeki format]]):
`[resim_no, classId, güven, x1, y1, x2, y2]`, koordinatlar 0–1 arası.

## 4. Çizim
```python
for i in range(objects.shape[2]):
    classId = int(objects[0, 0, i, 1])          # yeni: hangi sınıf?
    score   = float(objects[0, 0, i, 2])
    x = int(objects[0, 0, i, 3] * cols)         # 0–1 → piksel
    y = int(objects[0, 0, i, 4] * rows)
    w = int(objects[0, 0, i, 5] * cols - x)     # sağ alt x − sol üst x = genişlik
    h = int(objects[0, 0, i, 6] * rows - y)
    if score > threshold:                        # varsayılan 0.25
        display_text(im, labels[classId], x, y)
        cv2.rectangle(im, (x, y), (x + w, y + h), (255, 255, 255), 2)
```
- İki köşe → `(x, y, w, h)`'ye çevriliyor. [[Nesne Takibi]]'ndeki `bbox` formatıyla aynı; [[Tahmin Ayarları#`Boxes` (`r.boxes`)|YOLO'da]] `xyxy` ↔ `xywh` farkı.
- `display_text`: [[DNN ile Yüz Tespiti#7. Çiz|yüz tespitindeki]] gibi `getTextSize` ile yazının arkasına siyah kutu.
- Eşik resme göre değiştirilebiliyor: beyzbol resminde `0.2` kullanılmış.

## 5. Yanlış alarm (false alarm)
Futbol resminde model topu doğru buluyor ama oyuncunun **sarı ayakkabısını da "sports ball"** sanıyor.
- Bu bir **FP** (false positive) → [[Doğrulama Ayarları#Önce metrikler: sayılar ne anlama geliyor?|precision]]'ı düşürür.
- Sebep: Yuvarlak, renkli, parlak bir şekil → model için "top"a benziyor. Model nesneyi **anlamıyor**, gördüğü örüntüleri eşleştiriyor.
- Çözüm yolları: eşiği (`threshold`) yükseltmek, daha güçlü model, ya da bu tür örneklerle **ince ayar** ([[Transfer Öğrenme ve İnce Ayar]]).

> [!tip] Hava savunma bağlantısı
> Aynı sorun bizde: model **kuşu, uçağı, balonu drone sanabilir**. Bu yüzden veri setine drone **olmayan** ama drone'a benzeyen şeyleri (kuş, uçak) de koymak gerekiyor; model ayırt etmeyi öyle öğrenir. COCO'da `bird` ve `airplane` var ama **drone sınıfı yok** → drone için kendi verimizle eğitim şart.

## YOLO ile karşılaştırma
| | SSD-MobileNet (2018) | YOLOv11 |
|---|---|---|
| Çalıştırma | OpenCV `dnn`, adımlar elle | Ultralytics, `model.predict()` |
| Doğruluk | Daha düşük | Çok daha yüksek |
| Ön / son işleme | Kendin yazıyorsun | Hazır |
| Ortak fikir | Tek bakışta tespit, COCO, güven eşiği, normalize koordinatlar | ← aynı |

## Quiz özeti
- `objects` şekli (1, 1, n, 7). **n'inci** tespitin güven puanı? → **`objects[0, 0, n-1, 2]`**
  - `0, 0`: ilk iki boyut zaten 1 → hep 0
  - `n-1`: Python **0'dan saydığı** için n'inci tespit n−1 indeksinde (1. tespit → 0)
  - `2`: 7 sayının 2. indeksi **güven** (0: resim no, 1: sınıf, 2: güven, 3–6: koordinatlar)
  - Tuzak: `1` sınıf ID'sini, `3` ve `4` sol üst köşeyi verir.

İlgili: [[DNN ile Yüz Tespiti]] · [[Non-Maximum Suppression]] · [[Tahmin Ayarları]] · [[00 YOLOv11 - Ana Sayfa]]
