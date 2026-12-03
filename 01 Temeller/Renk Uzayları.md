---
tags: [görüntü-işleme, temel, opencv]
kaynak: "Sıfırdan Yapay Zeka Mühendisliği – Aşama 04, Ders 01: Görüntü Temelleri"
---

# Renk Uzayları

RGB, kameranın **yakaladığı** format. Ama bir iş için her zaman en kullanışlı gösterim değil. Her renk uzayı bir bilgiyi diğerinden ayırmak için var.

| Uzay | Kanallar | Neyi neyden ayırır? | Nerede kullanılır? |
|---|---|---|---|
| **RGB** | R kırmızı, G yeşil, B mavi | Hiçbir şeyi, sensör çıktısına doğrusal | Modern CNN'lerin çoğu |
| **HSV** | H renk tonu (açı), S doygunluk, V parlaklık | **Rengi parlaklıktan** | Renge göre eşikleme/segmentasyon, beyaz dengesi, klasik CV |
| **YCbCr / YUV** | Y parlaklık (luma), Cb mavi farkı, Cr kırmızı farkı | **Parlaklığı renkten** | JPEG ve video codec'leri, sadece Y üzerinde çalışan süper çözünürlük modelleri |
| **Gri** | Tek kanal | Rengi tamamen atar | OCR, belge modelleri, rengin işe yaramadığı ya da kafa karıştırdığı her yer |

## HSV neden işe yarar?
RGB'de "kırmızı nesne" seçmek zor: gölgede kalan kırmızı ile güneşteki kırmızının R, G, B değerleri çok farklı. HSV'de ikisinin de **H'si aynı**, sadece V farklı. Renk tonuna göre eşik koymak ışık değişimlerine daha dayanıklı.

> [!warning] OpenCV'de HSV aralıkları farklı!
> Ders H'yi 0–360°, S ve V'yi 0–1 olarak anlatıyor (genel tanım). OpenCV'de `uint8` resimde:
> - `cv2.COLOR_BGR2HSV` → **H: 0–179** (derece ÷ 2, 255'e sığsın diye), S: 0–255, V: 0–255
> - `cv2.COLOR_BGR2HSV_FULL` → H: 0–255
>
> İnternetten bulunan HSV eşiklerini kullanmadan önce hangi aralıkta yazıldığını kontrol et.

```python
import cv2
img = cv2.imread("kedi.png")                      # BGR!
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
maske = cv2.inRange(hsv, (100, 80, 50), (130, 255, 255))   # mavi tonlar (OpenCV aralığı)
```

## YCbCr ve JPEG
İnsan gözü **parlaklık detayına**, renk detayından çok daha duyarlı. JPEG bunu kullanır: Y kanalını tam çözünürlükte saklar, Cb ve Cr kanallarını daha çok sıkıştırır (chroma subsampling). Gözümüz farkı pek görmez, dosya küçülür.

## RGB → gri: ortalama değil, ağırlıklı toplam
```
Y = 0.299·R + 0.587·G + 0.114·B        (ITU-R BT.601)
```
Göz **yeşile en duyarlı, maviye en az duyarlı**. Ağırlıklı toplam, algılanan parlaklıkla eşleşir.

Örnek: `(210, 140, 30)` →
- Ağırlıklı: `62.8 + 82.2 + 3.4 ≈ 148`
- Düz ortalama: `(210+140+30)/3 ≈ 127` → olduğundan koyu görünürdü

```python
import numpy as np
def rgb_to_gray(rgb):
    w = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return (rgb.astype(np.float32) @ w).astype(np.uint8)   # @: son eksen üzerinde çarpıp topla
```
`cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)` aynı ağırlıkları kullanır (BGR sırasını kendisi dikkate alır).

> [!tip] Bağlantı: 1×1 konvolüsyon
> Gri dönüşümü, ağırlıkları `[0.299, 0.587, 0.114]` olan **1×1 konvolüsyon**dur: her piksel kendi 3 kanalını karıştırır, komşulara bakmaz. RGB → YCbCr gibi diğer doğrusal renk dönüşümleri de 1×1 konvolüsyonla yazılabilir. HSV yazılamaz, çünkü max/min içerir, doğrusal değildir → [[CNN Katmanları]]

## Kontrol sorusu
**Gri dönüşümde neden `0.333` yerine `0.299 / 0.587 / 0.114`?**
→ İnsan görüşü yeşile en, maviye en az duyarlı. Ağırlıklı toplam algılanan parlaklıkla eşleşir. (Foton enerjisi, Bayer filtresi ya da JPEG ile ilgisi yok.)

İlgili: [[Piksel ve Örnekleme]], [[Görüntü Bir Matristir]], [[Thresholding]]
