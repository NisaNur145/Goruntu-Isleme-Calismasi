---
tags: [görüntü-işleme, temel]
---

# Görüntü Bir Matristir

Bilgisayar için her resim **bir sayı matrisidir**. Her sayı bir piksel.

## Gri tonlamalı (tek kanal)
- Boyut: `yükseklik × genişlik`
- Her piksel 0–255 arası bir sayı: **0 = siyah**, **255 = beyaz**, aradakiler gri.
- Örnek: Claude'a attığım kedi matrisi 205 × 297'ydi. Piksellerin yaklaşık %65'i 255'ti, yani arka plan düz beyaz.

![[kedi_matristen.png]]
*Örnek gri tonlamalı resim: scikit-image'ın serbestçe kullanılabilen "chelsea" fotoğrafı (`skimage.data.chelsea()`), 300 × 451 piksel. Challenge'daki kedi bir stok fotoğraf olduğu için yerine bu kullanıldı.*

## Renkli (3 kanal)
- Boyut: `yükseklik × genişlik × 3`
- Her piksel 3 sayıdan oluşur. OpenCV'de sıra **BGR** (mavi, yeşil, kırmızı), RGB değil.
- Renkli resmi griye çevirince renk bilgisi **kaybolur**, geri getirilemez. Kedi matrisi bu yüzden gri çıktı.
- Griye çevirme düz ortalama değil, ağırlıklı toplam → [[Renk Uzayları]]
- PyTorch kanalı başa ister (`C × H × W`) → [[HWC ve CHW]]

## Bit ve bayt
- 1 piksel genelde **8 bit = 1 bayt** ile saklanır → 2⁸ = 256 değer (0–255).
  - 0 → `00000000`, 128 → `10000000`, 255 → `11111111`
- Mariner 4 piksel başına 6 bit kullanıyordu → 64 gri ton.
- Sadece siyah-beyaz bir resimde her piksel yine 8 bit olabilir, ama sadece `00000000` ve `11111111` kullanılır.

## Header (başlık)
PNG, BMP, JPG gibi formatlar dosyanın başına **genişlik, yükseklik, piksel başına bit sayısı** gibi bilgileri yazar. Başlıksız ham veride bunlar bilinmez, tahmin etmek gerekir → [[Ham Bitlerden Görüntü Çözme]]

## Python'da
```python
import json, numpy as np
from PIL import Image
arr = np.array(json.loads(metin), dtype=np.uint8)   # 2D liste → matris
Image.fromarray(arr).save("matris.png")              # matris → resim
```
```python
import cv2
gri = cv2.imread("kedi.png", cv2.IMREAD_GRAYSCALE)   # resim → 2D matris
print(gri.shape)   # (yükseklik, genişlik)
```

## Önemli fikir: "okumak" ve "görmek" farkı
60 bin sayıyı metin olarak okuyup "bu kedi" demek çok zor, insan için de, Claude için de. Sayıları **resme çevirip** bakınca hemen anlaşılıyor. Bilgi aynı, değişen tek şey bilgiyi işleyen kanal.
- Düz sayı dizisinde **iki boyutlu yapı kaybolur**: hangi sayının hangisinin altında olduğu belli olmaz.
- Görsel modeller (CNN, ViT) resmi `yükseklik × genişlik × kanal` tensörü olarak alır. Komşuluk ilişkisi korunur.
- İnsan gözü de bir ızgara: retinadaki milyonlarca hücre her biri kendi noktasının ışığını ölçüyor.

İlgili: [[Piksel ve Örnekleme]], [[Renk Uzayları]], [[CNN Katmanları]], [[Dijital Görüntünün Kısa Tarihi]]
