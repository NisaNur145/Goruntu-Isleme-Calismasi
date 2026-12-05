---
tags: [yolo, görüntü-işleme, temel-kavramlar]
oluşturma: 2026-12-05
---

# Görüntü Türleri

| Tür | Kanal | Piksel değeri | Kullanım |
|---|---|---|---|
| **Grayscale** (gri tonlu) | 1 | Parlaklık, 0–255 | Kenar tespiti, hız gereken işler |
| **RGB** | 3 | Kırmızı, yeşil, mavi (her biri 0–255) | Normal renkli fotoğraf |
| **Binary** (ikili) | 1 | Sadece 0 / 1 (siyah / beyaz) | **Maskeleme**, segmentasyon çıktısı |
| **Depth map** (derinlik haritası) | 1 | Kameraya **uzaklık** | 3D kameralar, robotlar, otonom araçlar |

Ayrıntılar: [[Görüntü Bir Matristir]] · [[Renk Uzayları]] · Binary nasıl elde edilir → [[Thresholding]]

## Depth Map (Derinlik Haritası)
Her piksel **renk yerine uzaklık** tutar.
- Normal foto: "Bu piksel kırmızı"
- Depth map: "Bu nokta kameradan 2,3 m uzakta"

Gösterilirken gri tona / renge çevrilir: yakın = açık, uzak = koyu (ya da tersi).

### Nasıl elde edilir?
| Yöntem | Mantık | Örnek |
|---|---|---|
| **Stereo kamera** | İki kamera, nesnenin iki görüntüdeki **kayma miktarı** (disparity). Yakın nesne daha çok kayar. | İnsan gözü |
| **ToF / LiDAR** | Işık gönder, **geri dönme süresini** ölç | iPhone LiDAR |
| **Yapılandırılmış ışık** | Nokta deseni yansıt, desenin **bozulmasından** derinlik çıkar | Kinect, Face ID |
| **Monocular depth estimation** | Sinir ağı **tek fotoğraftan** derinlik tahmin eder | Depth Anything |

### Nerede kullanılır?
Robot / otonom araç engel mesafesi, telefonda portre modu (arka plan bulanıklaştırma), AR, 3D tarama.

> [!tip] Hava savunma bağlantısı
> YOLO nesnenin görüntüdeki **yerini** bulur ama **ne kadar uzakta** olduğunu söylemez. Stereo kamera / derinlik verisiyle mesafe de hesaplanabilir → hedef takibi için çok değerli.

İlgili: [[00 YOLOv11 - Ana Sayfa]]
