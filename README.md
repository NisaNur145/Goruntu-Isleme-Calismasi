# Görüntü İşleme Notları

Bilgisayarlı görü ve görüntü işleme üzerine kişisel çalışma notlarım. Temellerden (bir resmin aslında bir sayı matrisi olması) başlayıp OpenCV ile klasik yöntemlere, oradan da CNN'lere uzanıyor. Notlar Türkçe, kod örnekleri Python.

![ORB ile özellik eşleme ve homografi ile hizalama](Ekler/ozellik_eslesme.png)
*Özellik eşleme: ORB keypoint'leri eşleştirilip eğik çekilmiş resim homografi ile düzeltiliyor.*

## İçerik

Klasörler önerilen okuma sırasında. Başlangıç noktası: [00 Görüntü İşleme - Ana Sayfa](<00 Görüntü İşleme - Ana Sayfa.md>)

### 📁 01 Temeller
| Not | Konu |
|---|---|
| [Görüntü Bir Matristir](<01 Temeller/Görüntü Bir Matristir.md>) | Piksel, gri ve renkli resim, bit ve bayt |
| [Piksel ve Örnekleme](<01 Temeller/Piksel ve Örnekleme.md>) | Sensörden sayıya, örnekleme ve nicemleme |
| [Renk Uzayları](<01 Temeller/Renk Uzayları.md>) | RGB, HSV, YCbCr, gri dönüşüm ağırlıkları |
| [Ham Bitlerden Görüntü Çözme](<01 Temeller/Ham Bitlerden Görüntü Çözme.md>) | Başlıksız 0-1 dizisinden resim çıkarmak, otokorelasyon ile genişlik bulma |
| [Dijital Görüntünün Kısa Tarihi](<01 Temeller/Dijital Görüntünün Kısa Tarihi.md>) | İlk dijital fotoğraf, Mariner 4, LeCun |

### 📁 02 Ön İşleme
| Not | Konu |
|---|---|
| [HWC ve CHW](<02 Ön İşleme/HWC ve CHW.md>) | Eksen sırası, `transpose` / `permute`, BGR ↔ RGB |
| [Veri Tipi ve Normalleştirme](<02 Ön İşleme/Veri Tipi ve Normalleştirme.md>) | uint8 → float32, ImageNet mean/std |
| [Yeniden Boyutlandırma ve İnterpolasyon](<02 Ön İşleme/Yeniden Boyutlandırma ve İnterpolasyon.md>) | Kırpma, dolgu, nearest / bilinear / bicubic |

### 📁 03 OpenCV
| Not | Konu |
|---|---|
| [Thresholding](<03 OpenCV/Thresholding.md>) | Global, Otsu, adaptive; hangisi ne zaman? |
| [Konvolüsyon ve Kernel](<03 OpenCV/Konvolüsyon ve Kernel.md>) | Kernel mantığı, doğrusal / doğrusal olmayan filtreler |
| [Yumuşatma Filtreleri](<03 OpenCV/Yumuşatma Filtreleri.md>) | Ortalama, Gaussian, median, bilateral (adım adım örneklerle) |
| [Kenar Tespiti](<03 OpenCV/Kenar Tespiti.md>) | Sobel, Laplacian, Canny |
| [OpenCV Video İşlemleri](<03 OpenCV/OpenCV Video İşlemleri.md>) | VideoCapture, VideoWriter, kamera filtre kodu |
| [Özellik Eşleme ve Homografi](<03 OpenCV/Özellik Eşleme ve Homografi.md>) | ORB, Hamming, RANSAC, `warpPerspective` |
| [Panorama Oluşturma](<03 OpenCV/Panorama Oluşturma.md>) | `cv2.Stitcher`, birden fazla fotoğrafı birleştirmek |
| [HDR Görüntüleme](<03 OpenCV/HDR Görüntüleme.md>) | Farklı pozlamaları birleştirmek, CRF, tonemapping |
| [Nesne Takibi](<03 OpenCV/Nesne Takibi.md>) | OpenCV tracker'ları, tespit ile takip farkı |
| [DNN ile Yüz Tespiti](<03 OpenCV/DNN ile Yüz Tespiti.md>) | `cv2.dnn` ile hazır SSD modeli çalıştırmak |
| [DNN ile Nesne Tespiti](<03 OpenCV/DNN ile Nesne Tespiti.md>) | TensorFlow SSD-MobileNet ile 80 COCO sınıfını tespit |
| [Poz Tahmini (OpenPose)](<03 OpenCV/Poz Tahmini (OpenPose).md>) | Eklem noktaları ve iskelet çıkarma |

### 📁 04 Yapay Zeka
| Not | Konu |
|---|---|
| [Konvolüsyon Katmanı](<04 Yapay Zeka/Konvolüsyon Katmanı.md>) | Çok kanallı giriş, parametre sayısı, sıfırdan NumPy kodu |
| [im2col](<04 Yapay Zeka/im2col.md>) | Konvolüsyonu tek matris çarpımına çevirmek |
| [Alıcı Alan](<04 Yapay Zeka/Alıcı Alan.md>) | Receptive field, neden hep 3×3 |
| [CNN Katmanları](<04 Yapay Zeka/CNN Katmanları.md>) | Konvolüsyon, ReLU, pooling, FC, YOLO yapısı |
| [Eğitim ve Çıkarım](<04 Yapay Zeka/Eğitim ve Çıkarım.md>) | Ağırlıklar ne zaman değişir? |
| [Gradyan ve Piksel Duyarlılığı](<04 Yapay Zeka/Gradyan ve Piksel Duyarlılığı.md>) | Backpropagation, saliency map |
| [Adversarial Örnekler](<04 Yapay Zeka/Adversarial Örnekler.md>) | FGSM, göze görünmeyen gürültüyle modeli yanıltmak |

## Nasıl okunmalı?

Notlar [Obsidian](https://obsidian.md) ile yazıldı. En iyi görünüm için:

1. Depoyu klonla ya da ZIP olarak indir.
2. Obsidian'da **Open folder as vault** ile klasörü aç.
3. Ana sayfadan başla. Graph view'da konuların birbirine nasıl bağlandığını görebilirsin.

> **Not:** Notların içinde Obsidian'a özel `[[bağlantı]]` ve `![[resim]]` yazımı kullanılıyor. GitHub'da metinler okunuyor ama bu bağlantılar ve not içindeki resimler görünmüyor.

## Kaynaklar

- [OpenCV Bootcamp](https://courses.opencv.org): Image Alignment ve diğer dersler
- [docs.opencv.org](https://docs.opencv.org): Python tutorial'ları
- [AI Engineering from Scratch](https://aiengineeringfromscratch.com): Aşama 04, Bilgisayar Görüşü
- Dumoulin & Visin, *A guide to convolution arithmetic for deep learning* (2016)
- CS231n ders notları

## Kullanılan araçlar

Python · OpenCV · NumPy · Matplotlib · Obsidian

---

Nisa Nur Şafak · Bilgisayar Mühendisliği, İstanbul Üniversitesi-Cerrahpaşa
