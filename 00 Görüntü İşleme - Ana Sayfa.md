---
tags: [görüntü-işleme, moc]
oluşturma: 2026-11-28
---

# Görüntü İşleme - Ana Sayfa

Claude ile yaptığım çalışmalardan (20–26 Kasım 2026) ve "Sıfırdan Yapay Zeka Mühendisliği" kursundan çıkan notlar. Klasörler önerilen okuma sırasında.

## 📁 01 Temeller
1. [[Görüntü Bir Matristir]]: piksel, gri/renkli resim, bit ve bayt, challenge 1 (kedi matrisi)
2. [[Piksel ve Örnekleme]]: sensörden sayıya, örnekleme ve nicemleme, neden 3 kanal
3. [[Renk Uzayları]]: RGB, HSV, YCbCr, gri dönüşüm ağırlıkları
4. [[Ham Bitlerden Görüntü Çözme]]: challenge 2 (İnci Küpeli Kız), otokorelasyon ile genişlik bulma
5. [[Dijital Görüntünün Kısa Tarihi]]: Kirsch, Mariner 4, LeCun

## 📁 02 Ön İşleme (modele vermeden önce)
6. [[HWC ve CHW]]: eksen sırası, `transpose` / `permute`, BGR ↔ RGB
7. [[Veri Tipi ve Normalleştirme]]: uint8 → float32, ImageNet mean/std, PyTorch hattı
8. [[Yeniden Boyutlandırma ve İnterpolasyon]]: kırpma / dolgu, nearest, bilinear, bicubic

## 📁 03 OpenCV
9. [[Thresholding]]: global, Otsu, adaptive
10. [[Konvolüsyon ve Kernel]]: kernel, stride / padding, çıktı boyutu formülü
11. [[Yumuşatma Filtreleri]]: ortalama, Gaussian, median, bilateral
12. [[Kenar Tespiti]]: Sobel, Laplacian, Canny
13. [[OpenCV Video İşlemleri]]: VideoCapture, VideoWriter, kamera filtre kodu
14. [[Özellik Eşleme ve Homografi]]: ORB, Hamming, RANSAC, warpPerspective (OpenCV Bootcamp)
    - [[Panorama Oluşturma]]: homografinin uygulaması, `cv2.Stitcher`, elle iki resmi birleştirme
    - [[HDR Görüntüleme]]: farklı pozlamaları birleştirmek, CRF, tonemapping
    - [[Nesne Takibi]]: tracker'lar (CSRT, KCF, MOSSE...), tespit vs takip, Colab kurulum hatası
    - [[DNN ile Yüz Tespiti]]: `cv2.dnn`, SSD modeli, `blobFromImage`, çıktıyı okumak
    - [[DNN ile Nesne Tespiti]]: TensorFlow SSD-MobileNet, 80 COCO sınıfı, yanlış alarm örneği
    - [[Blob]]: modele hazır 4 boyutlu görüntü, `blobFromImage` ne yapar
    - [[Poz Tahmini (OpenPose)]]: 15 eklem noktası, olasılık haritaları, iskelet çizimi (OpenCV Bootcamp son ders)

## 📁 04 Yapay Zeka
15. [[Konvolüsyon Katmanı]]: neden FC değil, çok kanallı giriş, parametre sayısı, sıfırdan NumPy kodu, `nn.Conv2d`
16. [[im2col]]: konvolüsyonu tek matris çarpımına çevirmek
17. [[Alıcı Alan]]: receptive field, neden hep 3×3
18. [[CNN Katmanları]]: konvolüsyon, ReLU, pooling, FC, YOLO yapısı
19. [[Eğitim ve Çıkarım]]: ağırlıklar ne zaman değişir?
20. [[Gradyan ve Piksel Duyarlılığı]]: backpropagation, saliency map
21. [[Adversarial Örnekler]]: FGSM, hava savunma bağlantısı

## 📁 05 Machine Learning
OpenSera ML kursu notları → [[00 Machine Learning - Ana Sayfa]]
22. [[Supervised Learning]]: doğru cevaplardan öğrenmek
23. [[Regression]] ve [[Classification]]: sayı mı, kategori mi?
24. [[Model Nasıl Öğrenir]]: cost function, gradient descent, overfitting
- Unsupervised learning ve Linear Regression: ML ana sayfasında

## 📁 06 Kütüphanesiz CNN
Esra Hoca'nın görevi: kütüphane kullanmadan CNN yazıp MNIST'te eğitmek → [[00 Kütüphanesiz CNN - Ana Sayfa]] (yol haritası burada)
25. [[01 MNIST Nedir]]: el yazısı rakam veri seti, 70.000 resim, 28×28
26. [[02 MNIST Dosyalarını Okumak]]: IDX formatı, başlık, big-endian, etiket dosyası

## 📁 07 YOLOv11
Görüntü işleme ekibiyle BTK Akademi "YOLOv11 ile Bilgisayarlı Görü Pratikleri" kursu → [[00 YOLOv11 - Ana Sayfa]]

## Sıradaki adımlar
**OpenCV pratik**
- [ ] Telefonla iki açıdan çekilen bir fotoğrafı ORB + homografi ile hizalamak
- [ ] Canny eşiklerini trackbar ile canlı değiştiren kamera kodu
- [ ] Sobel'i NumPy ile elle yazıp `cv2.Sobel` ile karşılaştırmak
- [ ] Canny'nin 4 adımını tek tek uygulamak
- [ ] Threshold + `findContours` ile nesne etrafına kutu çizmek

**Görüntü Temelleri dersi alıştırmaları**
- [ ] (Kolay) 4 farklı renkli 2×2 RGB `uint8` dizi yap. HWC → CHW → HWC çevir, değerlerin aynı kaldığını göster.
- [ ] (Orta) `standardize(img, mean, std)` ve tersini yaz: gidiş-dönüş farkı ≤ 1 olsun, hem tek HWC resimde hem NCHW batch'te çalışsın.
- [ ] (Zor) Ağırlıkları `[0.299, 0.587, 0.114]` olan dondurulmuş bir 1×1 `Conv2d` ile gri dönüşüm yap, `rgb_to_gray` ile karşılaştır.

**Sıfırdan Konvolüsyonlar dersi alıştırmaları**
- [ ] (Kolay) 128×128 gri giriş, `[Conv3x3(s=1,p=1), Conv3x3(s=2,p=1), Conv3x3(s=1,p=1), Conv3x3(s=2,p=1)]`: her katmandan sonra çıktı boyutunu ve alıcı alanı elle hesapla, sonra boş bir `nn.Sequential` ile doğrula.
- [ ] (Orta) `conv2d_naive` ve `conv2d_im2col`'a `groups` parametresi ekle. `groups = C_in = C_out` ile depthwise konvolüsyon çıktığını ve parametre sayısının `C·C·K·K` yerine `C·K·K` olduğunu göster.
- [ ] (Zor) `conv2d_im2col`'un geri yayılımını (backward) elle yaz, `torch.autograd.grad` ile karşılaştır. İpucu: im2col'un gradyanı col2im, üst üste binen pencereler toplanmalı.

**Teori**
- [ ] Backpropagation: ağ ağırlıkları nasıl öğreniyor? → [[00 Kütüphanesiz CNN - Ana Sayfa]] 2. adım
- [ ] LeNet-5 → ResNet → YOLO mimarisi (kursta sıradaki ders: "CNN'ler: LeNet'ten ResNet'e")
- [ ] Hocaya sor: "Modelimiz adversarial saldırılara karşı ne kadar dayanıklı?"

## Kaynaklar
- Kurs: aiengineeringfromscratch.com → Aşama 04: Bilgisayar Görüşü (28 ders; 01 Görüntü Temelleri ve 02 Sıfırdan Konvolüsyonlar notlandı)
- OpenCV Bootcamp (courses.opencv.org): Image Alignment
- docs.opencv.org Python tutorial'ları
- Daha fazla okuma (kurstan): Dumoulin & Visin, *A guide to convolution arithmetic for deep learning* (2016); CS231n ders notları (im2col'un orijinal anlatımı); Charles Poynton, *A Guided Tour of Color Space*; Colt McAnlis, *How JPEG Works*; torchvision transforms dokümantasyonu
