---
tags: [yolo, moc]
oluşturma: 2026-12-05
---

# YOLOv11 - Ana Sayfa

BTK Akademi **"YOLOv11 ile Bilgisayarlı Görü Pratikleri"** kursu. Görüntü işleme ekibiyle birlikte alıyoruz.
Kurs: btkakademi.gov.tr → YOLOv11 ile Bilgisayarlı Görü Pratikleri

> [!todo] 🎯 Haftalık hedef (12 Aralık 2026'ya kadar)
> Ekipçe ilk 4 bölümü bitirmek.

## İlerleme
**Hedef bölümler**
- [x] **1. Giriş** (2/2)
- [x] **2. Temel Kavramlar** (9/9) ✅ 5 Aralık
- [ ] **3. Veri Kaynakları ve Dökümantasyonlar** (7/8)
- [ ] **4. Kurulum ve Konfigürasyon Ayarları** (0/7)

İlk 4 bölüm toplam **~3,5 saat** video.

**Sonraki bölümler**
- [ ] 5. Sınıflama (Classification) (16 video)
- [ ] 6. Nesne Tespiti (Object Detection) (18 video)
- [ ] 7. Nesne Tespiti Gerçek Zamanlı Proje (3 video)
- [ ] 8. Görüntü Bölütleme (Segmentasyon) (14 video)
- [ ] 9. Segmentasyon ile Web Uygulaması (7 video)
- [ ] 10. Poz Çıkarımı (Pose Estimation) (7 video)
- [ ] 11. Anahtar Nokta Tespiti ile Sanal Buton Uygulaması (3 video)
- [ ] 12. Eğitilen Modelin Yayınlanması (3 video)
- [ ] 13. Nesne Takip Uygulamaları (2 video)
- [ ] 14. Plaka Tanıma Uygulaması (5 video)

> [!tip] Hava savunma için öne çıkanlar
> **6** (nesne tespiti), **7** (gerçek zamanlı) ve **13** (nesne takibi) projeye en doğrudan katkı sağlayacak bölümler.

## 📁 01 Giriş
Yeni bilgi yok, daha önce gördüğüm konular. (Farklı bir şey çıkarsa buraya.)

## 📁 02 Temel Kavramlar
- [[Görüntü Türleri]]: grayscale, RGB, binary, depth map (derinlik haritası)
- [[Veri Artırımı]]: data augmentation, rotation / flip / translation / scale, mosaic
- [[Non-Maximum Suppression]]: NMS, IoU, algoritma adımları, `conf` ve `iou` parametreleri
- [[Transfer Öğrenme ve İnce Ayar]]: feature extraction vs fine-tuning, katman dondurma (`freeze`) ve neden gerekli
- [[Overfitting ve Underfitting]]: ezberleme vs eksik öğrenme, train/val loss, `patience`, model boyutları

## 📁 03 Veri Kaynakları ve Dökümantasyonlar
- [[Eğitim Ayarları]]: Ultralytics `train` parametreleri (epochs, batch, lr0, freeze...) ve augmentation ayarları
- [[Doğrulama Ayarları]]: `val` modu, precision / recall / mAP50 / mAP50-95, val parametreleri
- [[Tahmin Ayarları]]: `predict` modu, girdi kaynakları, `Results` / `Boxes` nesneleri
- [[Dışa Aktarma Ayarları]]: `export` modu, ONNX / TensorRT / TFLite... formatları

## 📁 04 Kurulum ve Konfigürasyon Ayarları
- [[Yerel Kurulum (venv ve GPU)]]: Anaconda yerine venv, GPU'lu PyTorch, doğrulama adımları
> Kurulumda karşılaştığım hataları ve çözümlerini buraya not et → ekipteki diğerlerinin de işine yarar.

## Bağlantılar
- [[CNN Katmanları]]: YOLO'nun yapısı (backbone, neck, head)
- [[Classification]]: 5. bölümün teorisi
- [[Supervised Learning]]: YOLO etiketli veriyle (annotation) eğitilir
- [[Eğitim ve Çıkarım]]: train ve predict farkı
- [[Adversarial Örnekler]]: hava savunma bağlantısı
