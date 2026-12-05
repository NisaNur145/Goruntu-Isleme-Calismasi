---
tags: [yolo, temel-kavramlar, eğitim]
oluşturma: 2026-12-05
aliases: [Data Augmentation]
---

# Veri Artırımı (Data Augmentation)

Eldeki eğitim görüntülerini **küçük değişikliklerle çoğaltıp** modele "yeni" örnekler gibi vermek.

**Amaç:** Görüntüyü farklı açılardan göstermek → modelin daha sağlam öğrenmesi, **genellemenin** artması.

> [!example] Örnek
> Elde sadece soldan çekilmiş araba fotoğrafları varsa model "araba = sola bakan şey" diye öğrenebilir. Aynalayıp (flip) sağdan bakan versiyonu da verirsen, yeni foto çekmeden sağdan çekilmiş arabayı da tanır.

Veri azken **overfitting**'e karşı en ucuz çözüm ([[Model Nasıl Öğrenir#Overfitting|overfitting]]).

## Geometrik dönüşümler
| Dönüşüm | Ne yapar? |
|---|---|
| **Rotation** | Döndürme |
| **Reflection / Flip** | Aynalama (sağ ↔ sol) |
| **Translation** | Kaydırma, nesneyi başka konuma taşıma |
| **Dilation / Scale / Zoom** | Büyütme / küçültme |
| **Crop** | Kırpma |

## Renk ve diğerleri
- Parlaklık / kontrast değiştirme
- Renk tonu (HSV) değiştirme ([[Renk Uzayları]])
- Bulanıklık, gürültü ekleme ([[Yumuşatma Filtreleri]])

## YOLO'da
- Ultralytics bunları eğitim sırasında **otomatik** yapıyor: her epoch'ta görüntüler rastgele çevriliyor, ölçekleniyor, renkleri oynanıyor.
- **Mosaic:** 4 farklı görüntüyü tek görüntüde birleştirir → küçük nesneleri ve kalabalık sahneleri daha iyi öğrenme.

## Dikkat
> [!warning]
> 1. Görüntü döndürülür / kaydırılırsa **etiket kutuları da aynı şekilde dönüşmeli**, yoksa kutu yanlış yerde kalır. (Ultralytics kendisi yapıyor.)
> 2. Her dönüşüm her probleme uymaz: rakam tanımada 6 ters çevrilince 9 olur, yazı / trafik tabelasında aynalama yanlış.

> [!tip] Hava savunma bağlantısı
> Drone'lar gökyüzünde her açıda, farklı uzaklıkta ve ışıkta görünür. Döndürme, ölçekleme ve parlaklık artırımları bu çeşitliliği taklit eder. Mosaic küçük / uzak hedefler için özellikle faydalı.

İlgili: [[Görüntü Türleri]] · [[00 YOLOv11 - Ana Sayfa]]
