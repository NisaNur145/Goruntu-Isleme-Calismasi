---
tags: [yolo, temel-kavramlar, eğitim]
oluşturma: 2026-12-05
aliases: [Overfitting, Underfitting, Aşırı Öğrenme, Eksik Öğrenme]
---

# Overfitting ve Underfitting

ML tarafındaki temeli: [[Model Nasıl Öğrenir#Overfitting|Model Nasıl Öğrenir → Overfitting]]

## Overfitting (aşırı öğrenme)
Model **eğitim verisini ezberler**, yeni verilere uyum sağlayamaz.
Örnek: eğitim doğruluğu **%99**, doğrulama (validation) doğruluğu **%70**.

**Nedenleri:**
- Az veri
- Fazla epoch
- Aşırı karmaşık model
- Yetersiz veri artırma ([[Veri Artırımı]])

**Belirti:** Train loss ↓, val loss ↑ → **grafikler ayrışır**.

Slayttaki grafikte **yeşil çizgi** her noktayı doğru tarafa almak için kıvrılıp duruyor (overfitting). **Siyah çizgi** birkaç noktayı yanlış sınıflasa da genel yapıyı yakalıyor, yeni veride daha iyi çalışır.

**Çözüm:**
- **Erken durdurma (early stopping):** Val loss iyileşmeyi bırakınca eğitimi durdur. Ultralytics'te parametresi `patience`: o kadar epoch boyunca gelişme olmazsa durur.
- **Data augmentation**
- **Daha sade model:** Küçük veride büyük `yolo11x` yerine küçük `yolo11n` kullanmak
- **Regularization**
- Az veri varsa [[Transfer Öğrenme ve İnce Ayar#Katman dondurma (freeze)|katman dondurma]]

## Underfitting (eksik öğrenme)
Model veriyi **yeterince öğrenememiş**: eğitim verisinde bile kötü.
Slayttaki grafik: noktalar inip çıkıyor ama model **düz bir çizgi** çizmiş, yapıyı yakalayamamış.

**Nedenleri:**
- Çok hafif model: `yolo11n.pt` karmaşık sahnelerde genelleşemeyebilir
- Eğitim kısa tutulmuş
- Az veri → öğrenme yarım kalır

**Çözüm:**
- Epoch sayısını artır
- Daha güçlü model seç (`yolo11m.pt`, `yolo11l.pt`)
- Learning rate'i optimize et
- Eğitim verisini artır veya çeşitlendir

## Karşılaştırma
| Özellik | Overfitting | Underfitting |
|---|---|---|
| Train hatası | **Düşük** | Yüksek |
| Val hatası | Yüksek | Yüksek |
| Temel sebep | Aşırı öğrenme | Eksik öğrenme |
| Çözüm | Daha az epoch, regularization | Daha fazla epoch, daha güçlü model |
| YOLO'da görülme sebebi | Küçük veri + çok eğitim | Az eğitim veya zayıf model |

> [!tip] Nasıl ayırt ederim?
> İkisinde de val hatası yüksek. Farkı **train hatası** gösterir:
> - Train düşük, val yüksek → **overfitting** (ezberlemiş)
> - İkisi de yüksek → **underfitting** (öğrenememiş)
> - İkisi de düşük ve yakın → 🎯 iyi model

## YOLO model boyutları
`n` (nano) < `s` (small) < `m` (medium) < `l` (large) < `x` (extra large)
Büyüdükçe daha güçlü ama daha yavaş, ve az veride overfitting riski daha yüksek. Model boyutu iki yöne de dengelenmeli.

> [!tip] Hava savunma bağlantısı
> Gerçek zamanlı çalışmak gerekiyorsa hız için küçük model (`n`, `s`) cazip. Ama hedefler küçük ve uzak olduğu için çok küçük model underfitting yapabilir. Eğitim grafiklerinde train / val loss'u birlikte izle.

İlgili: [[Transfer Öğrenme ve İnce Ayar]] · [[Veri Artırımı]] · [[00 YOLOv11 - Ana Sayfa]]
