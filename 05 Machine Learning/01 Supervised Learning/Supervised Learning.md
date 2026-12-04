---
tags: [machine-learning, supervised-learning]
oluşturma: 2026-12-04
---

# Supervised Learning (Denetimli Öğrenme)

> Learns from being given **"right answers"**

Modele örnekler **doğru cevaplarıyla birlikte** verilir. Öğretmenli çalışmak gibi.

- **x** → girdi (input, özellik / feature)
- **y** → doğru cevap (output, **etiket / label**)

Model bu **x → y** çiftlerinden aradaki ilişkiyi öğrenir. Sonra **hiç görmediği** bir x geldiğinde y'yi tahmin eder.

## Tanım (kendi cümlemle)
Supervised learning, etiketli girdi-çıktı örneklerinden x → y ilişkisini öğrenir ve bu ilişkiyle daha önce görmediği girdilerin çıktısını tahmin eder.

> [!warning] Dikkat
> Model çiftleri **ezberleyip eşleştirmez**. Çiftlerden **genel bir kural (fonksiyon)** çıkarır. Bu yüzden veri setinde olmayan bir girdiye de cevap verebilir. Örnek: veride 750 ft²'lik ev yoktu ama model fiyat tahmin edebildi → [[Regression]]

## Örnekler
| Girdi (x) | Çıktı (y) | Tür |
|---|---|---|
| Fotoğraf | kedi / köpek | Classification |
| E-posta | spam / değil | Classification |
| Evin büyüklüğü | fiyat | Regression |
| Tümör çapı | iyi huylu / kötü huylu | Classification |
| Görüntü | nesnelerin yeri + sınıfı | YOLO (ikisi birden) |

## İki ana türü
| | [[Regression]] | [[Classification]] |
|---|---|---|
| Ne tahmin eder? | Bir **sayı** | Bir **kategori** |
| Olası çıktı sayısı | **Sonsuz** | **Az** (sınırlı) |
| Örnek | Ev fiyatı | İyi / kötü huylu tümör |

## Karşıtı: Unsupervised Learning
Etiket yok. Model verideki gruplanmaları / örüntüleri **kendisi bulur**. (Kursta sıradaki konu)

## Görüntü işleme bağlantısı
YOLO gibi nesne tespit modelleri supervised learning ile eğitilir. Görüntülerde nesnelerin etrafına kutu çizip "bu bir drone" diye etiketlemeye **annotation** denir. Etiketli veri olmadan model eğitilemez.

İlgili: [[Model Nasıl Öğrenir]] · [[Eğitim ve Çıkarım]]
