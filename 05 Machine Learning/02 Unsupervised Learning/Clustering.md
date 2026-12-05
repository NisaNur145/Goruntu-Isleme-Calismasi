---
tags: [machine-learning, unsupervised-learning, clustering]
oluşturma: 2026-12-05
---

# Clustering (Kümeleme)

> Group similar data points together.

[[Unsupervised Learning]]'in bir türü. Etiketsiz veride **birbirine benzeyen noktaları aynı kümeye** koyar.

## Örnek
Tümör boyutu + yaş grafiğinde etiket yok, ama noktalar iki ayrı yerde toplanmış. Clustering algoritması "burada **iki küme** var" der. Kümelerin ne olduğunu (iyi huylu / kötü huylu) **söyleyemez**.

## Diğer örnekler
- **Haber gruplama:** Aynı olayla ilgili haberleri bir araya toplamak (Google News)
- **Müşteri segmentasyonu:** Benzer alışveriş yapan müşterileri gruplamak
- **Genetik veri:** Benzer gen özelliklerine sahip insanları gruplamak

## Classification ile farkı
| | [[Classification]] | Clustering |
|---|---|---|
| Öğrenme türü | Supervised | Unsupervised |
| Sınıflar önceden belli mi? | Evet (etiketlerde) | Hayır |
| Çıktı | "Bu kedi" | "Bu, 2 numaralı kümede" |

## Görüntü işleme bağlantısı
Bir görüntünün piksellerini renklerine göre kümelemek **görüntü segmentasyonu** ve **renk azaltma** için kullanılır (örneğin K-means ile resmi 8 renge indirmek).
