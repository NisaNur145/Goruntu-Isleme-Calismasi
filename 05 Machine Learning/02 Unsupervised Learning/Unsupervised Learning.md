---
tags: [machine-learning, unsupervised-learning]
oluşturma: 2026-12-05
---

# Unsupervised Learning (Denetimsiz Öğrenme)

> Find something interesting in **unlabeled** data.

Veride sadece **x (girdiler)** var, **y (etiket) yok**. Algoritma verideki **yapıyı (structure)** kendisi bulmak zorunda.

> [!warning] Dikkat
> Grupları biz **vermiyoruz**. Sadece veriyi veriyoruz, grupları algoritma **kendisi buluyor**. Bulduğu grupların ne anlama geldiğini de söyleyemiyor: "Grup 1, Grup 2" der, "iyi huylu, kötü huylu" diyemez. Anlamı biz yorumlarız.

## Supervised ile karşılaştırma
Aynı veri (tümör boyutu + yaş), iki farklı durum:

| | [[Supervised Learning]] | Unsupervised Learning |
|---|---|---|
| Veri | x **ve** y (etiketli) | **Sadece x** (etiketsiz) |
| Grafikte | ⭘ ve ✕ (her noktanın sınıfı belli) | Hepsi aynı △ (sınıf bilinmiyor) |
| Model ne yapar? | ⭘ ile ✕'yi ayıran **sınırı** öğrenir | Noktaların **iki küme** oluşturduğunu fark eder |
| Soru | "Bu tümör iyi huylu mu?" | "Bu veride ilginç bir yapı var mı?" |

## Üç ana türü
1. [[Clustering]]: benzer noktaları gruplamak
2. [[Anomaly Detection]]: alışılmadık noktaları bulmak
3. [[Dimensionality Reduction]]: veriyi daha az sayıyla ifade etmek

## Neden önemli?
Etiketlemek pahalı ve yavaş: binlerce görüntüye tek tek kutu çizmek gerekiyor. Etiketsiz veri ise bol. Unsupervised yöntemler etiket olmadan da veriden bilgi çıkarabiliyor.

İlgili: [[Supervised Learning]]
