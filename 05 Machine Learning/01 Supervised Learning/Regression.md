---
tags: [machine-learning, supervised-learning, regression]
oluşturma: 2026-12-04
---

# Regression (Regresyon)

> Predict a **number**, **infinitely** many possible outputs

[[Supervised Learning]]'in bir türü. Çıktı **sürekli bir sayı**.

## Örnek: Ev fiyatı tahmini
- **x:** evin büyüklüğü (feet²)
- **y:** fiyat (bin $)
- Veride her kırmızı ✕ gerçek bir ev (büyüklük + fiyat)

**Soru:** 750 ft²'lik bir ev ne kadar eder? Veri setinde tam 750'lik ev **yok**.

**Çözüm:** Noktaların arasından bir çizgi geçir, 750'yi o çizgiye koy.

| Model şekli | 750 ft² için tahmin |
|---|---|
| Düz çizgi | ~150K $ |
| Eğri | ~200K $ |

→ 150K ve 200K **girdi değil, tahmin**. Hangi şekli seçtiğine göre farklı cevap çıkıyor.

## Düz çizgi mi, eğri mi?
Makine şekli kendisi seçmiyor, **biz seçiyoruz**:
- Düz çizgi: $f(x) = w \cdot x + b$ (**linear regression**)
- Eğri: örneğin $f(x) = w_1 x^2 + w_2 x + b$

Makine bu şeklin içindeki en iyi **w** ve **b** sayılarını buluyor → [[Model Nasıl Öğrenir]]

> [!tip] Eğri her zaman daha mı iyi?
> Hayır. Eğri eğitim verisine daha iyi oturur ama çok kıvrılırsa noktaları **ezberler**, yeni evlerde kötü tahmin yapar. Buna **overfitting** denir.

İlgili: [[Classification]]
