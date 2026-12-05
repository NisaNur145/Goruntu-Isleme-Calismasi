---
tags: [machine-learning, notasyon]
oluşturma: 2026-12-05
---

# Terminoloji ve Notasyon

Kurs boyunca kullanılacak semboller. Ev fiyatı örneği üzerinden.

## Training set (eğitim seti)
Modeli eğitmek için kullanılan veri.

| (i) | x: size (feet²) | y: price (1000 $) |
|---|---|---|
| (1) | 2104 | 400 |
| (2) | 1416 | 232 |
| (3) | 1534 | 315 |
| (4) | 852 | 178 |
| … | … | … |
| (47) | 3210 | 870 |

## Semboller
| Sembol | Adı | Anlamı | Örnekte |
|---|---|---|---|
| $x$ | input variable, **feature** | Girdi | Evin büyüklüğü |
| $y$ | output variable, **target** | Doğru cevap (etiket) | Gerçek fiyat |
| $m$ | — | Eğitim örneği **sayısı** | $m = 47$ |
| $(x, y)$ | training example | **Tek bir** eğitim örneği (tablodaki bir satır) | — |
| $(x^{(i)}, y^{(i)})$ | i'inci training example | Tablonun **i'inci satırı** | $(x^{(1)}, y^{(1)}) = (2104, 400)$ |
| $\hat{y}$ | y-hat, **prediction** | Modelin **tahmini** | 220K |

## Örnekler
- $x^{(1)} = 2104$, $y^{(1)} = 400$
- $x^{(2)} = 1416$
- $(x^{(1)}, y^{(1)}) = (2104, 400)$

> [!warning] Üs değil, indeks!
> $x^{(2)} \neq x^2$
> Parantez içindeki üst simge **kaçıncı satır** olduğunu gösterir, kare almak değil. $x^{(2)}$ = "ikinci evin büyüklüğü".

## y ile ŷ farkı
| | $y$ | $\hat{y}$ |
|---|---|---|
| Ne? | **Gerçek** değer (target) | **Tahmin** edilen değer |
| Nereden gelir? | Eğitim setinden | Modelden ($f(x)$) |
| Ne zaman bilinir? | Eğitimde | Her zaman (yeni evler için de) |

Eğitimde modelin amacı $\hat{y}$'yi $y$'ye mümkün olduğunca yaklaştırmak. Aradaki fark = **hata** → [[Model Nasıl Öğrenir]]

İlgili: [[Linear Regression]]
