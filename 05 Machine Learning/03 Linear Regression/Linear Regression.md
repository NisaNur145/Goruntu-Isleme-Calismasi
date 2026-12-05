---
tags: [machine-learning, supervised-learning, regression, linear-regression]
oluşturma: 2026-12-05
---

# Linear Regression (Doğrusal Regresyon)

Veriye **düz bir çizgi** oturtan [[Regression]] modeli. Dünyada en çok kullanılan öğrenme algoritmalarından biri, ML'e başlamak için de en temel model.

## Model

$$f_{w,b}(x) = wx + b$$

Kısaca $f(x) = wx + b$ diye de yazılır. Alt simge $w,b$, fonksiyonun bu iki sayıya bağlı olduğunu gösteriyor.

| Sembol | Adı | Anlamı |
|---|---|---|
| $x$ | feature (girdi) | Evin büyüklüğü (feet²) |
| $w$ | **parametre** (weight, ağırlık) | Çizginin **eğimi**: x 1 artınca tahmin ne kadar artar? |
| $b$ | **parametre** (bias) | Çizginin **y eksenini kestiği yer**: x = 0 iken tahmin |
| $\hat{y}$ | prediction (tahmin) | $f(x)$'in çıktısı, tahmini fiyat |

> [!important] Parametreler
> **w ve b**, modelin eğitim sırasında **öğrendiği** sayılar. Farklı w, b → farklı çizgi → farklı tahmin. Eğitimin bütün amacı, eğitim verisine en iyi oturan w ve b'yi bulmak → [[Model Nasıl Öğrenir]]
>
> Bu sayılara *coefficients* veya *weights* de denir. CNN'lerdeki "ağırlıklar" da aynı şey, sadece milyonlarca tane ([[Eğitim ve Çıkarım]]).

## Akış

```
training set (features + targets)
        ↓
learning algorithm
        ↓
x  →  [ f ]  →  ŷ
size → model → price (estimated)
```

1. **Training set**'i (x'ler ve doğru y'ler) learning algorithm'e ver
2. Algoritma bir **f** fonksiyonu üretir (= model)
3. Yeni bir x ver → f bir **ŷ** (tahmin) üretir

> Eski kaynaklarda f'ye *hypothesis* deniyor, kursta **function / model** deniyor.

## Örnek
1250 ft²'lik ev → çizgiye bak → **ŷ ≈ 220K $**

## Univariate linear regression
Tek bir girdi (sadece **size**) olduğu için buna **linear regression with one variable** ya da **univariate linear regression** denir. *Uni* = tek, *variate* = değişken.

Gerçekte evin oda sayısı, yaşı, konumu gibi birden çok feature olabilir → ileride *multiple linear regression*.

## Neden önce düz çizgi?
Slayttaki mor eğri de veriye oturabilir. Ama düz çizgi en basit model: anlaması, eğitmesi kolay. Eğri ve daha karmaşık modeller bunun üzerine kurulur ([[Regression#Düz çizgi mi, eğri mi?|düz çizgi mi eğri mi?]]).

İlgili: [[Terminoloji ve Notasyon]] · [[Regression]] · [[Classification]]
