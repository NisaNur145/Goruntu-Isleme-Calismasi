---
tags: [machine-learning, unsupervised-learning]
oluşturma: 2026-12-05
---

# Dimensionality Reduction (Boyut İndirgeme)

> Compress data using fewer numbers.

[[Unsupervised Learning]]'in bir türü. Çok sayıda özelliği olan veriyi, **bilgiyi olabildiğince koruyarak** daha az sayıyla ifade eder.

## Neden?
- Daha az sayı → daha hızlı eğitim, daha az bellek
- Gereksiz / tekrar eden bilgiyi atmak
- Çok boyutlu veriyi 2D/3D'ye indirip **görselleştirmek**

## Görüntü işleme bağlantısı
28×28'lik bir MNIST rakamı aslında **784 sayı** ([[Görüntü Bir Matristir]]). Ama piksellerin çoğu birbiriyle ilişkili (kenarlar boş, komşu pikseller benzer). Boyut indirgeme bu 784 sayıyı örneğin 50 sayıya indirip rakamın özünü koruyabilir.

CNN'lerdeki pooling ve derin katmanlar da benzer bir iş yapar: görüntüyü giderek daha az ama daha anlamlı sayıya sıkıştırır ([[CNN Katmanları]]).

En bilinen yöntem: **PCA** (Principal Component Analysis)
