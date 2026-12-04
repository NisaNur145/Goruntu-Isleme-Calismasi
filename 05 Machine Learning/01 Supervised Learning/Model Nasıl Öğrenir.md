---
tags: [machine-learning, supervised-learning]
oluşturma: 2026-12-04
---

# Model Nasıl Öğrenir?

[[Regression]] örneğinde makine "düz çizgi mi, eğri mi?" diye nasıl düşünüyor? İki adım var.

## 1. İnsan bir şekil (model türü) seçer
- Düz çizgi: $f(x) = w \cdot x + b$
- Eğri: $f(x) = w_1 x^2 + w_2 x + b$

**x** = evin büyüklüğü, **f(x)** = tahmin edilen fiyat.
**w** ve **b** henüz bilinmeyen sayılar → **parametreler**.
- w: eğim
- b: çizginin y eksenini kestiği yer

## 2. Makine en iyi parametreleri arar
1. Rastgele w ve b ile başla → rastgele bir çizgi
2. Her ev için: tahmin − gerçek fiyat = **hata**
3. Tüm hataları tek bir sayıda topla → **cost function** (maliyet fonksiyonu), "bu çizgi ne kadar kötü?"
4. w ve b'yi hatayı azaltacak yönde **azar azar** değiştir → **gradient descent**
5. Hata artık azalmayana kadar 2–4'ü tekrarla

Sonuç: noktaların arasından **en az hatayla** geçen çizgi. Sonra 750'yi bu fonksiyona koy → 150K.

> [!note] Neden görmediği veriye cevap verebiliyor?
> Öğrendiği şey tek tek noktalar değil, noktalar arasındaki **genel ilişki** (fonksiyon).

## Overfitting
Çok esnek bir şekil (çok kıvrılan eğri) eğitim noktalarını ezberler → yeni verilerde kötü tahmin. Şekil seçimi bir **tasarım kararı**.

## Görüntü işleme bağlantısı
YOLO'yu eğitmek de aynı fikir: hatayı ölç → parametreleri düzelt → tekrarla. Fark: orada milyonlarca parametre var ve gradyanlar **backpropagation** ile hesaplanıyor.

İlgili: [[Eğitim ve Çıkarım]] · [[Gradyan ve Piksel Duyarlılığı]]
