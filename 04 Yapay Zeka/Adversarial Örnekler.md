---
tags: [görüntü-işleme, yapay-zeka, güvenlik]
---

# Adversarial Örnekler (Düşmanca Örnekler)

İnsan gözüne aynı görünen ama modeli yanıltan, **bilerek hesaplanmış** küçük değişiklikler.

## Rastgele ±1 değiştirmek yetmez
- 0–255 aralığında 1 birim fark gözle görülmez, resim aynı kalır, model yine "kedi" der.
- Rastgele değişiklikler birbirini götürür: bir kısmı modeli bir yöne, bir kısmı öbür yöne iter.

## Hesaplanmış gürültü işe yarar
- Her pikseli, modeli **yanlış cevaba doğru** itecek yönde kaydır. Bu yön [[Gradyan ve Piksel Duyarlılığı|gradyandan]] okunur.
- Binlerce piksel boyunca küçük etkiler **toplanır** ve sonucu çevirir.
- Meşhur örnek: Goodfellow ve arkadaşları (2014). Panda fotoğrafına görünmez gürültü eklendi, model %99 güvenle "gibon" dedi.

## FGSM (en basit saldırı)
```python
yeni_resim = resim - epsilon * sign(gradyan)
# gradyan: doğru sınıfın ("kedi") puanının piksellere göre gradyanı
# eksi işareti → kedi puanını düşüren yöne git
# (Kayıp/loss gradyanı kullanılırsa işaret artı olur: resim + epsilon * sign(...))
```
- `sign`: her piksel için sadece +1 ya da −1
- `epsilon`: çok küçük (1–2). Her piksel en fazla 1–2 birim değişir, ama hepsi doğru yönde.

## Neden elle yapılamaz?
Gradyanı hesaplamak için **modelin içine erişim** gerekir. Ya da başka bir model üzerinde üretilen saldırının hedef modele "taşınmasını" ummak gerekir (transfer saldırısı). Büyük modeller de tamamen bağışık değil, ama elle, sezgiyle yanıltmak neredeyse imkânsız.

## Hava savunma bağlantısı
Kamuflaj desenleri ya da özel gürültüyle bir tespit modelinin yanıltılabilmesi gerçek bir güvenlik açığı.
- [ ] Hocaya sor: "Modelimiz adversarial saldırılara karşı ne kadar dayanıklı?"

İlgili: [[Gradyan ve Piksel Duyarlılığı]]
