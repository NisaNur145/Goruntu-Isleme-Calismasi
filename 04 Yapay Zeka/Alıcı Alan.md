---
tags: [görüntü-işleme, yapay-zeka, cnn]
aliases: [Receptive Field, RF]
kaynak: "AI Engineering from Scratch – Phase 04, Lesson 02: Convolutions from Scratch"
---

# Alıcı Alan (Receptive Field)

**Tanım:** Bir çıktı nöronunun değerini etkileyen, **orijinal girişteki** piksel bölgesi. "Bu nöron resmin ne kadarını görüyor?"

## Üst üste 3×3 konvolüsyonlar
- 1 tane 3×3 → girişte **3×3** = 9 piksel görür
- 2 tane 3×3 → ikinci katmandaki nöron, birinci katmandan 3×3 değere bakar. Onların her biri de girişten 3×3'e bakar → **5×5**
- 3 tane 3×3 → **7×7**

```
Katman 2 nöronu                Katman 1 (3×3)              Giriş (5×5)
      ●            ←          ● ● ●             ←        · · · · ·
                              ● ● ●                      · · · · ·
                              ● ● ●                      · · · · ·
                                                         · · · · ·
                                                         · · · · ·
```

**Stride 1 için formül:** L tane K×K konvolüsyon üst üste
```
RF = 1 + L × (K − 1)
```
Her 3×3 katman her yana 1 piksel, toplamda 2 piksel ekler.

## Stride olunca
Stride'lı katmandan sonra gelen her katman girişte **daha büyük adımlarla** ilerler, alıcı alan daha hızlı büyür. Katman katman hesap:
```
j = o ana kadarki stride'ların çarpımı (başta j = 1, RF = 1)
Her katmanda:  RF = RF + (K − 1) × j
               j  = j × S
```
Örnek: 3×3 (s=2), sonra 3×3 (s=1)
```
1. katman: RF = 1 + 2×1 = 3,  j = 1×2 = 2
2. katman: RF = 3 + 2×2 = 7   (stride olmasa 5 olurdu)
```
Pooling de aynı şekilde hesaplanır (2×2 pool, stride 2 → K=2, S=2).

## Neden "baştan sona 3×3"? (VGG, ResNet, ConvNeXt)
**İki tane 3×3**, **bir tane 5×5** ile aynı alanı görür, ama:
| | 2 × (3×3) | 1 × (5×5) |
|---|---|---|
| Alıcı alan | 5×5 | 5×5 |
| Kanal başına ağırlık | 2 × 9 = **18** | **25** |
| Doğrusal olmama (ReLU) | **2** | 1 |

Daha az parametre + araya giren ekstra ReLU = daha güçlü ama daha ucuz model → [[CNN Katmanları]] (ReLU'nun neden şart olduğu).
Üç tane 3×3 ile bir tane 7×7 karşılaştırması: 27'ye karşı 49 ağırlık, fark daha da büyük.

> [!tip] Hava savunma bağlantısı
> Derin katmanlardaki nöronların alıcı alanı büyük olduğu için bütün bir uçağı "görebilir". Ama uzaktaki küçük bir hedef, çok küçültülmüş derin katmanlarda birkaç piksele iner ve kaybolabilir. YOLO'nun **neck** kısmı farklı çözünürlükleri bu yüzden birleştirir → [[CNN Katmanları#YOLO'nun yapısı]]

## Kontrol sorusu
**Dört tane 3×3 konvolüsyon (hepsi stride 1, pooling yok). Son katmandaki nöronun alıcı alanı?**
→ **9×9**: `1 + 4 × (3 − 1) = 9`. Her katman her yana 1 piksel ekler.

İlgili: [[Konvolüsyon Katmanı]], [[CNN Katmanları]]
