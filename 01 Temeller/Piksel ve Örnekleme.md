---
tags: [görüntü-işleme, temel]
kaynak: "Sıfırdan Yapay Zeka Mühendisliği – Aşama 04, Ders 01: Görüntü Temelleri"
---

# Piksel ve Örnekleme

> [!important] Piksel bir kare değil, bir **ölçümdür**
> Alanı olan renkli bir kutucuk değil, ızgaradaki tek bir noktada ölçülmüş ışık değeri. Resmi büyütünce ya da döndürünce aslında bu ölçüm ızgarasını **yeniden örnekliyoruz** → [[Yeniden Boyutlandırma ve İnterpolasyon]]

## Kameradan sayıya
```
Sürekli sahne          Sensör ızgarası          Dijital görüntü
(sonsuz detay)   →     (H × W dedektör)    →    (H × W tamsayı)
```
1. Sensör, küçük dedektörlerden oluşan bir ızgara.
2. Her dedektör kısa bir süre boyunca üzerine düşen **fotonları toplar**, foton sayısıyla orantılı bir voltaj üretir.
3. Voltaj bir tamsayıya çevrilir. **1 dedektör = 1 piksel.**

## Sonraki her şeyin tavanını belirleyen 2 karar
| Karar | Soru | Az olursa | Çok olursa |
|---|---|---|---|
| **Uzamsal örnekleme** | Sahneye kaç dedektör düşüyor? | Kenarlar tırtıklı (aliasing / örtüşme) | Depolama ve işlem yükü artar |
| **Yoğunluk nicemleme** | Voltaj kaç seviyeye bölünüyor? | Ton geçişleri basamaklı | Dosya büyür |

- **8 bit = 256 seviye:** ekranlar için standart → [[Görüntü Bir Matristir]]
- **10 / 12 / 16 bit:** daha yumuşak geçişler. Tıbbi görüntüleme, HDR, ham (RAW) sensör verisi.
- Model, sensörün kaçırdığı detayı geri getiremez. Bu yüzden "tavan" deniyor.

## Neden 3 kanal?
- Tek bir dedektör bütün görünür ışığı sayar → sadece **parlaklık (gri)** verir.
- Renk için sensörün üstüne kırmızı, yeşil, mavi filtrelerden oluşan bir **mozaik** (Bayer filtresi) konur.
- **Demosaicing** (mozaik çözme) sonrası her konumda 3 sayı olur: yakındaki R, G ve B filtreli dedektörlerin tepkisi → pikselin **RGB üçlüsü**.

```
Bellekte tek piksel:  (R, G, B) = (210, 140, 30)   ← kırmızımsı turuncu
H × W RGB resim:      shape (H, W, 3), uint8 ise her değer [0, 255]
```

> [!note] 3 sihirli bir sayı değil
> - Derinlik kameraları: + Z (derinlik) kanalı
> - Uydular: kızılötesi, ultraviyole bantları
> - Röntgen, BT: 1 kanal. Hiperspektral: onlarca kanal.
> - Termal kamera: 1 kanal, değer = sıcaklık → [[Thresholding]]
>
> Konvolüsyon katmanları kanallar arasında **nasıl karıştıracağını öğrenir** → [[CNN Katmanları]]

## Kontrol sorusu
**`(224, 224, 3)` şekilli `uint8` bir dizideki her sayı neyi temsil eder?**
→ Izgaradaki bir (satır, sütun, kanal) konumundaki ışık yoğunluğunun, 256 seviyeden birine nicemlenmiş **örneği**. Olasılık da değil, ondalık sayı da değil. Modele vermeden önce 255'e bölüp standartlaştırmak gerekir → [[Veri Tipi ve Normalleştirme]]

İlgili: [[Görüntü Bir Matristir]], [[Renk Uzayları]], [[HWC ve CHW]]
