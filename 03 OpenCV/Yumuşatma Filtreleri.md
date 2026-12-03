---
tags: [görüntü-işleme, opencv, quiz]
---

# Yumuşatma Filtreleri

Gürültüyü azaltmak için kullanılır. Hepsi aynı fikre dayanır: **her pikselin değerini komşularına bakarak yeniden hesaplamak.** Farkları, komşuları nasıl birleştirdikleri.

> [!warning] Canny bu grupta değil
> Canny bir **kenar bulma algoritması** → [[Kenar Tespiti]]. Kurslarda yan yana gösterilmesinin sebebi, Canny'nin ilk adımının bir Gaussian filtre olması.

![[yumusatma_filtreleri.png]]
*Üst sıra: tuz-biber gürültüsü eklenmiş kedi. Alt sıra: median, bilateral ve Gaussian karşılaştırması.*

## Ortalama filtre: `cv2.blur(img, (5, 5))`
Komşuluktaki piksellerin düz ortalaması. Gürültüyü yok etmez, **yayar**: nokta lekeye dönüşür.

## Gaussian: `cv2.GaussianBlur(img, (5, 5), 0)`
**Ağırlıklı** ortalama: merkeze yakın piksel daha etkili (çan eğrisi). `0` = sigma'yı otomatik hesapla.
- Ortalamadan daha doğal bir bulanıklık verir.
- Kenarları da bulanıklaştırır.
- Tuz-biber gürültüsüne iyi gelmez.

## Median: `cv2.medianBlur(img, 5)`
Ortalama yerine **ortanca değer**: komşuları sırala, ortadakini seç.

**Örnek:** Gri bir bölgede komşular `200, 201, 199, 0, 198`. Buradaki 0 gürültü ("biber" noktası). Hedef: 200'e yakın bir sonuç.
- **Ortalama:** `(200+201+199+0+198) / 5 = 798 / 5 = 159.6` → 200'den çok uzak. Tek bir yanlış piksel sonucu aşağı çekti.
- **Ortanca:** sırala → `0, 198, [199], 200, 201` → **199**. 0 en küçük olduğu için sıralamada başa gidiyor, ortadaki seçimde hiç alınmıyor.

> [!example] Maaş benzetmesi
> 4 kişi 30 bin, 1 kişi 3 milyon kazanıyor.
> Ortalama ≈ 624 bin (kimse bu kadar kazanmıyor, yanıltıcı). Ortanca = 30 bin (gerçek durum).

**Sadece merkez piksel değişir!** Pencere kayar, her piksel **kendi** komşuluğuna göre hesaplanır. Örnek (tek satır, 3'lük pencere):
```
Orijinal:  200  201  199   0   198  202  197
Sonuç:     200  200  199  198  198  198  197
```
| Piksel | Pencere | Sıralı | Yeni |
|---|---|---|---|
| 201 | 200, 201, 199 | 199, **200**, 201 | 200 |
| 199 | 201, 199, 0 | 0, **199**, 201 | 199 |
| **0** | 199, 0, 198 | 0, **198**, 199 | **198** |
| 198 | 0, 198, 202 | 0, **198**, 202 | 198 |
| 202 | 198, 202, 197 | 197, **198**, 202 | 198 |

- Hesaplar hep **orijinal** resimden yapılır (4. satırda pencerede hâlâ 0 olmasının sebebi bu).
- `medianBlur(img, 3)` → 3×3 = 9 piksel, `5` → 25 piksel sıralanır.
- **Tuz-biber gürültüsü için en iyi filtre.** Kenarları da ortalamaya göre daha iyi korur.

## Bilateral: `cv2.bilateralFilter(img, 9, 75, 75)`
Parametreler: çap, sigmaColor (renk hassasiyeti), sigmaSpace (mesafe).
**Kenarları koruyarak** yumuşatır. Komşuları iki şeye göre ağırlıklandırır:
1. **Mesafe:** Yakın komşu daha etkili (Gaussian gibi).
2. **Benzerlik:** Değeri merkeze benzeyen komşu daha etkili.

**Örnek:** Kenarın yanında, koyu taraftaki piksel (50'de kalmalı):
```
Değerler:    50   50  [50]  200  200
```
**Gaussian** (sadece mesafe, ağırlıklar 1-2-4-2-1):
```
(50×1 + 50×2 + 50×4 + 200×2 + 200×1) / 10 = 950 / 10 = 95   → kenar bulanıklaştı
```
**Bilateral** (mesafe × benzerlik; 200'ler hiç benzemiyor, ağırlıkları ≈ 0):
```
Ağırlık:     1    2    4   ~0   ~0
(50×1 + 50×2 + 50×4) / 7 = 350 / 7 = 50   → kenar keskin kaldı
```
Düz, hafif gürültülü bölgede (`50, 52, 48, 51, 49`) hepsi benzer sayılır → normal Gaussian gibi ortalama alır → gürültü düzelir.

**Bilateral kendi karar verir:**
- Komşular benziyor → düz bölge → yumuşat
- Komşular çok farklı → kenar → farklı olanlara dokunma

Görünüm: dokular silinir, kenarlar keskin kalır → "karikatür efekti". Bedeli: **yavaş**.

## Quiz özeti
| Filtre | Nasıl çalışır | En iyi olduğu yer | Kenarlar |
|---|---|---|---|
| Ortalama | Düz ortalama | Basit, hızlı | Bulanıklaşır |
| Gaussian | Ağırlıklı ortalama (çan eğrisi) | Genel gürültü, Canny öncesi | Bulanıklaşır |
| Median | Ortanca değer | **Tuz-biber gürültüsü** | Oldukça korunur |
| Bilateral | Mesafe + benzerlik ağırlıklı | Kenarı koruyarak yumuşatma | **Korunur** (yavaş) |

Sık soru kalıpları:
- Tuz-biber gürültüsü için hangisi? → **median**
- Kenarları koruyan hangisi? → **bilateral**
- Çekirdek boyutu neden tek sayı? → **merkez piksel** olması için
- Doğrusal olmayanlar hangileri? → **median, bilateral**

İlgili: [[Konvolüsyon ve Kernel]], [[Kenar Tespiti]]
