---
tags: [görüntü-işleme, yapay-zeka, cnn]
---

# CNN Katmanları

## Temel iskelet
| Katman | Ne yapar |
|---|---|
| **Konvolüsyon** | Küçük bir filtre (örn. 3×3) resmin üzerinde kayar, desen arar → [[Konvolüsyon ve Kernel]], sıfırdan kodu → [[Konvolüsyon Katmanı]] |
| **Aktivasyon (ReLU)** | Negatifleri 0 yapar, pozitifleri bırakır. Genelde konvolüsyonun hemen arkasında |
| **Pooling** | Resmi küçültür (max pooling: her 2×2'den en büyüğü) |
| **Flatten** | 2D matrisi tek sıraya dizer |
| **Fully Connected (FC)** | Özellikleri birleştirip karar verir |
| **Çıkış (softmax)** | Puanları olasılığa çevirir (kedi %95, köpek %3…) |

## Doğru anlaşılması gerekenler
> [!important] Filtreler elle yazılmaz
> Filtrelerin içindeki sayılar **eğitimde öğrenilir**. İlk katmanlar kendiliğinden kenar ve çizgi bulucuya dönüşür (Sobel'e çok benzer şekiller alır). Derin katmanlar köşe, doku, göz, tekerlek gibi karmaşık desenleri bulur.

> [!important] ReLU'nun amacı hesap azaltmak değil
> Sıfırlanan değerler yine de hesaplanır. Amaç **doğrusal olmama** (non-linearity).
> Konvolüsyon ve FC sadece çarpıp toplar, yani doğrusal işlemlerdir. Doğrusal işlemler üst üste konunca yine tek bir doğrusal işleme eşit olur:
> `katman2(katman1(x)) = 3·(2·x) = 6·x` → tek katmanla aynı şey.
> ReLU olmasa 50 katmanlı ağ ile 1 katmanlı ağ aynı güçte olurdu.

> [!important] Öğrenme sadece FC'de olmaz
> Ağırlığı olan **her katman** öğrenir, konvolüsyon filtreleri de.

- **Pooling'in iki faydası:** hesap azalır + nesne birkaç piksel kaysa da sonuç pek değişmez.

## Fully Connected katmanın detayı
Her çıkış nöronu her girişe bağlı ("tam bağlı"):
```
çıkış = (giriş1 × ağırlık1) + (giriş2 × ağırlık2) + ... + bias
```
Örnek: Flatten çıktısı `[sivri kulak: 0.9, bıyık: 0.8, sarkık kulak: 0.1]`, "kedi" nöronunun ağırlıkları `[+2, +1.5, -2]`
```
kedi puanı = 0.9×2 + 0.8×1.5 + 0.1×(-2) = 1.8 + 1.2 - 0.2 = 2.8
```
- (+) ağırlık "kedi lehine", (−) ağırlık "kedi aleyhine" oy veriyor demek.
- Eğitim = bütün bu ağırlıkları doğru cevaplar çıkacak şekilde ayarlamak.
- **Pahalı:** 4096 giriş × 1000 nöron ≈ **4 milyon ağırlık**, tek bir katmanda!

## Modern eklentiler
- **Batch Normalization:** Her katmanın çıktısını normalize eder, eğitimi çok hızlandırır.
- **Dropout:** Eğitimde rastgele nöronları kapatır, ezberlemeyi önler. Kullanımda kapalıdır.
- **Residual bağlantılar (ResNet, 2015):** Girdiyi birkaç katman sonrasına doğrudan ekleyen "kısa yol". 100+ katmanlı ağları mümkün kıldı (gradyan yolda kaybolmuyor).
- **1×1 konvolüsyon:** Kanal sayısını azaltıp artırmak için.
- **Global Average Pooling:** Sondaki büyük FC yerine her kanalın ortalaması. Parametre sayısını ciddi azaltır.
- **Upsampling:** Pooling'in tersi, resmi büyütür (segmentasyon, YOLO).
- **Stride / padding:** Katman değil, konvolüsyonun ayarları. Stride: filtre kaçar piksel atlayarak kayıyor. Padding: kenarlara boşluk ekleme. Çıktı boyutu formülü → [[Konvolüsyon ve Kernel]]

## YOLO'nun yapısı
1. **Backbone:** Konvolüsyon + BatchNorm + aktivasyon blokları, residual bağlantılarla. Özellik çıkarır.
2. **Neck:** Upsampling ile farklı çözünürlükleri birleştirir. Hem büyük hem küçük nesneler bulunabilir (uzaktaki küçük hava aracı için kritik).
3. **Head:** Her bölge için: nesne var mı, kutusu nerede, sınıfı ne?

## LeNet-5
LeCun ve arkadaşlarının 1998'de yayımladığı, el yazısı rakam okuyan ağ: iki konvolüsyon + pooling bloğu, ardından tam bağlı katmanlar. Kurslarda genelde ilk gösterilen CNN → [[Dijital Görüntünün Kısa Tarihi]]

## CNN ve Vision Transformer (ViT)
- **CNN:** Her filtre küçük bir komşuluğa bakar, geniş resmi katman katman toplar.
- **ViT:** Resim 16×16 gibi parçalara (patch) bölünür, her parça bir vektöre çevrilir. Her parça diğer **bütün** parçalara bakabilir.
- Claude gibi büyük modeller genelde ViT benzeri görsel kodlayıcılar kullanıyor (Claude'un kendi mimarisinin detayları açıklanmış değil).
- İkisinde de girdi, 2 boyutlu yapısı korunan bir matris. Düzleştirilip karıştırılırsa model zorlanır.

**Öğrenme sırası:** LeNet-5 → ResNet (residual fikri) → YOLO

> [!note] Girdi düzeni
> PyTorch `Conv2d` girdiyi **NCHW** ve standartlaştırılmış `float32` bekler → [[HWC ve CHW]], [[Veri Tipi ve Normalleştirme]]

İlgili: [[Eğitim ve Çıkarım]], [[Konvolüsyon ve Kernel]], [[Konvolüsyon Katmanı]], [[Alıcı Alan]]
