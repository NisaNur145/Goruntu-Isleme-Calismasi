---
tags: [cnn, mnist, dosya-formatı, python]
oluşturma: 2026-12-04
---

# MNIST Dosyalarını Okumak

## Büyük resim: ne yapıyoruz?
Ağın öğrenmesi için iki şey lazım:
1. **Resimler:** 60.000 el yazısı rakam
2. **Cevap anahtarı (etiketler):** her resmin hangi rakam olduğu

**Aynı sırada duruyorlar:** 1. resmin cevabı 1. etikette, 2. resmin cevabı 2. etikette…
Eğitimde ağ bir resme bakıp "bence 3" diyecek, cevap anahtarına bakacak, "hayır 5'miş" diye kendini düzeltecek.

## 4 dosya
| Dosya | İçerik | Boyut (.gz) |
|---|---|---|
| `train-images-idx3-ubyte.gz` | eğitim resimleri | 9.912.422 bayt |
| `train-labels-idx1-ubyte.gz` | eğitim etiketleri | 28.881 bayt |
| `t10k-images-idx3-ubyte.gz` | test resimleri | 1.648.877 bayt |
| `t10k-labels-idx1-ubyte.gz` | test etiketleri | 4.542 bayt |

**Nereden indirilir?**
- Orijinal: `yann.lecun.com/exdb/mnist` (bazen 403 hatası veriyor)
- Yedek: `https://ossci-datasets.s3.amazonaws.com/mnist/` (PyTorch'un da kullandığı ayna)
- Yedek: `https://storage.googleapis.com/cvdf-datasets/mnist/`

Adresin sonuna dosya adını ekle. `datasets.MNIST(download=True)` gibi hazır yollar **kullanılmıyor**, kütüphanesiz kuralına ters.

## Dosya = upuzun bir bayt dizisi + başında etiket
Dosyada sadece sayılar var. Bilgisayar "bu ne, kaç tane var?" bilemiyor. Bu yüzden dosyanın başına bir **başlık (header)** konmuş, kutunun üstündeki not gibi:

```
┌──────────────────────────────────┐
│  Tür: cevap anahtarı (2049)      │  ← ilk 4 bayt
│  Adet: 60.000                    │  ← sonraki 4 bayt
├──────────────────────────────────┤
│  5  0  4  1  9  2  1  3  1  4 …  │  ← asıl içerik (her bayt bir etiket)
└──────────────────────────────────┘
```
Başlığı okumanın sebebi: **doğru dosyayı açtığımızdan ve kaç veri olduğundan emin olmak.** Asıl iş 8. bayttan sonra.

## 4 baytı tek sayıya çevirmek (256 tabanı)
Bir bayt en fazla 255 olabilir, 60.000 tek bayta sığmaz → birkaç bayta bölünüp yazılır. Onluk sistemdeki basamaklar gibi, ama taban 256:
```
onluk:     [2, 0, 4, 9]   = 2×1000 + 0×100 + 4×10 + 9
256'lık:   [0, 0, 8, 1]   = 0×256³ + 0×256² + 8×256 + 1 = 2049
           [0, 0, 234, 96] = 234×256 + 96 = 59.904 + 96 = 60.000 ✓
```

## Big-endian / little-endian
Parçaların hangi sırayla dizileceğinin iki geleneği var:
- **Big-endian:** en büyük basamak başta (onluk sistemde yazdığımız gibi). **MNIST böyle yazılmış.**
- **Little-endian:** en küçük basamak başta. **Intel / AMD bilgisayarlar böyle çalışır.**

> [!example] Tarih benzetmesi
> **04.12** → Türkiye'de 4 Aralık, Amerika'da 12 Nisan. Rakamlar aynı, okuma sırası farklı, anlam bambaşka.

Yanlış sırayla okuyunca:
```
[0, 0, 8, 1]   "little" → 17.301.504     ✗
[0, 0, 234, 96] "little" → 1.625.948.160  ✗
```
Tek baytlık değerler (etiketler) ters okumadan **etkilenmez**, sıralama sorunu sadece çok baytlı sayılarda.

## Etiket dosyası: kod ve sonuç
```python
import gzip   # Python'un kendi modülü, harici kütüphane değil

with gzip.open("train-labels-idx1-ubyte.gz", "rb") as f:
    veri = f.read()

print(list(veri[:12]))   # [0, 0, 8, 1, 0, 0, 234, 96, 5, 0, 4, 1]

sihirli   = int.from_bytes(veri[0:4], "big")   # 2049 → "etiket dosyası"
sayi      = int.from_bytes(veri[4:8], "big")   # 60000
etiketler = list(veri[8:])                     # her bayt bir etiket
print(sihirli, sayi, etiketler[:10], len(etiketler))
```
**Çıktım:** `2049 60000 [5, 0, 4, 1, 9, 2, 1, 3, 1, 4] 60000` ✓

- `print(veri[:12])` ilk satırda `b'\x00\x00\x08\x01\x00\x00\xea\`\x05...'` gibi tuhaf görünür: Python bir bayt bir harfe denk geliyorsa onu harf olarak gösteriyor. `` ` `` = 96, `\xea` = 234.
- `len(etiketler)` 60.000 çıktıysa dosya tamamen doğru okunmuş demektir.

## Resim dosyası
Başlık **16 bayt** = 4 tane 4 baytlık sayı, hepsi big-endian:

| Bayt | İçerik | Değer |
|---|---|---|
| 0–3 | Sihirli sayı | `[0, 0, 8, 3]` → **2051** |
| 4–7 | Resim sayısı | **60000** |
| 8–11 | Satır | **28** |
| 12–15 | Sütun | **28** |

> [!info] Sihirli sayının anlamı
> `[0, 0, 8, 1]` (etiket) ve `[0, 0, 8, 3]` (resim):
> - **8** → veri türü: her eleman işaretsiz bir bayt (0–255)
> - **son bayt** → boyut sayısı: etiketler 1 boyutlu liste, resimler `resim × satır × sütun` = 3 boyut
> Dosya adlarındaki `idx1` / `idx3` buradan geliyor.

```python
import gzip
import numpy as np
import matplotlib.pyplot as plt

with gzip.open("train-images-idx3-ubyte.gz", "rb") as f:
    veri = f.read()

sihirlisayi = int.from_bytes(veri[0:4], "big")     # 2051
resimsayisi = int.from_bytes(veri[4:8], "big")     # 60000
satirsayisi = int.from_bytes(veri[8:12], "big")    # 28
sutunsayisi = int.from_bytes(veri[12:16], "big")   # 28
assert sihirlisayi == 2051, "Bu bir MNIST resim dosyası değil!"

print(len(veri[16:]))   # 47040000 = 60000 × 28 × 28 ✓

resimler = np.frombuffer(veri, dtype=np.uint8, offset=16)
resimler = resimler.reshape(resimsayisi, satirsayisi, sutunsayisi)   # (60000, 28, 28)

plt.imshow(resimler[0], cmap="gray")   # cmap="gray" yoksa mor-sarı çizer
plt.title("Etiket: 5")
plt.show()
```
**Sonuç:** ekranda bir **5** çıktı ✓ → resimler ile etiketler birbirini tutuyor.

> [!tip] Sayıları elle yazma
> `reshape(60000, 28, 28)` yerine başlıktan okunan değişkenleri kullan. Aynı kod test dosyasında (10.000 resim) değiştirmeden çalışır.

### `len(veri[16:])` neden kontrol ediliyor?
Bir **sağlama**, sonra kullanılmıyor. 47.040.000 = 60.000 × 784 çıkıyorsa:
- dosya **eksiksiz inmiş** (yarım kalan indirme kısa çıkar)
- başlığı **doğru anlamışız** (fazla ya da eksik bayt yok)

### `np.frombuffer` ne yapıyor?
Bayt bloğunu **kopyalamadan, döngüsüz** NumPy dizisine çeviriyor. "Buffer" = bellekteki ham veri bloğu.
- `list(veri)` → 47 milyonluk Python listesi: yavaş, yüzlerce MB ek bellek
- `frombuffer` → aynı belleği "sayı dizisi gibi gör": anında, ek bellek yok
- `offset=16` → başlığı atla
- `dtype=np.uint8` → her bayt ayrı bir sayı (0–255). `np.uint32` yazsaydım 4 bayt birleşir, üstelik **little-endian** okunurdu → saçma sayılar.

> [!warning] Salt okunur dizi
> `bytes` değiştirilemez, `frombuffer` da onun belleğini paylaşıyor. `resimler[0,0,0] = 255` → `ValueError: assignment destination is read-only`.
> Normalleştirirken zaten yeni dizi oluşuyor: `resimler.astype(np.float32) / 255.0`

## İlk 10 resim + etiketleri (sağlama)
Amaç: **resim dosyası ile etiket dosyası aynı sırada mı?** Her kutunun üstünde içindeki rakam yazmalı.

```python
with gzip.open("train-labels-idx1-ubyte.gz", "rb") as f:
    etiket_verisi = f.read()          # ⚠️ "veri" değil! o isim resim dosyasında
etiketler = list(etiket_verisi[8:])

plt.figure(figsize=(15, 2))           # geniş, basık pencere
for i in range(1, 11):
    plt.subplot(1, 10, i)             # 1 satır, 10 sütun, i. kutuyu SEÇ (1'den başlar)
    plt.imshow(resimler[i - 1], cmap="gray")
    plt.title(f"{etiketler[i - 1]}")
    plt.axis("off")                   # eksen sayılarını gizle
plt.tight_layout()                    # boşlukları otomatik ayarla
plt.show()                            # döngünün DIŞINDA, bir kere
```
**Sonuç:** `5 0 4 1 9 2 1 3 1 4`, her resim kendi etiketiyle eşleşti ✓

> [!warning] Yaptığım hata
> Etiket satırını (`list(veri[8:])`) resim programına olduğu gibi yapıştırdım. `veri` orada **resim dosyasının** baytlarıydı → başlıklar `0, 0, 0, 28…` çıktı.
> Kod hata vermiyor ama **yanlış veriye bakıyor**. Ders: her dosyaya ayrı değişken ismi + `print(etiketler[:10])` gibi küçük sağlamalar.

### `subplot` nasıl çalışıyor?
- `plt.subplot(1, 10, 3)` → "1 satır 10 sütunluk ızgarada **3. kutuyu seç**". 10 kutuyu bir seferde açmıyor, her çağrıda bir kutu seçiyor.
- Sonraki `imshow` / `title` / `axis` o kutuya uygulanıyor.
- `show()` döngünün içinde olursa her resim için ayrı pencere açılır.

## ✅ Son hâli: `mnist_oku` fonksiyonu
4 dosya var (eğitim 2 + test 2). Fonksiyon olmazsa aynı kodu kopyalayıp değişken isimlerini değiştirmek gerekir → `veri` karışıklığı gibi hatalar. Fonksiyonla iş iki satır.

Sıra: **önce başlık, sonra pikseller** (okuyan biri için daha anlaşılır).

```python
import gzip
import numpy as np

def mnist_oku(resim_dosyasi, etiket_dosyasi):
    # --- Resimler ---
    with gzip.open(resim_dosyasi, "rb") as f:
        veri = f.read()

    # 1) Başlık (16 bayt)
    sihirlisayi = int.from_bytes(veri[0:4], "big")
    resimsayisi = int.from_bytes(veri[4:8], "big")
    satirsayisi = int.from_bytes(veri[8:12], "big")
    sutunsayisi = int.from_bytes(veri[12:16], "big")
    assert sihirlisayi == 2051, "Bu bir MNIST resim dosyası değil!"

    # 2) Pikseller
    resimler = np.frombuffer(veri, dtype=np.uint8, offset=16)
    resimler = resimler.reshape(resimsayisi, satirsayisi, sutunsayisi)

    # --- Etiketler ---
    with gzip.open(etiket_dosyasi, "rb") as f:
        etiket_verisi = f.read()

    # 1) Başlık (8 bayt)
    assert int.from_bytes(etiket_verisi[0:4], "big") == 2049, "Bu bir MNIST etiket dosyası değil!"

    # 2) Etiketler (liste değil NumPy dizisi → ileride: (tahminler == etiketler).mean())
    etiketler = np.frombuffer(etiket_verisi, dtype=np.uint8, offset=8)

    # --- Normalleştirme: 0–255 → 0–1 ---
    resimler = resimler.astype(np.float32) / 255.0

    assert len(resimler) == len(etiketler), "Resim ve etiket sayısı tutmuyor!"
    return resimler, etiketler


egitim_resimleri, egitim_etiketleri = mnist_oku("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz")
test_resimleri,   test_etiketleri   = mnist_oku("t10k-images-idx3-ubyte.gz",  "t10k-labels-idx1-ubyte.gz")
```

**Çıktım:**
```
(60000, 28, 28) (10000, 28, 28)
0.0 1.0
[7 2 1 0 4 1 4 9 5 9]      ← test setinin ilk 10 etiketi
```

> [!warning] İlk denemedeki hata
> `reshape(60000, 28, 28)` elle yazılmıştı → eğitimde çalışır, testte patlar:
> `ValueError: cannot reshape array of size 7840000 into shape (60000,28,28)` (7.840.000 = 10.000 × 784)
> **Ders:** Sayıyı elle yazma, başlıktan oku. (Kısa yol: `reshape(-1, 28, 28)`, -1 = "kendin hesapla". Ama başlığı okumak + `assert` yanlış dosyayı da yakalar.)

### Normalleştirme neden?
- Sinir ağları **küçük sayılarla** daha iyi çalışır. 0–255 gibi büyük değerler eğitimde hesapların patlamasına yol açabilir.
- `astype(np.float32)` önce ondalıklı sayıya çevirir, yoksa bölme küsuratlı çıkamaz.
- Yan fayda: yeni dizi oluştuğu için `frombuffer`'ın **salt okunur** sorunu da kalkar.
- Detay → [[Veri Tipi ve Normalleştirme]]

## Hangi kütüphane serbest?
Kural **modelin kendisi** için: konvolüsyon, ileri yön, backpropagation, optimizasyon **benim kodum** olmalı.

| Araç | Ne yapıyor? | Durum |
|---|---|---|
| `gzip` | dosyayı açıyor | ✅ Python'un kendi modülü |
| `matplotlib` | sadece çiziyor, ağla ilgisi yok | ✅ görselleştirme aracı |
| `numpy` | diziler ve matris çarpımı | 🟡 büyük ihtimalle serbest, **hocaya sor** |
| PyTorch / TensorFlow / Keras | katmanlar, backprop, optimizer hazır | ❌ yasak |

**Kural:** Kütüphane ağın **öğrenme işini** yapıyorsa yasak. Sadece **okuyor, gösteriyor, ölçüyorsa** genelde serbest.

> [!tip] Bağlantı
> [[Ham Bitlerden Görüntü Çözme]]'deki İnci Küpeli Kız challenge'ının aynısı. Fark: burada başlık var, genişliği tahmin etmem gerekmiyor.

İlgili: [[01 MNIST Nedir]] · [[00 Kütüphanesiz CNN - Ana Sayfa]] · [[Görüntü Bir Matristir]]
