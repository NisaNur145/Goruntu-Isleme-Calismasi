---
tags: [cnn, mnist, softmax, cross-entropy, numpy]
oluşturma: 2026-12-06
---

# İleri Yön, Softmax ve Kayıp

İlk ağ: **tek katman, 784 → 10.** Gizli katman yok, her piksel doğrudan 10 rakamın puanına bağlı. (Yol haritasındaki 784 → 128 → 10'dan önce işin özünü en sade hâliyle görmek için.)

4 parça:
1. **İleri yön:** resim → 10 puan
2. **Softmax:** puanlar → olasılıklar
3. **Kayıp (cross-entropy):** "ne kadar yanlışım?" tek sayıyla
4. **Öğrenme:** ağırlıkları kaybı azaltacak yönde düzelt *(sıradaki not)*

## 1. İleri yön

```python
X = egitim_resimleri.reshape(60000, 784)   # her SATIR bir resim, her SÜTUN bir piksel
np.random.seed(0)                          # rastgele sayıları sabitle
W = np.random.randn(784, 10) * 0.01        # 784 piksel × 10 rakam, küçük rastgele sayılar
b = np.zeros(10)                           # 10 bias, sıfırdan başlar

puanlar = X @ W + b                        # (60000, 784) @ (784, 10) → (60000, 10)
```

- **Düzleştirme:** 28×28 → 784. Satırlar yan yana dizilir: `[[1,2],[3,4]] → [1,2,3,4]`
- **Boyut kuralı:** `(1×784) @ (784×10) = (1×10)`: ortadakiler eşleşir, dıştakiler kalır.
- **`np.random.seed(0)`:** değer döndürmez, rastgele sayı üretecinin **başlangıç noktasını** ayarlar → her çalıştırmada aynı "rastgele" sayılar → hata ararken sonuçlar değişmez. `0` özel değil.
- **`randn`:** normal dağılım (çoğu 0'a yakın, ±3 arası). `* 0.01` → küçült, yoksa puanlar büyük çıkar.
- **Neden sıfır değil rastgele?** Tek katmanda sıfır da çalışırdı, ama çok katmanlı ağda hepsi aynı başlarsa gizli nöronlar hep aynı şeyi öğrenir.
- **`@` vs `*`:** `@` matris çarpımı (çarp + topla), `*` eleman eleman çarpım. Öncelik: `X @ W + b = (X @ W) + b`
- **Broadcasting:** `b` (10,) ama `X @ W` (60000, 10) → NumPy `b`'yi **her satıra** ekler.

### Tahmin ve doğruluk
```python
tahminler = np.argmax(puanlar, axis=1)               # axis=1 → her satırın içinde en büyük
dogruluk = (tahminler == egitim_etiketleri).mean()   # True=1, False=0 → doğru oranı
```
**Rastgele ağ: %5.2** (tahminim %30'du 😅)
- Hiçbir şey bilmeyen model 10 seçenekten rastgele seçer → **≈ %10**. Bu bir **alt sınır**: ağ bunu geçmiyorsa hiçbir şey öğrenmemiştir.
- Tam %10 değil çünkü ağırlıklar rastgele ama **sabit** → bazı rakamları sistematik olarak tercih ediyor (tahminlerde 8 ve 9 çok sık). `np.bincount(tahminler)` ile görülür.

> [!bug] `AxisError: axis 1 is out of bounds for array of dimension 1`
> `puanlar` hâlâ `X[0] @ W + b` idi → tek resim, (10,), tek boyut. `axis=1` yok.
> **Hata okuma:** en alttaki satır asıl mesaj; kendi dosyanın adı geçen satır hatanın yeri.
> **Alışkanlık:** `print(dizi.shape)`. NumPy hatalarının çoğu "şekil sandığım gibi değil".

## 2. Softmax: puanlar → olasılıklar
1. Her puanın üstelini al (`e^puan`) → hepsi pozitif, büyükler öne çıkar
2. Satırın toplamına böl → toplam 1

```
puanlar:  [2.0,  1.0,  0.1]
e^puan:   [7.39, 2.72, 1.11]   toplam 11.22
softmax:  [0.66, 0.24, 0.10]
```

```python
def softmax(puanlar):
    puanlar = puanlar - np.max(puanlar, axis=1, keepdims=True)   # taşmayı önle
    puanlar = np.exp(puanlar)
    toplamlar = np.sum(puanlar, axis=1, keepdims=True)           # (60000, 1)
    return puanlar / toplamlar
```
Rastgele ağda her olasılık ≈ %10 (ağ hiçbir rakamdan emin değil). Her satırın toplamı 1 ✓

### `keepdims=True` ve broadcasting kuralı
- `np.sum(p, axis=1)` → `(60000,)` düz dizi
- `np.sum(p, axis=1, keepdims=True)` → **`(60000, 1)`** dikey sütun

Kural: şekiller **sağdan** karşılaştırılır, her boyut **eşit** olmalı ya da biri **1** olmalı (1 olan uzatılır).
```
puanlar   (60000, 10)
toplamlar (60000,  1)   → 1, 10'a uzar ✓ → her satır kendi toplamına bölünür

.T ile    (    1, 60000) → 10 ≠ 60000 ✗ HATA
```
İnternetteki "transpoz al" önerileri `keepdims` kullanmayan kodlar için. `keepdims` ile gerek yok.

### Neden max'ı çıkarıyoruz?
- Eğitimden sonra puanlar büyür → `np.exp(1000)` = sonsuz → `nan` → eğitim bozulur.
- Max'ı çıkarınca en büyük **0**, diğerleri **eksi** → `e^0 = 1`, eksi üsler 1'den küçük → **taşma imkânsız**.
- **Sonuç değişmez:** softmax farklara bakar, herkesten aynı sayıyı çıkarmak farkları değiştirmez.
```
e^(a−m) / Σe^(b−m) = e^a·e^(−m) / (e^(−m)·Σe^b) = e^a / Σe^b     (e^(−m) sadeleşir)
```
Örnek: `[2, 1, 0.1]` ve `[0, −1, −1.9]` → ikisi de `[0.66, 0.24, 0.10]`
- **Benzetme:** herkes bir basamak aşağı inse boy sıralaması değişmez.
- Fonksiyon içindeki `puanlar = ...` dışarıdaki `puanlar`'ı değiştirmez (yeni dizi, yerel isim).

## 3. Kayıp: cross-entropy
> **Kayıp = −log(ağın doğru rakama verdiği olasılık)**, sonra bütün resimlerin ortalaması

| Doğruya verilen olasılık | Kayıp |
|---|---|
| 1.0 | 0 |
| 0.5 | 0.69 |
| 0.1 (rastgele) | **2.30** |
| 0.01 | 4.61 |

**"Doğru rakama verilen olasılık" nereden?** Zaten `olasiliklar` matrisinde. Etiket **hangi sütuna bakılacağını** söyler:
```
ilk resim: etiket 5 → olasiliklar[0][5] = 0.088 → kayıp = −log(0.088) ≈ 2.43
```

```python
def cross_entropy(olasiliklar, etiketler):
    N = len(etiketler)
    dogru_olasiliklar = olasiliklar[np.arange(N), etiketler]   # her satırdan etiketin sütunu
    kayiplar = -np.log(dogru_olasiliklar)
    return kayiplar.mean()
```
`olasiliklar[np.arange(N), etiketler]` → satırlar `[0,1,2,…]` ile sütunlar `[5,0,4,…]` ikişer eşleşir → `[0][5], [1][0], [2][4], …`

**Sonuç: `Kayıp: 2.3152`** ✓ Beklenen ≈ −ln(0.1) = 2.3026
Biraz üstünde, çünkü rastgele ağ tam eşit dağıtmıyor (taraflı). **İleri yön + kayıp doğru** → klasik sağlama.

> [!tip] İleride: `log(0)`
> Ağ yanlış bir rakamdan çok emin olursa doğru rakamın olasılığı 0'a yuvarlanabilir → `log(0) = −∞` → kayıp sonsuz. Yaygın çözüm: `np.log(p + 1e-12)`

İlgili: [[02 MNIST Dosyalarını Okumak]] · [[CNN Katmanları]] (FC katmanı) · [[Model Nasıl Öğrenir]] (cost function) · [[00 Kütüphanesiz CNN - Ana Sayfa]]
