---
tags: [cnn, mnist, backpropagation, relu, numpy]
oluşturma: 2026-12-09
---

# Gizli Katman ve Backpropagation

İkinci ağ: **784 → 128 → 10.** Arada 128 gizli nöron + ReLU.
**100 adım sonra: eğitim %91.9, test %92.55** (tek katman: %90.1)

## Neden gizli katman?
Tek katmanda **her rakamın tek kalıbı** vardı → çizgili / çizgisiz 7'yi aynı kalıba sığdırmaya çalışıyordu → ≈ %92'de takılır ([[04 Öğrenme - Gradient Descent]]).
Gizli katman: önce **küçük parçaları** (çizgi, kıvrım, halka) tanı, sonra rakamı **parçaların birleşimi** olarak tanı.

## Gizli nöron ne?
- **Bir nöron = `W1`'in bir sütunu** (784 ağırlık) + bir bias. Kodda ayrı bir nesne değil, sadece sayılar. "Nöron" bir benzetme.
- `np.random.randn(784, 128)` → **128 nöron tek seferde** oluştu.
- Her nöron **bir parçanın şablonu**: kalıbını resmin üstüne koyup "aradığım parça burada mı?" diye sorar.
  - `z1` (ham puan): pozitif = "görüyorum", negatif = "yok"
  - **ReLU:** negatifi 0 yapar → "görmediysen sus"
  - **Açık nöron** (çıktı > 0): "parçam burada, şu kadar güçlü"
  - **Kapalı nöron** (çıktı = 0): "parçam yok"
  - Açık / kapalı **resme göre değişir** (bir 7'de açılan nöron bir 0'da kapanabilir).
- **Kimse nöronlara ne arayacağını söylemiyor**, rastgele başlıyorlar, backprop her birini kaybı en çok azaltan parçaya doğru itiyor.

| Kod | Anlamı |
|---|---|
| `W1[:, 7]` | 7. nöronun **ne aradığı** (784 ağırlık) |
| `a1[:, 7]` | 7. nöronun 60.000 resmin her birinde **ne kadar açıldığı** |
| `a1[0]` | **ilk resmin parça listesi**: 128 sayı, yaklaşık yarısı 0 |

**Örnek** (3 nöron: üst çizgi, çapraz, halka):
```
7 resmi:  [0.9, 0.8, 0  ]   → "üst çizgi + çapraz, halka yok"
0 resmi:  [0,   0,   1.2]   → "sadece halka"
```
İkinci katman **piksellere değil bu listeye** bakıyor. [[CNN Katmanları]]'ndaki kedi örneği (`[sivri kulak: 0.9, bıyık: 0.8, …]`): o özellikler **gizli nöronlardan** geliyor.

## İleri yön
```python
def relu(z):
    return np.maximum(z, 0)

np.random.seed(0)
W1 = np.random.randn(784, 128) * np.sqrt(2 / 784)   # He başlatması
b1 = np.zeros(128)
W2 = np.random.randn(128, 10) * np.sqrt(2 / 128)
b2 = np.zeros(10)

z1 = X @ W1 + b1        # (60000, 128)  gizli nöronların ham puanı
a1 = relu(z1)           # (60000, 128)  ReLU'dan sonra
z2 = a1 @ W2 + b2       # (60000, 10)   rakamların puanı
olasiliklar = softmax(z2)
```
- **ReLU şart:** olmazsa `(X @ W1) @ W2 = X @ (W1 @ W2)` → iki katman = tek katman.
- **128:** keyfi, gizli nöron sayısı (64, 256 da olur).
- **He başlatması** `np.sqrt(2 / giriş_sayısı)`: ReLU'lu ağlarda sinyal katmandan katmana geçerken ne söner ne patlar.
- **Rastgele ağ:** kayıp 2.40, doğruluk %11.3, **sıfırlanan nöron oranı %49** → ağırlıklar sıfır etrafında rastgele, `z1` yarı yarıya artı/eksi, eksiler ReLU'da 0.
- Katman eklemek tek başına bir şey kazandırmaz: katman **neyi öğrenebileceğinin sınırını**, eğitim **öğrenmeyi** belirler.

## Geri yön: Backpropagation
**Soru:** Sondaki hatanın ne kadarı ilk katmandaki her ağırlığın suçu? Arada `W2` ve ReLU var.

> [!example] Şirket benzetmesi
> Şirket yanlış karar verdi (yanlış rakam). **Müdür** (çıktı katmanı) hatayı görür, suçu **çalışanlara** (gizli nöronlar) paylaştırır: kararı **en çok etkileyen** (W2) en çok payı alır. O gün **işe gelmeyen** (ReLU'nun kapattığı) suç almaz. Sonra her çalışan payına göre kendi işini (W1) düzeltir.
> Hata **sondan başa** taşınır → **geri yayılım**.

```python
# 1) Çıktı katmanı (tek katmandakinin aynısı)
dz2 = (olasiliklar - onehot) / N     # rakam puanlarının hatası
dW2 = a1.T @ dz2                      # X yerine a1: bu katmanın girdisi
db2 = dz2.sum(axis=0)

# 2) Hatayı gizli katmana taşı (YENİ KISIM)
da1 = dz2 @ W2.T                      # her gizli nöronun suç payı
dz1 = da1 * (z1 > 0)                  # ReLU kapısı: kapalı nöron suç almaz

# 3) Gizli katman (yine aynı kalıp)
dW1 = X.T @ dz1
db1 = dz1.sum(axis=0)
```

### İsim sözlüğü
**Sayı = katman numarası**, **`d` = "ne kadar değişmeli?" (gradyan)**

| İsim | Türkçesi | Şekil |
|---|---|---|
| `z1` | gizli nöronların ham puanı | 60000 × 128 |
| `a1` | gizli nöronların ReLU sonrası çıktısı | 60000 × 128 |
| `z2` | rakamların puanı | 60000 × 10 |
| `dz2` | rakam puanlarının hatası (= `hata / N`) | 60000 × 10 |
| `da1` | gizli nöronların suç payı | 60000 × 128 |
| `dz1` | ReLU'dan geçmiş suç payı | 60000 × 128 |
| `dW1`, `db1`, `dW2`, `db2` | ağırlıkların ne kadar değişeceği | **parametreyle aynı** |

Türkçe isimlerle aynı kod:
```python
gizli_puan   = X @ W1 + b1                    # z1
gizli_cikti  = relu(gizli_puan)               # a1
rakam_puani  = gizli_cikti @ W2 + b2          # z2
rakam_hatasi = (olasiliklar - onehot) / N     # dz2
gizli_suc    = rakam_hatasi @ W2.T            # da1
gizli_suc    = gizli_suc * (gizli_puan > 0)   # dz1
```

### Akış
```
İLERİ:  resim ─W1→ z1 ─ReLU→ a1 ─W2→ z2 ─softmax→ olasılıklar

GERİ:   olasılıklar − doğru cevap = dz2
          ├→ dW2 = a1.T @ dz2
          └─W2 ters→ da1 ─ReLU kapısı→ dz1
                                         └→ dW1 = X.T @ dz1
```
**Gerçekten yeni olan tek şey `da1` ve `dz1`.** Gerisi tek katmanın tekrarı.
**Kalıp:** her katmanda **girdinin transpozu @ o katmanın hatası**. Katman sayısı ne olursa olsun (CNN'de de) aynı.

### Satır satır
- **`/ N` başta, `mean` yerine `sum`:** `mean = sum / adet`. Bölmeyi `dz2`'de bir kere yaptık → sonra sadece toplamak yeter. Sonuç aynı, `/N` yazmayı unutma riski yok.
  ```
  [2, 4, 6].mean() = 4      ([2, 4, 6] / 3).sum() = 4
  ```
- **`da1 = dz2 @ W2.T`:** bir gizli nöronun suçu = Σ (rakamın hatası × nöronun o rakama ağırlığı)
  ```
  doğru cevap 1, rakam hataları:     [+0.1, −0.9, +0.1]
  7. nöronun rakamlara ağırlıkları:  [ 0.5,  2.0, −0.3]
  suç = 0.05 − 1.80 − 0.03 = −1.78   → EKSİ: "daha çok açılmalıydın"
  ```
  (1'i güçlü destekliyor, 1 de artması gereken rakam.) Yanlış rakamı destekleyen nöron **artı** suç alır → "daha az açıl".
- **`W2.T` neden?** `W2` (128, 10) = nöron → rakam. Geri yönde **rakam → nöron** gidiyoruz. İleri yönde sinyal `W2` ile soldan sağa, geri yönde hata `W2.T` ile sağdan sola: **aynı kablolar, ters yön.**
- **`dz1 = da1 * (z1 > 0)`:** `(z1 > 0)` açıklarda 1, kapalılarda 0 → kapalıların suçu sıfırlanır. **`*`** (eleman eleman), `@` değil.
- **Kural:** her gradyan **parametresiyle aynı şekilde** → `(784, 128) (128,) (128, 10) (10,)` ✓

## Eğitim döngüsü
```python
ogrenme_orani = 0.5
for adim in range(100):
    z1 = X @ W1 + b1                              # 1) ileri
    a1 = relu(z1)
    z2 = a1 @ W2 + b2
    olasiliklar = softmax(z2)
    kayip = cross_entropy(olasiliklar, egitim_etiketleri)            # 2) ölç
    dogruluk = (np.argmax(z2, axis=1) == egitim_etiketleri).mean()

    dz2 = (olasiliklar - onehot) / N              # 3) geri
    dW2 = a1.T @ dz2
    db2 = dz2.sum(axis=0)
    da1 = dz2 @ W2.T
    dz1 = da1 * (z1 > 0)
    dW1 = X.T @ dz1
    db1 = dz1.sum(axis=0)

    W1 = W1 - ogrenme_orani * dW1                 # 4) DÖRT parametrenin hepsi
    b1 = b1 - ogrenme_orani * db1                 #    (unutulan öğrenmez, rastgele kalır)
    W2 = W2 - ogrenme_orani * dW2
    b2 = b2 - ogrenme_orani * db2

    if adim % 10 == 0:
        print(adim, "kayıp:", kayip, "doğruluk:", dogruluk)

# Test: iki katmandan geçir
X_test = test_resimleri.reshape(10000, 784)
test_z2 = relu(X_test @ W1 + b1) @ W2 + b2
print("Test doğruluğu:", (np.argmax(test_z2, axis=1) == test_etiketleri).mean())
```

## Sonuçlar
| Adım | Kayıp | Eğitim doğruluğu |
|---|---|---|
| 0 | 2.404 | %11.3 |
| 10 | 0.758 | %79.2 |
| 20 | 0.620 | %79.4 |
| 30 | 0.438 | %87.9 |
| **40** | **0.449 ↑** | **%86.4 ↓** |
| 50 | 0.349 | %90.1 |
| 90 | 0.284 | %91.9 |

**Test doğruluğu: %92.55**

| 100 adım | Tek katman | İki katman |
|---|---|---|
| Son kayıp | 0.401 | **0.284** |
| Eğitim | %89.3 | **%91.9** |
| **Test** | %90.1 | **%92.55** |

> [!warning] 40. adımda kayıp yükseldi
> Öğrenme oranı (0.5) bu ağ için **biraz büyük** → vadinin dibini aşıp karşı yamaca basıp geri dönmek. 20. adımdaki duraksama da aynı sebep. Sonunda yine iniyor.
> - **Çok küçük** → yavaş
> - **Çok büyük** → zıplıyor
> - **Daha da büyük** → patlıyor (`nan`)
> Deneme: `ogrenme_orani = 0.2` → daha düzgün ama daha yavaş iniş.

- Daha **yavaş** çalışıyor: her adımda 60.000 resim iki katmandan ileri + geri. Mini-batch ile hızlanacak.
- 100.000'den fazla ağırlığa rağmen aynı adım sayısında tek katmandan iyi → **gizli nöronlar işe yarıyor.**

İlgili: [[04 Öğrenme - Gradient Descent]] · [[CNN Katmanları]] · [[Gradyan ve Piksel Duyarlılığı]] · [[00 Kütüphanesiz CNN - Ana Sayfa]]
