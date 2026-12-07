---
tags: [cnn, mnist, gradient-descent, numpy]
oluşturma: 2026-12-07
---

# Öğrenme: Gradient Descent

Tek katmanlı ağı (784 → 10) eğittim. **Rastgele ağ %5 → 100 adım sonra eğitimde %89.3, testte %90.1.**
Kodun hiçbir yerinde "5 şöyle görünür" yazmadım. Sadece "yanlışsan şu yöne düzelt" dedim, gerisini ağ 60.000 örnekten çıkardı.

## Büyük resim: sisli dağdan inmek
Kayıp, ağırlıklara bağlı bir sayı. Sisli bir dağdasın, etrafı göremiyorsun ama ayağının altındaki eğimi hissediyorsun → her adımda **eğimin aşağı doğru olduğu yöne** küçük bir adım.
- **Eğim = gradyan:** "Bu ağırlığı biraz artırırsam kayıp artar mı azalır mı, ne kadar?"
- **Adım = güncelleme:** her ağırlığı gradyanın **tersi** yönünde kaydır
- **Adım büyüklüğü = öğrenme oranı (learning rate)**

Andrew Ng kursundaki gradient descent'in aynısı → [[Model Nasıl Öğrenir]]. Burada 7.850 parametre (784 × 10 + 10) aynı anda.

## 1. Hata sinyali
Softmax + cross-entropy'nin puanlara göre gradyanı çok basit:
> **hata = olasılıklar − doğru cevap (one-hot)**

**One-hot:** ağın vermesini **istediğimiz** olasılıklar → doğru rakamda 1, diğerlerinde 0.
```
etiket 5 → [0, 0, 0, 0, 0, 1, 0, 0, 0, 0]
```
```python
N = len(egitim_etiketleri)
onehot = np.zeros((N, 10))
onehot[np.arange(N), egitim_etiketleri] = 1   # cross-entropy'deki OKUMA yöntemiyle YAZMA
```
- `np.arange(N)` → `[0, 1, …, 59999]` (**0'dan** başlar). İkisi de sabit liste, **değişmiyor**.
- NumPy iki listeyi yan yana koyup aynı sıradakileri eşleştirir → `(0,5) (1,0) (2,4)…` → bütün hücrelere aynı anda 1 yazar (Python'daki `zip` gibi). Tek şart: aynı uzunluk.
- Döngü karşılığı: `for i in range(N): onehot[i, egitim_etiketleri[i]] = 1` (aynı sonuç, çok daha yavaş)

İlk resim (gerçekte 5):
```
ağın verdiği: [0.112 0.103 0.103 0.092 0.077  0.088 0.098 0.109 0.113 0.106]
istenen:      [0     0     0     0     0      1     0     0     0     0    ]
hata[0]:      [0.112 0.103 0.103 0.092 0.077 −0.912 0.098 0.109 0.113 0.106]
```
- `hata` (60000, 10): **her satır bir resim, her sütun bir rakam.** `hata[0]` = ilk resmin 10 rakam için hatası ("5 için hatalar" değil).
- **−0.912** → "5'e çok az olasılık verdin, puanını **artır**"
- **+0.1** civarı → "bunlara gereksiz olasılık verdin, **azalt**"
- Ağ tam doğru olsa hata her yerde 0.

## 2. Hatadan ağırlıklara
Hata **puanların** nasıl değişmesi gerektiğini söylüyor, ama biz sadece **ağırlıkları** değiştirebiliriz.
> `W[p, r]` değişimi = **p. pikselin parlaklığı × r. rakamın hatası** (bütün resimlerin ortalaması)

- **Parlak piksel** (gerçekte 5 olan resimde) → "5" ağırlığı **artar**, diğer rakamlarınki **azalır**
- **Siyah piksel (0)** → 0 × hata = 0 → **hiçbir şey değişmez** (puana katkı yapmadı)

```python
dW = X.T @ hata / N        # (784, 60000) @ (60000, 10) → (784, 10) = W ile aynı şekil
db = hata.mean(axis=0)     # (10,)
```

## 3. Güncelleme ve döngü
```python
ogrenme_orani = 0.5
for adim in range(100):
    puanlar = X @ W + b                           # 1) ileri yön
    olasiliklar = softmax(puanlar)
    kayip = cross_entropy(olasiliklar, egitim_etiketleri)            # 2) kayıp
    dogruluk = (np.argmax(puanlar, axis=1) == egitim_etiketleri).mean()
    hata = olasiliklar - onehot                   # 3) hata → gradyan (HER TURDA!)
    dW = X.T @ hata / N
    db = hata.mean(axis=0)
    W = W - ogrenme_orani * dW                    # 4) tersi yönde adım
    b = b - ogrenme_orani * db
    if adim % 10 == 0:                            # her 10 adımda bir yazdır
        print(adim, "kayıp:", kayip, "doğruluk:", dogruluk)
```

> [!bug] Yaptığım hata: `hata` döngünün dışındaydı
> `W`, `puanlar`, `olasiliklar` her turda güncelleniyordu ama `hata` ilk adımdaki eski değerde kaldı → `dW` her turda **aynı** → ilk adımdaki eğimi hatırlayıp 100 adım hep o yöne yürümek gibi. Vadiyi geçip karşı yamaca tırmanırsın.
> **Ders:** Döngüde, değişen bir şeye bağlı olan her şey **döngünün içinde** yeniden hesaplanmalı.

İlk tek adımda: ilk resme verilen "5" olasılığı %8.8 → %10.4. Ağ ilk kez bir şey öğrendi.

## Sonuçlar
| Adım | Kayıp | Eğitim doğruluğu |
|---|---|---|
| 0 | 2.315 | %5.2 |
| 10 | 0.781 | %84.0 |
| 20 | 0.603 | %86.1 |
| 50 | 0.459 | %88.2 |
| 90 | 0.401 | %89.3 |

**Test doğruluğu: %90.1**, hiç görmediği 10.000 resimde, eğitimdekinden bile biraz iyi → **ezberlememiş, genelleştirmiş** (overfitting yok).
```python
X_test = test_resimleri.reshape(10000, 784)
test_dogrulugu = (np.argmax(X_test @ W + b, axis=1) == test_etiketleri).mean()
```
- **İlk 10 adımda büyük sıçrama, sonra yavaşlama:** dik yamaçta her adım çok indirir, vadiye yaklaştıkça zemin düzleşir, gradyan küçülür.

## Ağ ne öğrendi? Ağırlık şablonları
`W[:, r]` → 784 ağırlık → `reshape(28, 28)` → **ağın r rakamını nasıl gördüğü**

```python
sinir = np.abs(W).max()
plt.figure(figsize=(15, 2))
for r in range(10):
    plt.subplot(1, 10, r + 1)
    plt.imshow(W[:, r].reshape(28, 28), cmap="RdBu", vmin=-sinir, vmax=sinir)
    plt.title(str(r))
    plt.axis("off")
plt.tight_layout()
plt.show()
```
- 🔵 **Mavi = pozitif:** "burası parlaksa bu rakam olma ihtimali **artar**"
- 🔴 **Kırmızı = negatif:** "burası parlaksa bu rakam **değildir**"
- ⚪ **Beyaz = 0:** fark etmez

> [!warning] `vmin` / `vmax` olmadan yanıltıcı
> `imshow` her kareyi **kendi** min/max'ına göre renklendirir → beyaz her zaman 0 demek değil, kareler karşılaştırılamaz (1, 8, 9 kıpkırmızı görünmüştü). `vmin=-sinir, vmax=sinir` → hepsi aynı cetvel, **beyaz = tam 0**.

Okuma:
- **0:** ortada **kırmızı leke**, etrafında mavi halka → "halka varsa 0 olabilir, ama **ortası** parlaksa kesinlikle 0 değil"
- **1:** ortada ince **dikey mavi çizgi**, etrafı kırmızı → "dik çizgi 1'dir, ama yanlar da doluysa değil (1 incedir)"
- **7:** üstte yatay çizgi (şapka) + aşağı inen eğim
- **Kenarlar bembeyaz:** MNIST'te köşe pikselleri **her zaman siyah** → `piksel × hata = 0` → ağırlıkları hiç değişmedi, başlangıçtaki ≈0 değerinde kaldı. Yukarıdaki "siyah piksel öğrenmez" kuralının kanıtı.

**Nasıl karar veriyor?** 10 şablonu resmin üstüne **kalıp** gibi koyuyor: parlak pikseller maviye denk geliyorsa puan yüksek, kırmızıya denk geliyorsa düşük. `X @ W` tam olarak bu.

## Sınır: neden ≈ %92'de takılır?
**Her rakam için tek kalıp** var. Ama 7'ler çizgili / çizgisiz, 1'ler eğik / dik yazılıyor → tek kalıp bu çeşitliliği yakalayamaz.
→ **Gizli katman:** ağ birden fazla küçük "parça kalıbı" (çizgi, kıvrım, halka) öğrenir, rakamları parçaların birleşimi olarak tanır. CNN bu fikrin bir adım ötesi.

İlgili: [[03 İleri Yön, Softmax ve Kayıp]] · [[Model Nasıl Öğrenir]] · [[Gradyan ve Piksel Duyarlılığı]] · [[00 Kütüphanesiz CNN - Ana Sayfa]]
