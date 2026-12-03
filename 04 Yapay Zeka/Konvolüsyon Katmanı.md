---
tags: [görüntü-işleme, yapay-zeka, cnn, pytorch]
aliases: [Conv2d, Convolutions from Scratch, Sıfırdan Konvolüsyon]
kaynak: "AI Engineering from Scratch – Phase 04, Lesson 02: Convolutions from Scratch"
---

# Konvolüsyon Katmanı (Sıfırdan)

> [!important] Tek cümlede
> Konvolüsyon, resmin üzerinde kaydırılan **küçük bir tam bağlı (FC) katman**. Her konumda **aynı ağırlıklar** kullanılıyor.

Kernel'in ne olduğu ve elle hesap → [[Konvolüsyon ve Kernel]]. Bu not, o işlemin bir **sinir ağı katmanı** olarak nasıl çalıştığını anlatıyor.

## Sorun: neden FC katman yetmiyor?
224×224 RGB resmi doğrudan FC katmana verelim:
```
Giriş sayısı      = 224 × 224 × 3 = 150.528
1000 nöronlu katman = 150.528 × 1000 ≈ 150 milyon ağırlık   ← daha hiçbir şey öğrenmeden!
```
Daha kötüsü: FC katman her piksel konumunu **bağımsız** görür. Sol üstteki köpek ile sağ alttaki köpek onun için alakasız iki desen. Kedi 3 piksel kaysa konsepti baştan öğrenmesi gerekir.

Bir görüntü modelinin ihtiyaç duyduğu 2 özellik:
| Özellik | Anlamı | FC | Konvolüsyon |
|---|---|---|---|
| **Ağırlık paylaşımı** (parameter sharing) | Aynı desen bulucu her yerde çalışır | ✗ | ✓ |
| **Öteleme eşdeğerliği** (translation equivariance) | Girdi kayarsa çıktı da aynı kadar kayar | ✗ | ✓ |

Konvolüsyon ikisini de bedavaya verir. Arkasındaki varsayım: **yakın pikseller birbiriyle ilişkili** ve **aynı desen resmin her yerinde çıkabilir**. Görüntüler için doğru varsayım bu, CNN'lerin 2012–2020 arası ImageNet'te baskın olmasının sebebi de bu.

> [!note] Konvolüsyon derin öğrenme için icat edilmedi
> JPEG sıkıştırma, Photoshop'taki Gaussian blur, endüstriyel kenar tespiti, ses filtreleri: hepsi aynı işlem → [[Yumuşatma Filtreleri]], [[Kenar Tespiti]]

## Elle örnek: 5×5 giriş, 3×3 kernel (padding yok, stride 1)
```
Giriş X:            Kernel W:
1 2 0 1 2            1  0 -1
0 1 3 1 0            2  0 -2
2 1 0 2 1            1  0 -1
1 0 2 1 3
2 1 1 0 1
```
`Y[0,0]` = sol üstteki 3×3 pencere ile W'nin eleman eleman çarpımlarının toplamı:
```
1·1 + 2·0 + 0·(−1)
0·2 + 1·0 + 3·(−2)
2·1 + 1·0 + 0·(−1)    = 1 − 6 + 2 = −3
```
Kernel sığabildiği her konuma kayar → çıktı **3×3**:
```
−3   0   3
 0  −3   0
 1  −2  −3
```
Stride 2 ile sadece (0,0), (0,2), (2,0), (2,2) konumları → çıktı **2×2**: `[[−3, 3], [1, −3]]`

## Çıktı boyutu
```
H_out = floor((H − K + 2P) / S) + 1
```
Tablo, padding türleri ve "same" padding → [[Konvolüsyon ve Kernel]]

- **Padding olmazsa** her konvolüsyon resmi küçültür: 20 tane 3×3 üst üste → 224 → 184. Kenarlarda hesap boşa gider, residual bağlantılar için boyutlar uyuşmaz → [[CNN Katmanları]]
- **Stride 2**, ayrı bir pooling katmanı olmadan resmi yarıya indirmenin klasik yolu. ResNet, ConvNeXt, MobileNet bir yerlerde max-pool yerine stride'lı konvolüsyon kullanır.

## Çok kanallı giriş
RGB girişte 3×3 kernel aslında **3×3×3'lük bir küp**: her giriş kanalı için bir 3×3 dilim. Her konumda üç dilimin çarpımları **toplanır**, üstüne bias eklenir → tek bir sayı.
```
Giriş:         (C_in, H, W)            3 × 5 × 5
Tek kernel:    (C_in, K, K)            3 × 3 × 3   → çıktı (1, H', W'), tek bir 2B harita
Katman ağırlığı: (C_out, C_in, K, K)   64 × 3 × 3 × 3
Çıktı:         (C_out, H', W')         64 × 3 × 3
```
**Her çıkış kanalı = ayrı bir kernel = ayrı bir desen bulucu.** 64 çıkış kanalı, 64 farklı desen aranıyor demek.

### Parametre sayısı (model planlarken hep hesaplanır)
```
C_out × C_in × K × K + C_out      (sondaki C_out: her kernel'in 1 bias'ı)
```
Örnek: 3 kanallı girişte 64 kanallı 3×3 konvolüsyon
```
64 × 3 × 3 × 3 + 64 = 1728 + 64 = 1792 parametre
```
FC'nin 150 milyonuna göre çok ucuz. Sebebi ağırlık paylaşımı: parametre sayısı **resim boyutuna bağlı değil**.

## Sıfırdan kod (NumPy)
**1. Padding:**
```python
import numpy as np

def pad2d(x, p):
    if p == 0:
        return x
    h, w = x.shape[-2:]
    out = np.zeros(x.shape[:-2] + (h + 2*p, w + 2*p), dtype=x.dtype)
    out[..., p:p+h, p:p+w] = x
    return out
```
`x.shape[:-2]` hilesi: son iki eksen dışındakileri olduğu gibi bırakır. Aynı fonksiyon `(H, W)`, `(C, H, W)` ve `(N, C, H, W)` için çalışır.

**2. İç içe döngülerle konvolüsyon (referans sürüm):**
```python
def conv2d_naive(x, w, b=None, stride=1, padding=0):
    c_in, h, w_in = x.shape
    c_out, c_in_w, kh, kw = w.shape
    assert c_in == c_in_w

    x_pad = pad2d(x, padding)
    h_out = (h + 2*padding - kh) // stride + 1
    w_out = (w_in + 2*padding - kw) // stride + 1

    out = np.zeros((c_out, h_out, w_out), dtype=np.float32)
    for oc in range(c_out):                 # her çıkış kanalı (her kernel)
        for i in range(h_out):              # her çıktı satırı
            for j in range(w_out):          # her çıktı sütunu
                hs, ws = i * stride, j * stride
                patch = x_pad[:, hs:hs+kh, ws:ws+kw]     # (C_in, K, K) pencere
                out[oc, i, j] = np.sum(patch * w[oc])    # C_in, K, K üzerinden toplam
        if b is not None:
            out[oc] += b[oc]
    return out
```
Yavaş ama belirsizlik yok. Daha hızlı sürümler bununla karşılaştırılarak doğrulanır → [[im2col]]

**3. Doğrulama: Sobel X ile basamak resmi**
```python
img = np.zeros((1, 16, 16), dtype=np.float32)
img[:, :, 8:] = 1.0                          # sol yarı 0, sağ yarı 1

sobel_x = np.array([[[-1, 0, 1],
                     [-2, 0, 2],
                     [-1, 0, 1]]], dtype=np.float32)[None]   # (1, 1, 3, 3)
y = conv2d_naive(img, sobel_x, padding=1)
print(y[0].round(1))
```
Kendim çalıştırınca orta satırlarda çıkan:
```
sütun:  0 … 6   7   8   9 … 14   15
        0 … 0   4   4   0 … 0    −4
```
> [!warning] Ders sadece "7. sütun" diyor, ama:
> - **7 ve 8. sütunların ikisi de** 4 çıkıyor. İkisi de basamağa komşu: 7'nin sağında 1 var, 8'in solunda 0 var. Türev iki piksel genişliğinde çıkıyor.
> - **15. sütunda −4** var. Bu gerçek bir kenar değil, **sıfır padding'in yan etkisi**: sağ kenardaki 1'lerin yanına yapay 0'lar eklendi. "Reflect" ya da "replicate" padding bunu engeller.
> - En üst ve en alt satırda 4 yerine 3 çıkıyor, sebep yine padding.

## Padding türleri
| Tür | Kenara ne eklenir? | Nerede? |
|---|---|---|
| **zero** | 0 | En yaygın, PyTorch varsayılanı |
| **reflect** | Kenarın aynadaki yansıması | Üretici (generative) modeller, sert kenar oluşmasın |
| **replicate** | Kenar pikselinin kopyası | Kenar artefaktını azaltmak |
| **circular** | Karşı kenar (sarmal) | Halka/torus şeklindeki problemler |

OpenCV'deki karşılıkları: `cv2.BORDER_CONSTANT`, `BORDER_REFLECT_101` (varsayılan), `BORDER_REPLICATE`, `BORDER_WRAP`.

## El yapımı kernel'ler
Eğitim olmadan tek bir konvolüsyon katmanının neler yapabildiği:
| Kernel | Ağırlıklar | Etkisi |
|---|---|---|
| Identity | ortası 1, gerisi 0 | Hiçbir şey, resmi olduğu gibi verir |
| Blur | hepsi 1/9 | Yumuşatır |
| Sharpen | `[[0,−1,0],[−1,5,−1],[0,−1,0]]` | Merkezi çevresine karşı güçlendirir, kenarlar netleşir |
| Sobel X | `[[−1,0,1],[−2,0,2],[−1,0,1]]` | Dikey kenarlar |
| Sobel Y | `[[−1,−2,−1],[0,0,0],[1,2,1]]` | Yatay kenarlar |
| Kenar (Laplacian benzeri) | ortası 8, çevresi −1 | Düz bölgeleri siler, her yöndeki kenarları parlatır |

**Sharpen neden işe yarar?** `5·merkez − 4 komşu = merkez + (4·merkez − 4 komşu)`, yani resmin kendisi + Laplacian. Düz bölgede değişmez, kenarda farkı büyütür.

AlexNet ve VGG'nin eğitilmiş ilk katmanları tam olarak bu tür kenar ve leke bulucuları **kendiliğinden** öğrenmiş. Görev ne olursa olsun, iyi bir görüntü modeli önce kenar bulmalı.

## PyTorch'ta
```python
import torch, torch.nn as nn

conv = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, stride=1, padding=1)
print(conv.weight.shape)                         # (64, 3, 3, 3) → (C_out, C_in, K, K)
print(conv.bias.shape)                           # (64,)
print(sum(p.numel() for p in conv.parameters())) # 1792

x = torch.randn(8, 3, 224, 224)                  # 8 resimlik batch, NCHW
print(conv(x).shape)                             # (8, 64, 224, 224)
```
- `padding=0` → 222×222
- `stride=2` → 112×112
- Aynı formül. `nn.Conv2d` = bizim fonksiyon + otomatik türev (autograd) + GPU/cuDNN optimizasyonu.
- Girdi NCHW olmalı → [[HWC ve CHW]]

> [!note] Küçük bir isim notu
> Derin öğrenmede "konvolüsyon" denen işlem matematiksel olarak **çapraz korelasyon** (kernel ters çevrilmeden kaydırılıyor). Kernel zaten öğrenildiği için fark etmiyor, ama sinyal işleme kitabında formül ters çevrilmiş kernel ile yazılır.

## Kontrol soruları
1. **224×224 RGB, `kernel_size=3, stride=1, padding=0` → çıktı?** → **222×222** (`224 − 3 + 1`)
2. **`in_channels=3, out_channels=64, kernel_size=3`, bias var → parametre?** → **1792** (`64·3·3·3 + 64`)

İlgili: [[im2col]], [[Alıcı Alan]], [[CNN Katmanları]], [[Konvolüsyon ve Kernel]]
