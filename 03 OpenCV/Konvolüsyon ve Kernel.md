---
tags: [görüntü-işleme, opencv, temel]
---

# Konvolüsyon ve Kernel

**Kernel (çekirdek):** Filtrenin küçük sayı matrisi (genelde 3×3, 5×5).
**Konvolüsyon:** Kernel resmin üzerinde kayar. Her konumda altındaki pikseller kernel'deki sayılarla çarpılıp toplanır, sonuç yeni piksel değeri olur. CNN'deki işlemin aynısı.

Filtreleri birbirinden ayıran tek şey **kernel'in içindeki sayılar**:
```
Ortalama (blur)      Gaussian              Sobel X              Laplacian
  1  1  1              1  2  1              -1  0  +1             0  1  0
  1  1  1  × 1/9       2  4  2  × 1/16      -2  0  +2             1 -4  1
  1  1  1              1  2  1              -1  0  +1             0  1  0
```
- **Yumuşatma kernel'lerinin toplamı 1** (1/9, 1/16 çarpanları bundan) → resmin parlaklığı değişmez.
- **Kenar kernel'lerinin toplamı 0** → düz bölgeler 0 (siyah) çıkar.
- **Çekirdek boyutu neden tek sayı?** Bir merkez piksel olması gerektiği için.

## Elle örnek: Sobel X
```
 50  50  200
 50  50  200    (-1×50 + 1×200) + (-2×50 + 2×200) + (-1×50 + 1×200)
 50  50  200    = 150 + 300 + 150 = 600 → güçlü kenar
```
Her yeri 50 olan düz bölgede aynı hesap 0 çıkar → kenar yok.

## Sobel'in içinde zaten yumuşatma var
Sobel X'in sütunlarına yukarıdan aşağı bak: `1, 2, 1`. Bu Gaussian.
```
dikeyde yumuşat [1 2 1]  ×  yatayda türev al [-1 0 +1]  =  Sobel X
```
Bu yüzden Sobel, düz türeve göre gürültüye daha az duyarlı. Gürültü fazlaysa yine de öncesinde ayrıca `GaussianBlur` uygulanır (Canny'nin yaptığı gibi).

## Çıktı boyutu: stride ve padding
```
çıkış = floor((W − K + 2P) / S) + 1
```
`W` giriş genişliği, `K` kernel boyutu, `P` her kenara eklenen dolgu, `S` adım (stride).
- **Padding (P):** Kernel'in kenar piksellere de ulaşması için çevreye piksel eklenir, boyut korunabilir.
- **Stride (S):** Kernel kaç piksel atlayarak kayıyor. Büyüdükçe çıktı küçülür.
- **"same" padding:** P, çıktı girişle aynı boyutta olacak şekilde seçilir. Stride 1 ve tek sayı K için `P = (K − 1) / 2` (K=3 → P=1, K=5 → P=2, K=7 → P=3).
- **"valid" padding:** P = 0, çıktı `K − 1` kadar küçülür.

| W | K | S | P | Hesap | Çıkış |
|---|---|---|---|---|---|
| 32 | 3 | 1 | 1 | (32 − 3 + 2) / 1 + 1 | **32** (same) |
| 32 | 3 | 1 | 0 | (32 − 3) / 1 + 1 | **30** (valid) |
| 32 | 3 | 2 | 1 | floor(31 / 2) + 1 | **16** (yarıya indirme) |
| 32 | 2 | 2 | 0 | (32 − 2) / 2 + 1 | **16** (2×2 pooling) |
| 32 | 7 | 2 | 3 | floor(31 / 2) + 1 | **16** (büyük alıcı alan) |
| 224 | 7 | 2 | 3 | floor(223 / 2) + 1 | **112** (ResNet'in ilk katmanı) |

Pooling de aynı formüle uyar. Padding türleri (zero, reflect, replicate, circular) ve sinir ağı katmanı olarak konvolüsyon → [[Konvolüsyon Katmanı]]

## Doğrusal ve doğrusal olmayan filtreler
| Doğrusal (sabit kernel'li) | Doğrusal olmayan (sabit kernel yok) |
|---|---|
| Ortalama, Gaussian, Sobel, Laplacian | **Median** (sıralayıp ortadakini seçer) |
| | **Bilateral** (ağırlıklar her konumda piksel değerlerine göre yeniden hesaplanır) |

## Kendi kernel'ini uygulamak
```python
import numpy as np
sobel_x = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float32)
sonuc = cv2.filter2D(gri, cv2.CV_32F, sobel_x)
# cv2.Sobel(gri, cv2.CV_32F, 1, 0) ile aynı sonucu verir
```

## CNN bağlantısı
CNN filtreleri de tam olarak bu 3×3 matrisler. Tek fark, sayıların **eğitimde öğrenilmesi**. Eğitilmiş CNN'lerin ilk katmanındaki bazı filtreler kendiliğinden Sobel'e benzer → [[CNN Katmanları]], [[Konvolüsyon Katmanı]]

İlgili: [[Yumuşatma Filtreleri]], [[Kenar Tespiti]]
