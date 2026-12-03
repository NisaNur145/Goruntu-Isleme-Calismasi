---
tags: [görüntü-işleme, yapay-zeka, cnn]
aliases: [GEMM hilesi, im2col hilesi]
kaynak: "AI Engineering from Scratch – Phase 04, Lesson 02: Convolutions from Scratch"
---

# im2col (Konvolüsyonu Matris Çarpımına Çevirmek)

**Sorun:** İç içe döngülü konvolüsyon okunması kolay ama yavaş → [[Konvolüsyon Katmanı]]. GPU'lar ise **büyük matris çarpımlarında** (GEMM) çok hızlı.

**Fikir:** Konvolüsyonu tek bir matris çarpımına çevirmek.
1. Girişteki **her pencereyi** (kernel boyutundaki parçayı) düzleştir, büyük bir matrisin **bir sütunu** yap.
2. **Her kernel'i** düzleştir, başka bir matrisin **bir satırı** yap.
3. Çarp. Her (satır, sütun) çarpımı = bir kernel'in bir penceredeki sonucu.

## Boyutlar
`C_in = 3, K = 3`, çıktı `H' × W'` olsun:
```
Pencere matrisi (cols):  (C_in·K·K, H'·W')  = (27, H'·W')     her sütun bir pencere (27 sayı)
Kernel matrisi (w_flat): (C_out, C_in·K·K)  = (C_out, 27)     her satır bir kernel
Çarpım:                  (C_out, H'·W')     → reshape → (C_out, H', W')
```

Küçük örnek: 1 kanal, 3×3 giriş, 2×2 kernel, stride 1 → 4 pencere
```
Giriş:      Pencereler (sütun yapılmış):     Kernel satırı:
a b c        a  b  d  e                        [w1 w2 w3 w4]
d e f        b  c  e  f
g h i        d  e  g  h
             e  f  h  i
Çarpım: [w1 w2 w3 w4] @ (4×4 matris) = 4 sonuç → reshape (2, 2)
```

## Kod
```python
def im2col(x, kh, kw, stride=1, padding=0):
    c_in, h, w = x.shape
    x_pad = pad2d(x, padding)
    h_out = (h + 2*padding - kh) // stride + 1
    w_out = (w + 2*padding - kw) // stride + 1

    cols = np.zeros((c_in * kh * kw, h_out * w_out), dtype=x.dtype)
    col = 0
    for i in range(h_out):
        for j in range(w_out):
            hs, ws = i * stride, j * stride
            patch = x_pad[:, hs:hs+kh, ws:ws+kw]
            cols[:, col] = patch.reshape(-1)     # pencereyi düzleştir → bir sütun
            col += 1
    return cols, h_out, w_out

def conv2d_im2col(x, w, b=None, stride=1, padding=0):
    c_out, c_in, kh, kw = w.shape
    cols, h_out, w_out = im2col(x, kh, kw, stride, padding)
    w_flat = w.reshape(c_out, -1)                # her kernel bir satır
    out = w_flat @ cols                          # tek matris çarpımı
    if b is not None:
        out += b[:, None]
    return out.reshape(c_out, h_out, w_out)
```
`im2col` hâlâ Python döngüsü içeriyor, ama ağır iş (çarpma ve toplama) artık tek bir vektörel çarpım.

## Doğruluk kontrolü
```python
rng = np.random.default_rng(0)
x = rng.normal(0, 1, (3, 16, 16)).astype(np.float32)
w = rng.normal(0, 1, (8, 3, 3, 3)).astype(np.float32)
b = rng.normal(0, 1, (8,)).astype(np.float32)

fark = np.max(np.abs(conv2d_naive(x, w, b, padding=1) - conv2d_im2col(x, w, b, padding=1)))
print(f"{fark:.2e}")    # ~1e-5 civarı
```
Fark sıfır değil, çünkü ondalıklı sayılar farklı sırayla toplanınca son basamaklar değişir. Hata değil.

## Bedeli
Pencereler üst üste bindiği için her piksel birkaç sütunda **tekrar** yer alır (3×3 kernel, stride 1 → yaklaşık 9 kez). Bellek harcar, hız kazandırır.

## Gerçek kütüphanelerde
Her üretim konvolüsyon kodu bunun bir çeşidi + önbellek (cache) hileleri: doğrudan konvolüsyon, **Winograd**, büyük kernel'ler için **FFT konvolüsyonu**. im2col'u anlayan çekirdeği anlamış olur.

## Kontrol sorusu
**im2col tam olarak ne yapar?**
→ Girişteki her kernel boyutundaki pencereyi çıkarıp **sütun** olarak dizer. Böylece konvolüsyon tek bir matris çarpımına dönüşür. (Batch'i birleştirmek, int8'e çevirmek ya da sıkıştırmak değil.)

İlgili: [[Konvolüsyon Katmanı]], [[CNN Katmanları]]
