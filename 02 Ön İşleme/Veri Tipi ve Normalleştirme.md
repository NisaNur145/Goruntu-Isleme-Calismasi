---
tags: [görüntü-işleme, ön-işleme, pytorch]
kaynak: "Sıfırdan Yapay Zeka Mühendisliği – Aşama 04, Ders 01: Görüntü Temelleri"
---

# Veri Tipi ve Normalleştirme

## Üç hâl
| Hâl | Veri tipi | Aralık | Nerede görülür? |
|---|---|---|---|
| **Ham** | `uint8` | [0, 255] | Diskteki dosyalar, PIL, OpenCV çıktısı |
| **Normalleştirilmiş** | `float32` | [0.0, 1.0] | `img.astype("float32") / 255` sonrası |
| **Standartlaştırılmış** | `float32` | yaklaşık [−2.1, +2.6] | Ortalama çıkarılıp std'ye bölündükten sonra |

- **Normalleştirme:** sadece ölçek değişir (255'e böl).
- **Standartlaştırma:** her kanalı, modelin eğitildiği veri **ortalama 0, std 1** civarında olacak şekilde kaydırıp ölçekle: `(x − mean) / std`

## ImageNet istatistikleri
```python
mean = [0.485, 0.456, 0.406]   # R, G, B
std  = [0.229, 0.224, 0.225]
```
Bunlar **ImageNet eğitim setinin**, [0, 1]'e normalleştirilmiş piksellerdeki kanal başına ortalaması ve standart sapması. "Ortalama bir doğal sahnenin rengi" değil, ReLU'nun gereksinimi de değil. Amaç: girdiyi **modelin eğitim sırasında gördüğü dağılıma** getirmek. Her resmi tam olarak 0 ortalamalı yapmaz, sadece eğitim setiyle aynı şekilde kaydırır.

Elle örnek (R kanalı):
```
R = 0    → 0/255 = 0.0   → (0.0 − 0.485) / 0.229 ≈ −2.12
R = 128  → 0.502         → (0.502 − 0.485) / 0.229 ≈ +0.07
R = 255  → 1.0           → (1.0 − 0.485) / 0.229 ≈ +2.25
```
(Mavi kanalda üst sınır `(1 − 0.406) / 0.225 ≈ 2.64`.)

> [!danger] En sık sessiz hata
> Standartlaştırılmış `float32` bekleyen modele ham `uint8` vermek. Hata çıkmaz, model çalışır, sadece saçma sonuç verir.

## İleri ve geri dönüşüm (NumPy)
```python
import numpy as np
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def preprocess(rgb_uint8):            # HWC uint8 → CHW float32
    x = rgb_uint8.astype(np.float32) / 255.0
    x = (x - mean) / std              # mean/std son eksene (C) yayılır
    return x.transpose(2, 0, 1)

def deprocess(chw):                   # CHW float32 → HWC uint8
    x = chw.transpose(1, 2, 0) * std + mean
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)
```
- Ön işlemden sonra kanal başına ortalama ≈ 0, std ≈ 1 olmalı (kendi resmin ImageNet'e benzemiyorsa tam tutmaz).
- `deprocess(preprocess(img))` ile orijinal arasındaki fark en fazla **0 ya da 1** olmalı (float yuvarlama).
- `torchvision.transforms.Normalize` arka planda tam olarak bunu yapar.
- Modelin "nereye baktığını" ya da [[Adversarial Örnekler|adversarial]] resmi göstermek için `deprocess` gerekir.

## PyTorch'ta tam ImageNet hattı
Sıra önemli, değiştirmek modele giden veriyi **sessizce** değiştirir:
1. Baytları float'a çevir, 255'e böl, HWC → NCHW
2. Kısa kenarı 256'ya getir
3. Ortadan 224×224 kırp
4. ImageNet ortalamasını çıkar, std'ye böl

```python
import torch, torch.nn.functional as F
batch = img_hwc.permute(2, 0, 1).unsqueeze(0).float() / 255.0     # 1

h, w = batch.shape[-2:]
s = 256 / min(h, w)
H, W = round(h * s), round(w * s)
batch = F.interpolate(batch, size=(H, W), mode="bilinear",
                      align_corners=False, antialias=True)        # 2

top, left = (H - 224) // 2, (W - 224) // 2
batch = batch[:, :, top:top + 224, left:left + 224]               # 3

mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
std  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
batch = (batch - mean) / std                                      # 4
```
`.view(1, 3, 1, 1)`: mean/std'yi NCHW'nin C eksenine hizalar, böylece her kanala kendi değeri uygulanır.

> [!tip] YOLO / Ultralytics
> Ultralytics bu adımları kendi yapar (YOLO genelde sadece 255'e bölüp ImageNet standartlaştırması yapmaz). Kendi ön işleme kodunu yazacaksan modelin **kendi** beklentisini kontrol et, ImageNet değerlerini her yere kopyalama.

İlgili: [[HWC ve CHW]], [[Yeniden Boyutlandırma ve İnterpolasyon]], [[Eğitim ve Çıkarım]]
