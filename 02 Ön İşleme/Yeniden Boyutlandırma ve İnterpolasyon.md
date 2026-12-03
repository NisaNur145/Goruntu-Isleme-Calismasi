---
tags: [görüntü-işleme, ön-işleme, opencv]
kaynak: "Sıfırdan Yapay Zeka Mühendisliği – Aşama 04, Ders 01: Görüntü Temelleri"
---

# Yeniden Boyutlandırma ve İnterpolasyon

Her modelin sabit bir giriş boyutu var: çoğu ImageNet sınıflandırıcısı **224×224**, modern dedektörler 384×384, 512×512 (YOLO genelde 640×640). Resimler nadiren bu boyutta gelir.

## En-boy oranı: 3 seçenek
| Yöntem | En-boy oranı | Piksel kaybı | Nerede? |
|---|---|---|---|
| **Kısa kenarı boyutlandır + ortadan kırp** | Korunur | Kenarlardan bir şerit atılır | ImageNet standardı (sınıflandırma) |
| **Boyutlandır + dolgu (padding / letterbox)** | Korunur | Yok, siyah/gri bantlar eklenir | **Nesne tespiti**, OCR |
| **Doğrudan hedef boyuta** | Bozulur (resim gerilir) | Yok | Ucuz, birçok sınıflandırma işinde yeterli |

> [!tip] Hava savunma bağlantısı
> Tespitte kırpma tehlikeli: uzaktaki küçük hava aracı tam kırpılan kenar şeridinde olabilir. YOLO bu yüzden **letterbox** (dolgu) kullanır.

## İnterpolasyon yöntemleri
Yeni ızgara eskisiyle üst üste gelmeyince ara piksellerin değeri nasıl hesaplanacak?

| Yöntem | Hız | Sonuç | OpenCV |
|---|---|---|---|
| **En yakın komşu** | En hızlı | Bloklu | `cv2.INTER_NEAREST` |
| **Bilinear** | Hızlı | Yumuşak, çoğu işte varsayılan | `cv2.INTER_LINEAR` (varsayılan) |
| **Bicubic** | Daha yavaş | Büyütmede daha keskin | `cv2.INTER_CUBIC` |
| **Lanczos** | En yavaş | En kaliteli, son gösterim için | `cv2.INTER_LANCZOS4` |

**Genel kural:**
- Eğitim için → bilinear
- İnsanın bakacağı çıktı için → bicubic / Lanczos
- **Tamsayı sınıf etiketleri (maske) için → her zaman en yakın komşu**

> [!important] Segmentasyon maskesi neden en yakın komşu?
> Maskede değerler sınıf numarası: 0 = arka plan, 7 = araba, 15 = insan. Bilinear 7 ile 15'in arasında **11** üretir, yani alakasız bir sınıf. En yakın komşu sadece var olan değerleri kopyalar.

```python
kucuk = cv2.resize(img, (224, 224), interpolation=cv2.INTER_LINEAR)   # (genişlik, yükseklik)!
maske_k = cv2.resize(maske, (224, 224), interpolation=cv2.INTER_NEAREST)
```
`cv2.resize` boyutu **(genişlik, yükseklik)** sırasıyla ister, `VideoWriter` gibi → [[OpenCV Video İşlemleri]]

## Sıfırdan: en yakın komşu ve bilinear
```python
import numpy as np

def koordinatlar(kaynak_uzunluk, hedef_uzunluk):
    # Hedefteki her konumun kaynakta denk geldiği (ondalıklı) konum
    return np.linspace(0, kaynak_uzunluk - 1, hedef_uzunluk, dtype=np.float32)

def nearest_resize(img, H, W):
    y = np.rint(koordinatlar(img.shape[0], H)).astype(int)    # en yakın tamsayıya yuvarla
    x = np.rint(koordinatlar(img.shape[1], W)).astype(int)
    return img[y[:, None], x[None, :]]

def bilinear_resize(img, H, W):
    y = koordinatlar(img.shape[0], H)
    x = koordinatlar(img.shape[1], W)
    y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
    y1 = np.minimum(y0 + 1, img.shape[0] - 1)
    x1 = np.minimum(x0 + 1, img.shape[1] - 1)
    wy = (y - y0)[:, None, None]          # alttakine ne kadar yakın
    wx = (x - x0)[None, :, None]          # sağdakine ne kadar yakın
    s = img.astype(np.float32)
    ust = s[y0[:, None], x0[None, :]] * (1 - wx) + s[y0[:, None], x1[None, :]] * wx
    alt = s[y1[:, None], x0[None, :]] * (1 - wx) + s[y1[:, None], x1[None, :]] * wx
    return np.clip(np.rint(ust * (1 - wy) + alt * wy), 0, 255).astype(img.dtype)
```
(Bu kodda resmin uç pikselleri birebir köşelere hizalanır. `img` 3 kanallı varsayılıyor.)

**Bilinear'ın fikri:** 4 komşu pikseli **mesafeye göre** ağırlıklandır. Önce yatayda iki kez (üst ve alt satır), sonra dikeyde bir kez doğrusal karıştır.

Elle örnek (1 boyut): `10` ile `30` arasında, 10'a 0.25 uzaklıkta yeni bir nokta
```
10 × (1 − 0.25) + 30 × 0.25 = 7.5 + 7.5 = 15
```

**Pürüzlülük karşılaştırması:** 3 kat büyütmede en yakın komşu sert basamaklar bıraktığı için komşu piksel farkları en yüksek çıkar. Bilinear her yeni pikseli iki konumdan karıştırdığı için daha pürüzsüz. Bicubic (Catmull-Rom) aynı fikri eksen başına **4 komşuya** genişletir.

## Kontrol sorusu
**0–20 sınıf numaralı segmentasyon maskesini 500×500'den 224×224'e küçültüyorsun. Hangi interpolasyon?**
→ **En yakın komşu.** Diğerleri kesirli ya da yanlış sınıf numaraları üretir.

İlgili: [[Piksel ve Örnekleme]], [[Veri Tipi ve Normalleştirme]], [[Yumuşatma Filtreleri]]
