---
tags: [görüntü-işleme, opencv, derin-öğrenme]
oluşturma: 2026-12-12
aliases: [blobFromImage, blobFromImages]
---

# Blob

**Blob = modele verilmeye hazır hâle getirilmiş görüntü.**
Kelime "Binary Large Object"in kısaltması (genel anlamı: büyük veri yığını). OpenCV `dnn` modülünde **4 boyutlu sayı dizisi** demek.

## Resim ile blob farkı
| | `cv2.imread` resmi | Blob |
|---|---|---|
| Şekil | **(H, W, C)** → (600, 1000, 3) | **(N, C, H, W)** → (1, 3, 300, 300) |
| Eksenler | yükseklik, genişlik, kanal | **batch**, kanal, yükseklik, genişlik |
| Değerler | 0–255, ham | Ölçeklenmiş / ortalaması çıkarılmış olabilir |

- Sinir ağları veriyi **NCHW** sırasıyla bekliyor → [[HWC ve CHW]]
- Baştaki **N (batch)** = aynı anda kaç resim verildiği. Tek resim → `1`.

## `cv2.dnn.blobFromImage` ne yapıyor?
```python
blob = cv2.dnn.blobFromImage(im, scalefactor=1.0, size=(300, 300),
                             mean=(104, 117, 123), swapRB=False, crop=False)
```
1. **Boyutlandırır** → modelin istediği boyut (`size`) ([[Yeniden Boyutlandırma ve İnterpolasyon]])
2. **Ortalama çıkarır** (`mean`) ve **ölçekler** (`scalefactor`) ([[Veri Tipi ve Normalleştirme]])
3. İstenirse **BGR → RGB** (`swapRB=True`)
4. İstenirse ortadan **kırpar** (`crop=True`), yoksa sıkıştırır
5. Eksenleri **HWC → CHW** çevirir, başa **batch** boyutu ekler

→ Resmin **modelin anlayacağı dile çevrilmiş hâli**.

> [!important] Değerler modele göre
> `mean`, `scalefactor`, `swapRB`, `size` keyfi değil: model **nasıl eğitildiyse** öyle verilir.
> | Model | `mean` | `swapRB` |
> |---|---|---|
> | [[DNN ile Yüz Tespiti\|Yüz (Caffe SSD)]] | (104, 117, 123) | False |
> | [[DNN ile Nesne Tespiti\|Nesne (TF SSD-MobileNet)]] | (0, 0, 0) | True |

## Birden fazla resim
```python
blob = cv2.dnn.blobFromImages([im1, im2, im3], 1.0, (300, 300))
print(blob.shape)   # (3, 3, 300, 300) → ilk boyut resim sayısı
```

## Kontrol
```python
print(im.shape)     # (600, 1000, 3)
print(blob.shape)   # (1, 3, 300, 300)
```

## Kullanım akışı
```python
net.setInput(blob)        # blob'u modele ver
out = net.forward()       # modeli çalıştır
```

> YOLO'da (Ultralytics) bu adımı `model.predict()` kendisi yapıyor → [[Tahmin Ayarları]]

İlgili: [[DNN ile Yüz Tespiti]] · [[DNN ile Nesne Tespiti]] · [[HWC ve CHW]]
