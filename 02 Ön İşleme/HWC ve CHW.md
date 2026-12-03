---
tags: [görüntü-işleme, ön-işleme, pytorch]
kaynak: "Sıfırdan Yapay Zeka Mühendisliği – Aşama 04, Ders 01: Görüntü Temelleri"
---

# HWC ve CHW (Eksen Sırası)

Aynı tensör, iki farklı eksen sırası. Her kütüphane birini seçmiş.

| Düzen | Şekil | Kim kullanır? |
|---|---|---|
| **HWC** | (yükseklik, genişlik, kanal) | PIL, OpenCV, matplotlib, diskteki neredeyse her resim dosyası |
| **CHW** | (kanal, yükseklik, genişlik) | PyTorch, çoğu derin öğrenme kütüphanesi, cuDNN |
| **NCHW** | (batch, kanal, yükseklik, genişlik) | PyTorch `Conv2d` girişi |

```
HWC: her piksel kendi R G B'sini yan yana taşır
  R G B | R G B | R G B
  R G B | R G B | R G B

CHW: önce bütün R'ler, sonra bütün G'ler, sonra bütün B'ler
  R R R R R R
  G G G G G G
  B B B B B B
```

## Neden iki farklı düzen var?
- **CHW:** Konvolüsyon çekirdeği H ve W üzerinde kayar. Kanal ekseni başta olunca her kanal bellekte **bitişik bir 2B düzlem** olur, hesap iyi vektörleşir (GPU'da hızlı).
- **HWC:** Sensörden satır satır çıkan veriye uyar, dosya formatları bu yüzden HWC.

## Dönüşüm (bin kere yazılacak satır)
```python
img_chw = img_hwc.transpose(2, 0, 1)    # NumPy
img_chw = img_hwc.permute(2, 0, 1)      # PyTorch tensörü
batch   = img_chw.unsqueeze(0)          # (C,H,W) → (1,C,H,W)

img_hwc = img_chw.transpose(1, 2, 0)    # geri dönüş (NumPy)
```
- `transpose(2, 0, 1)` = "yeni 0. eksen eskinin 2.'si (C), sonra 0 (H), sonra 1 (W)".
- Sadece eksenlerin **sırası** değişir, veri genelde kopyalanmaz.

## Kanalları ayırmak
```python
R = arr[:, :, 0]      # HWC'de son eksen kanal
G = arr[:, :, 1]
B = arr[:, :, 2]      # OpenCV ile okunduysa 0 = B, 2 = R!
```
Her biri `(H, W)` şekilli bir gri düzlem.

> [!warning] Yanlış düzen ne yapar?
> **Soru:** Pillow'dan `(480, 640, 3)` geldi, `(1, 480, 640, 3)` olarak `Conv2d(in_channels=3)`'e verdim. Ne olur?
> → PyTorch bunu NCHW sanar: **C = 480**. Ağırlık 3 kanal beklediği için hesaplamadan önce `RuntimeError` verir.
> Bu iyi bir şey, hata yüksek sesle çıkıyor. Çözüm: `.permute(0, 3, 1, 2)`.
>
> Asıl tehlike, kanal sayısının tesadüfen tuttuğu ya da hiç kontrol edilmediği durumlar. O zaman model hata vermeden **anlamsız** sonuç üretir.

> [!warning] BGR ↔ RGB
> OpenCV `imread` **BGR** verir. RGB ile eğitilmiş modele BGR vermek hata vermez, sadece doğruluğu düşürür (ders "10 puan" diyor).
> ```python
> rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)   # ya da: bgr[:, :, ::-1]
> ```

İlgili: [[Veri Tipi ve Normalleştirme]], [[Görüntü Bir Matristir]], [[CNN Katmanları]]
