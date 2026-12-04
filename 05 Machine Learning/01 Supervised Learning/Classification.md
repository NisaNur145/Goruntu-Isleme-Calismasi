---
tags: [machine-learning, supervised-learning, classification]
oluşturma: 2026-12-04
---

# Classification (Sınıflandırma)

> Predict **categories**, **small number** of possible outputs

[[Supervised Learning]]'in bir türü. Çıktı sınırlı sayıdaki **sınıftan / kategoriden** biri.

**class = category**

## Örnek: Meme kanseri tespiti
- **x:** tümörün çapı (cm)
- **y:** sınıf
  - ⭘ benign (iyi huylu) → 0
  - ✕ malignant type 1 (kötü huylu, tip 1) → 1
  - △ malignant type 2 (kötü huylu, tip 2) → 2

Küçük tümörler çoğunlukla iyi huylu, büyükler kötü huylu. Ama ortada **sınıflar karışıyor**. Model bu karışık bölgede bir sınır bulmaya çalışır.

## Diğer örnekler
- cat / dog
- benign / malignant
- 0, 1, 2

> [!warning] Sınav tuzağı
> Kategoriler **0, 1, 2** diye sayıyla yazılsa da bu yine **classification**. Ayırt edici olan çıktının sayı olup olmaması değil, **sınırlı sayıda sınıftan birinin seçilmesi**. 0 ile 1 arasında "0.5'inci sınıf" diye bir şey yok.

## Regression ile farkı
| | [[Regression]] | Classification |
|---|---|---|
| Çıktı | Sayı | Kategori |
| Olası değer | Sonsuz | Az |
| Ara değer anlamlı mı? | Evet (150.5K $) | Hayır |

## Görüntü işleme bağlantısı
Hava savunma projesinde "bu nesne uçak mı, kuş mu, drone mu?" sorusu bir classification problemi. YOLO bunu nesnenin **yerini** bulmakla (kutunun koordinatları = regression) birlikte yapar.

İlgili: [[CNN Katmanları]]
