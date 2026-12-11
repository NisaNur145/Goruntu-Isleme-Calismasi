---
tags: [yolo, temel-kavramlar, nesne-tespiti]
oluşturma: 2026-12-05
aliases: [NMS, Gereksiz Sınırlayıcı Kutuların Bastırılması]
---

# Non-Maximum Suppression (NMS)

**Gereksiz sınırlayıcı kutuların bastırılması.** Nesne tespitinde üst üste binen, gereksiz kutuları kaldırma tekniği.

- **Neden gerekli?** YOLO gibi algoritmalar **aynı nesne için birden fazla kutu** üretebilir (örneğin bir motorcu için %82, %89 ve %98'lik üç kutu).
- **Amaç:** Her nesne için **en yüksek güven puanlı tek bir kutu** bırakmak.

| NMS öncesi | NMS sonrası |
|---|---|
| Köpeğe 3 kutu (%98, %90, %82), kişiye 3 kutu (%96, %87, %82) | Köpek: 1 kutu (%98), kişi: 1 kutu (%96) → temiz ve anlaşılır tespit |

## IoU (Intersection over Union)
İki kutunun **ne kadar örtüştüğünü** ölçen metrik.

$$IoU = \frac{\text{Kesişim alanı}}{\text{Birleşim alanı}} = \frac{A \cap B}{A \cup B}$$

- **0:** Hiç örtüşmüyor
- **1:** Tamamen aynı kutu

![[iou_ornekleri.png]]
*0.40 zayıf (poor), 0.73 iyi (good), 0.93 mükemmel (excellent).*

## Algoritma adımları
1. **Nesne tespiti:** YOLO görüntüde kutular üretir. Her nesne için birden fazla kutu, her kutunun bir **güven puanı** (confidence) var.
2. **Güven puanına göre sıralama:** Bütün kutular büyükten küçüğe sıralanır. Örnek: 0.95 → 0.88 → 0.82 → 0.76
3. **En iyiyi seç + IoU ile karşılaştır:** En yüksek puanlı kutu seçilir (kesin kalır). **Aynı sınıftaki** diğer kutularla IoU'su hesaplanır.
4. **Bastırma:** IoU'su **eşikten büyük** olan kutular silinir, çünkü "aynı nesneyi gösteriyorlar".
5. Kalan kutularla 3–4'ü tekrarla, liste bitene kadar.

> [!note] Neden "aynı sınıf"?
> Köpek kutusu ile kişi kutusu örtüşse bile ikisi farklı nesne. Sadece aynı sınıftaki kutular birbirini bastırır.

## Kod (sıfırdan)
```python
def iou(a, b):
    # kutu: (x1, y1, x2, y2)
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    kesisim = max(0, x2 - x1) * max(0, y2 - y1)
    alan_a = (a[2] - a[0]) * (a[3] - a[1])
    alan_b = (b[2] - b[0]) * (b[3] - b[1])
    return kesisim / (alan_a + alan_b - kesisim)

def nms(kutular, skorlar, iou_esigi=0.5):
    sira = sorted(range(len(kutular)), key=lambda i: skorlar[i], reverse=True)  # Adım 2
    kalanlar = []
    while sira:
        en_iyi = sira.pop(0)                      # Adım 3: en yüksek skorlu kutu
        kalanlar.append(en_iyi)
        sira = [i for i in sira                   # Adım 4: çok örtüşenleri at
                if iou(kutular[en_iyi], kutular[i]) < iou_esigi]
    return kalanlar

kutular = [(100, 100, 200, 300), (110, 105, 205, 310), (95, 90, 190, 290), (300, 200, 380, 300)]
skorlar = [0.96, 0.87, 0.82, 0.98]
print(nms(kutular, skorlar))   # [3, 0]
```
İlk üç kutu aynı kişiyi gösteriyor (IoU ≈ 0.8). Sadece %96'lık kalıyor. 4. kutu (%98) başka yerde, o da kalıyor.

## YOLOv11'de kullanımı
```python
results = model.predict("resim.jpg", conf=0.25, iou=0.45)
```
| Parametre | Anlamı | Slayttaki varsayılan |
|---|---|---|
| `conf` | Minimum güven eşiği: bunun altındaki kutular **baştan atılır** | 0.25 |
| `iou` | NMS'in IoU eşiği: bundan fazla örtüşen kutular bastırılır | 0.45 |

Bu değerler test görüntülerine göre ayarlanabilir.

> [!warning] Varsayılan değer farkı
> Varsayılanlar sürümden sürüme değişiyor. Aralık 2026 dokümanına göre: `predict` → `conf` 0.25, `iou` **0.5**; `val` → `conf` 0.001, `iou` **0.7** ([[Tahmin Ayarları]], [[Doğrulama Ayarları]]). Slayttaki 0.45 eski bir değer. Kendi kurulumunda dokümana bakıp kontrol et.

### Eşikleri değiştirince ne olur?
| | Düşürürsen | Yükseltirsen |
|---|---|---|
| `conf` | Daha çok kutu, daha çok **yanlış alarm** | Daha az kutu, bazı gerçek nesneler **kaçabilir** |
| `iou` | Daha agresif bastırma, **yan yana duran** iki nesneden biri silinebilir | Daha az bastırma, aynı nesneye **çift kutu** kalabilir |

> [!tip] Hava savunma bağlantısı
> Uzaktaki küçük drone'lar düşük güven puanıyla gelebilir → `conf` çok yüksek olursa kaçırılır. Sürü halinde yakın uçan drone'larda `iou` çok düşük olursa birbirini bastırabilir.

İlgili: [[Görüntü Türleri]] · [[Veri Artırımı]] · [[CNN Katmanları]] · [[00 YOLOv11 - Ana Sayfa]]
