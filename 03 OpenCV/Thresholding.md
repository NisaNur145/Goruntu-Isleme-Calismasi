---
tags: [görüntü-işleme, opencv]
---

# Thresholding (Eşikleme)

Her piksele tek bir soru: **"Değerin eşikten büyük mü?"** → büyükse beyaz (255), değilse siyah (0). Sonuç: sadece iki renkli resim.
(İnci Küpeli Kız challenge'ındaki resim de bir threshold çıktısıydı, sadece 0 ve 255 vardı.)

![[threshold_karsilastirma.png]]

## Temel kullanım
```python
import cv2
gri = cv2.imread("kedi.png", cv2.IMREAD_GRAYSCALE)
esik, sonuc = cv2.threshold(gri, 127, 255, cv2.THRESH_BINARY)
#                           resim  eşik büyükse_ne  tür
```
Dönüş değerleri: kullanılan eşik + sonuç resmi.

Eşik seçimi her şeyi değiştirir (görseldeki chelsea örneği):
- t=60 → sadece en koyu yerler siyah: göz bebekleri, burun, birkaç çizgi
- t=100 → tüy çizgileri ve göz çevresi ortaya çıkıyor
- t=140 → resmin çoğu siyah, sadece en açık yerler (çene altı, açık arka plan) beyaz kalıyor

## Türler
| Tür | Eşikten büyükse | Değilse |
|---|---|---|
| `THRESH_BINARY` | 255 | 0 |
| `THRESH_BINARY_INV` | 0 | 255 |
| `THRESH_TRUNC` | eşik değeri | olduğu gibi |
| `THRESH_TOZERO` | olduğu gibi | 0 |
| `THRESH_TOZERO_INV` | 0 | olduğu gibi |

> [!tip] INV neden önemli?
> `findContours` gibi fonksiyonlar nesneyi **beyaz**, arka planı **siyah** bekler. Kedi siyah çıktıysa `BINARY_INV` kullan.

## Otsu: eşiği otomatik bul
```python
esik, sonuc = cv2.threshold(gri, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print(esik)   # chelsea için 115 buldu
```
- Verilen eşik (0) görmezden gelinir.
- Histogramda **iki belirgin tepe** olduğunda en iyi çalışır (ör. düz beyaz arka plan + gri nesne).
- Chelsea'da arka plan düz değil, kediyle aynı gri tonları içeriyor. Histogramda iki ayrı tepe yok, bu yüzden Otsu kediyi arka plandan temiz ayıramıyor: kedi ve arka plan parça parça karışıyor. Otsu'nun varsayımı bozulunca olan bu.

## Adaptive threshold
Her piksel için **kendi komşuluğuna göre** ayrı bir eşik hesaplar. Işık düzensizse kullanılır.
```python
sonuc = cv2.adaptiveThreshold(gri, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,  # komşuların ağırlıklı ortalaması
            cv2.THRESH_BINARY,
            11,   # blockSize: komşuluk boyutu, tek sayı
            2)    # C: ortalamadan çıkarılan sabit
```

## Neden her zaman adaptive kullanmıyoruz?
İkisi **farklı sorular** soruyor:
- **Global / Otsu:** "Bu piksel resmin geneline göre açık mı?" → nesneyi arka plandan ayırır; arka plan düzse **dolu siluet** verir
- **Adaptive:** "Bu piksel komşularına göre açık mı?" → sadece **çizgi ve doku** verir

Adaptive'in sorunları:
1. **Düz bölgelerde saçmalar.** Bütün komşular eşit olunca sonuç gürültüye ve C'ye kalır. Büyük nesnelerin içini boşaltır.
2. **Ayarlaması zor.** İki parametre var, blockSize da nesne boyutuna bağlı.
3. **Daha yavaş.** Her piksel için komşuluk ortalaması hesaplanır.
4. **Global eşik bazen fiziksel anlam taşır.** Termal kamerada piksel değeri = sıcaklık. "Şundan sıcak her şey" (motor, egzoz) global threshold ile doğrudan seçilir. Adaptive ise gökyüzündeki küçük sıcaklık farklarını da nesne sanabilir.

| Durum | Seçim |
|---|---|
| Işık eşit, nesne bütün olarak isteniyor | Global / Otsu |
| Işık düzensiz (gölge, parlama) | Adaptive |
| Yazı, desen, ince detay | Adaptive |
| Değer anlam taşıyor (sıcaklık) | Global |

> [!quote] Genel ders
> "Her şeyi otomatik ayarlayan" yöntem yok. Her yöntemin bir varsayımı var. İş, verine uyan varsayımı seçmek.

## Sonraki adım
Threshold → `cv2.findContours` → nesne etrafına kutu. Düz arka planda (gökyüzü) basit bir tespit yöntemi. Bulut, güneş ve gölge işin içine girince yetmez, o zaman YOLO gibi modeller gerekir.

İlgili: [[Yumuşatma Filtreleri]], [[Kenar Tespiti]]
