---
tags: [görüntü-işleme, opencv]
kaynak: OpenCV Bootcamp (courses.opencv.org), notebook 09_panorama
oluşturma: 2026-12-09
aliases: [Panorama, Image Stitching, Stitcher]
---

# Panorama Oluşturma

**Amaç:** Aynı yerden, kamerayı döndürerek çekilmiş **örtüşen** fotoğrafları tek geniş bir resimde birleştirmek (*image stitching*).

Bu konu [[Özellik Eşleme ve Homografi]]'nin doğrudan uygulaması. Orada 1 resmi diğerine **hizalıyorduk**, burada N resmi hizalayıp **yan yana birleştiriyoruz**.

![[panorama_stitcher.png]]
*Notebook'taki 6 tekne fotoğrafının (St. Petersburg, Neva nehri) `cv2.Stitcher` ile birleştirilmiş hâli.*

## Adımlar
1. Tüm resimlerde **keypoint** bul
2. Resim çiftleri arasında **eşleşmeleri** bul
3. Her çift için **homografi** hesapla (RANSAC ile)
4. Homografileri **iyileştir** (hepsini birlikte düzelt)
5. Resimleri **bük ve birleştir** (blending)

1–3 adımlar homografi notundakiyle aynı. Yeni olanlar 4 ve 5.

## Kısa yol: `cv2.Stitcher`
OpenCV bütün adımları tek sınıfta yapıyor:

```python
stitcher = cv2.Stitcher_create()
status, result = stitcher.stitch(images)   # images: resim listesi

if status == 0:        # 0 = cv2.Stitcher_OK
    plt.imshow(result)
```

`status` 0 değilse birleştirme başarısız olmuş demek. Sık sebepler:
| status | Anlamı | Genelde neden? |
|---|---|---|
| 1 | Yetersiz resim / eşleşme | Resimler yeterince **örtüşmüyor** |
| 2 | Homografi bulunamadı | Eşleşmeler tutarsız (az doku, çok hareket) |
| 3 | Kamera parametreleri ayarlanamadı | Resim sırası / açıları çok tutarsız |

## Notebook kodundan notlar
```python
imagefiles = glob.glob(f"boat{os.sep}*")   # klasördeki tüm dosyalar
imagefiles.sort()                           # sıralı oku
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # matplotlib RGB ister
```
- `os.sep`: işletim sistemine göre `\` ya da `/`. Kod hem Windows'ta hem Linux'ta çalışsın diye.
- `BGR2RGB` dönüşümü → [[HWC ve CHW]]
- `math.ceil(num_images / num_cols)`: 6 resim, 3 sütun → 2 satır.

## Sonuçtaki siyah kenarlar neden var?
Panoramadaki resimler kamera **döndürülerek** çekildi. Stitcher resimleri düz bir düzleme değil, **silindir / küre yüzeyine** yansıtıyor (yoksa kenarlardaki resimler aşırı gerilirdi). Bu yüzden sonuç hafif kavisli, köşelerde boş (siyah) bölgeler kalıyor. İstenirse kırpılarak dikdörtgene çevrilir.

## Elle iki resmi birleştirmek
Stitcher'ın içinde ne olduğunu görmek için iki resim için kendimiz yazalım (homografi notundaki kodun devamı):

```python
def iki_resmi_birlestir(sol, sag):
    gri1 = cv2.cvtColor(sol, cv2.COLOR_BGR2GRAY)
    gri2 = cv2.cvtColor(sag, cv2.COLOR_BGR2GRAY)
    # 1-2) Keypoint + descriptor
    orb = cv2.ORB_create(2000)
    kp1, des1 = orb.detectAndCompute(gri1, None)
    kp2, des2 = orb.detectAndCompute(gri2, None)
    # 3) Eşleştir
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    es = sorted(bf.match(des1, des2), key=lambda m: m.distance)[:200]
    # 4) Homografi: sağ resmi sol resmin düzlemine çeviren H
    p1 = np.float32([kp1[m.queryIdx].pt for m in es])
    p2 = np.float32([kp2[m.trainIdx].pt for m in es])
    H, maske = cv2.findHomography(p2, p1, cv2.RANSAC, 5.0)
    # 5) Bük + yapıştır (blending yok)
    h1, w1 = sol.shape[:2]
    h2, w2 = sag.shape[:2]
    tuval = cv2.warpPerspective(sag, H, (w1 + w2, max(h1, h2)))  # geniş tuval
    tuval[:h1, :w1] = sol                                         # solu üstüne koy
    return tuval
```
Test: panoramayı ikiye bölüp sağ parçayı eğik hâle getirdim → 200 eşleşmenin **152'si inlier**, iki parça doğru birleşti.

**Stitcher'ın bundan fazla yaptıkları:**
- **N resim:** Hepsini bir referans resmin düzlemine taşıyor.
- **Bundle adjustment** (adım 4): Hatalar resimden resme birikmesin diye tüm homografileri birlikte düzeltiyor.
- **Blending** (adım 5): Bizim kodda birleşim yerinde ışık farkı varsa **dikiş izi** görünür. Stitcher geçişi yumuşatıyor ve pozlama farklarını dengeliyor.
- Silindir / küre yansıtma.

## İyi panorama için çekim ipuçları
- Komşu fotoğraflar **%30–50 örtüşsün**.
- Kamerayı **olduğu yerde döndür**, yürüyerek çekme → homografi sadece dönen kamera / düz yüzey için tam doğru ([[Özellik Eşleme ve Homografi#Sınırlar|sınırlar]]).
- Pozlama sabit kalsın, sahnede hareket eden şey (insan, araba) az olsun → hayalet görüntü olur.
- Düz gökyüzü / su gibi az dokulu bölgeler yeterli keypoint vermez.

## Alıştırmalar
- [ ] Telefonla odanın 3–4 örtüşen fotoğrafını çek, `cv2.Stitcher` ile birleştir
- [ ] Aynı fotoğrafları `iki_resmi_birlestir` ile birleştir, dikiş izlerini karşılaştır
- [ ] Sonuçtaki siyah kenarları kırpıp dikdörtgen panorama elde et

## Quiz özeti
- Dikişsiz (seamless) panorama için kullanılan teknik? → **Image blending** (birleşim yerinde iki resmi yumuşakça karıştırmak). Cropping sadece siyah kenarları atar, scaling boyut değiştirir.

İlgili: [[Özellik Eşleme ve Homografi]] · [[Kenar Tespiti]] · [[Görüntü Bir Matristir]]
