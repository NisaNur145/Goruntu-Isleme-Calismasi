---
tags: [görüntü-işleme, opencv]
kaynak: OpenCV Bootcamp (courses.opencv.org), notebook 10_hdr
oluşturma: 2026-12-09
aliases: [HDR, High Dynamic Range, Tonemapping]
---

# HDR Görüntüleme (High Dynamic Range)

## Sorun
Bir piksel **0–255** (8 bit) ([[Görüntü Bir Matristir]]). Gerçek dünyada ışık farkları bundan **çok daha büyük**: gece sahnesinde parlak lamba ile karanlık gölge yan yana.

| Pozlama | Aydınlık yerler | Karanlık yerler |
|---|---|---|
| Kısa (1/30 sn) | ✅ Detaylı | ❌ Simsiyah (**0'da kırpılır**, clip) |
| Uzun (15 sn) | ❌ Bembeyaz (**255'te doyar**, saturate) | ✅ Detaylı |

→ Tek fotoğraf her yeri doğru gösteremez.

**HDR fikri:** Aynı sahneyi **farklı pozlamalarla** birkaç kez çek, her fotoğrafın **iyi çıkmış kısımlarını** birleştir.

![[hdr_drago.png]]
*4 pozlamadan birleştirilip Drago ile tonemap edilmiş sonuç: hem ışıklı bina hem karanlık ağaçlar detaylı.*

## 5 adım

### 1. Farklı pozlamalarla çek
```python
filenames = ["img_0.033.jpg", "img_0.25.jpg", "img_2.5.jpg", "img_15.jpg"]
times = np.array([1 / 30.0, 0.25, 2.5, 15.0], dtype=np.float32)   # saniye
```
`times`: Algoritma her fotoğrafın **ne kadar ışık aldığını** bilmeli.

### 2. Hizala
```python
alignMTB = cv2.createAlignMTB()
alignMTB.process(images, images)
```
Kamera aradaki sürede milim kımıldarsa birleşimde bulanıklık / çift görüntü olur. **MTB** (Median Threshold Bitmap) kaymayı düzeltir. [[Özellik Eşleme ve Homografi|Homografi]]'deki hizalama fikri, ama sadece **kaydırma** düzeltir.

### 3. Kamera tepki fonksiyonu (CRF)
```python
calibrateDebevec = cv2.createCalibrateDebevec()
responseDebevec = calibrateDebevec.process(images, times)
```
Kamera ışığı pikselle **doğrusal** kaydetmez (2 kat ışık ≠ 2 kat piksel değeri). Kamera görüntüyü güzelleştirmek için eğri bir dönüşüm uygular. Bu adım aynı noktanın farklı pozlamalardaki değerlerinden o eğriyi **geriye doğru** hesaplar.

![[hdr_crf.png]]
- X: ölçülen piksel değeri (0–255), Y: gerçek ışık miktarı
- Sona doğru **dikleşiyor**: 240 → 255 arası küçük piksel farkı = **çok büyük** ışık farkı
- R, G, B eğrileri farklı: sensör her renge farklı tepki veriyor

### 4. Birleştir → HDR görüntü
```python
mergeDebevec = cv2.createMergeDebevec()
hdrDebevec = mergeDebevec.process(images, times, responseDebevec)
```
Sonuç artık 0–255 değil, **float** ve **gerçek ışık miktarını** tutuyor (gölge 0.02, lamba 150 gibi). Her piksel için o pikselin **iyi çıktığı** (0'a / 255'e yapışmadığı) fotoğrafa daha çok ağırlık verilir.

### 5. Tonemapping
Ekran yine sadece 0–255 gösterebilir. **Tonemapping**: o geniş ışık aralığını detay kaybetmeden ekrana **sıkıştırmak**.

```python
tonemapDrago = cv2.createTonemapDrago(1.0, 0.7)   # gamma, saturation
ldrDrago = tonemapDrago.process(hdrDebevec)
ldrDrago = 3 * ldrDrago                            # biraz aydınlat
cv2.imwrite("ldr-Drago.jpg", 255 * ldrDrago)       # 0–1 → 0–255
plt.imshow(np.clip(ldrDrago, 0, 1)[:, :, ::-1])    # 1'i aşanları kes, BGR → RGB
```
| Yöntem | Not |
|---|---|
| **Drago** | Daha çok ayar; canlı sonuç |
| **Reinhard** | Doğal görünüm |
| **Mantiuk** | Kontrastı güçlü; NaN çıkabiliyor → `np.nan_to_num` |

HDR → **LDR** (Low Dynamic Range): ekranda gösterilebilir normal resim.

## Koddaki küçük şeyler
- `3 * ldr...`: Tonemap sonucu karanlık, görsel olarak aydınlatma.
- `np.clip(x, 0, 1)`: Çarpınca 1'i aşan değerleri 1'de kes.
- `[:, :, ::-1]`: BGR → RGB ([[HWC ve CHW]]).
- `255 * ...`: Tonemap çıktısı 0–1 float, kaydederken 0–255'e çevir ([[Veri Tipi ve Normalleştirme]]).

> [!warning] Hücre sırası (Mantiuk)
> Notebook'umda `nan_to_num` hücresi `ldrMantiuk` oluşmadan önce duruyor → baştan çalıştırınca hata verir. Doğru sıra:
> ```python
> ldrMantiuk = tonemapMantiuk.process(hdrDebevec)
> ldrMantiuk = np.nan_to_num(ldrMantiuk, nan=0.0, posinf=1.0, neginf=0.0)
> ldrMantiuk = 3 * ldrMantiuk
> ```

## Nerede kullanılır?
- Telefonların HDR modu (deklanşöre basınca arka planda birkaç kare çekip birleştiriyor)
- Emlak / iç mekân fotoğrafı (karanlık oda + parlak pencere)
- Oyun ve film grafiklerinde gerçekçi ışık

> [!tip] Görüntü işleme / hava savunma bağlantısı
> Güneşe karşı ya da parlak gökyüzü önünde drone tespitinde aynı sorun var: gökyüzü 255'te doyar, hedef karanlık leke olur. HDR / tonemapping fikri, modele vermeden önce hem aydınlık hem karanlık bölgelerde detay korumanın bir yolu.

## Quiz özeti
- `cv2.createMergeDebevec` aşırı / az pozlanmış pikselleri nasıl ele alıyor? → **Uyarlanabilir bir ağırlıklandırma fonksiyonu ile.** 0'a ya da 255'e yakın piksellere **düşük**, orta değerli (128 civarı) piksellere **yüksek** ağırlık verir (üçgen / "şapka" şeklinde fonksiyon). Pikseller atılmaz: bir fotoğrafta patlamış piksel, başka bir pozlamada iyi çıkmışsa oradan alınır.

İlgili: [[Panorama Oluşturma]] · [[Renk Uzayları]] · [[Thresholding]]
