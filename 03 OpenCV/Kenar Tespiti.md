---
tags: [görüntü-işleme, opencv, quiz]
---

# Kenar Tespiti (Edge Detection)

Her yöntem, bir öncekinin bir sorununu çözmek için çıkmış. Bu sırayla öğrenmek en kolayı.

![[kenar_yontemleri.png]]

## 1. Kenar nedir?
Piksel değerinin **aniden değiştiği** yer. Değişim matematikte türevle ölçülür → kenar bulmak = resmin türevini almak.

## 2. Sobel (birinci türev)
3×3 kernel ile türevi yaklaşık olarak hesaplar → [[Konvolüsyon ve Kernel]]
- **Sobel X:** soldan sağa değişim → **dikey** kenarlar
- **Sobel Y:** yukarıdan aşağı değişim → **yatay** kenarlar
- Birleşim: gradyan büyüklüğü `√(gx² + gy²)`

```python
gx = cv2.Sobel(gri, cv2.CV_64F, 1, 0, ksize=3)
gy = cv2.Sobel(gri, cv2.CV_64F, 0, 1, ksize=3)
buyukluk = np.hypot(gx, gy)
```
Gradyanın iki bilgisi var: **büyüklük** (kenar ne kadar güçlü) ve **yön** (kenar hangi yöne dönük). Canny ikisini de kullanır.

## 3. Laplacian (ikinci türev)
"Değişimin değişimi". Kenarın **başladığı ve bittiği** noktaları bulur.

Gerçek kenarlar genelde birkaç piksele yayılmış bir geçiştir:
```
Değerler:        50   50   50  100  150  200  200  200
Birinci türev:      0    0   50   50   50    0    0     ← kalın, kenarın tam yeri belirsiz
İkinci türev:          0  +50    0    0  -50    0       ← sadece başlangıç (+) ve bitiş (−)
```
İşaretin artıdan eksiye döndüğü yer (**sıfır geçişi**) kenarın tam ortası. Kenarın yeri daha kesin bulunur.

**Kernel'in kökeni:**
```
(sağ − merkez) − (merkez − sol) = sol − 2×merkez + sağ  →  [ 1  -2  1 ]
```
Yatay + dikey toplanınca:
```
 0   1   0
 1  -4   1      (−4 = iki yönden gelen −2'lerin toplamı)
 0   1   0
```
→ Tek kernel ile **bütün yönler** (Sobel'de X ve Y ayrıydı).

**Dezavantajı: gürültüye çok duyarlı.** Fark almak gürültüyü büyütür, Laplacian bunu iki kere yapar:
```
Değerler:      100  100  110  100  100
İkinci türev:       +10  -20  +10        ← 10'luk gürültü, 20'lik tepki
```
Bu yüzden öncesinde Gaussian blur uygulanır → **LoG** (Laplacian of Gaussian).

## 4. Gürültü sorunu
Türev her küçük değişimi yakalar, kedinin her tüy telini kenar sanar → önce **Gaussian blur** → [[Yumuşatma Filtreleri]]

## 5. Canny (en çok kullanılan)
```python
kenarlar = cv2.Canny(gri, 80, 150)   # alt eşik, üst eşik
```
4 adım:
1. **Gaussian blur:** gürültüyü azalt
2. **Sobel:** gradyan büyüklüğü + yönü
3. **Non-maximum suppression:** gradyan yönünde sadece en güçlü pikseli bırak → kenarlar **1 piksel inceliğinde**
4. **Hysteresis (çift eşik):**
   - üst eşikten (150) güçlü → **kesin kenar**
   - alt eşikten (80) zayıf → **kenar değil**
   - arada → **ancak kesin bir kenara bağlıysa** kenar
   → Güçlü kenarların zayıf devamları kopmaz, tek başına duran gürültü elenir.

Eşikleri yükseltmek → tüy çizgileri gider, ana hatlar kalır.

## Pratik yapılacaklar
- [ ] Kamera koduna `cv2.createTrackbar` ile Canny eşikleri için 2 kaydırıcı ekle, canlı değiştir
- [ ] Sobel'i NumPy ile elle yaz, `cv2.Sobel` ile karşılaştır
- [ ] Canny'nin 4 adımını tek tek uygula
- [ ] Canny → `findContours` → nesne etrafına kutu

**Kaynak:** docs.opencv.org Python tutorial'ları: "Image Gradients", "Canny Edge Detection"

İlgili: [[Konvolüsyon ve Kernel]], [[Yumuşatma Filtreleri]], [[Thresholding]]
