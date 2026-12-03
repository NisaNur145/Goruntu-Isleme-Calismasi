---
tags: [görüntü-işleme, opencv, quiz]
kaynak: OpenCV Bootcamp (courses.opencv.org)
---

# Özellik Eşleme ve Homografi

**Amaç:** Aynı sahnenin farklı açılardan çekilmiş iki resmi arasında karşılık gelen noktaları bulmak, sonra birini ötekine **hizalamak**.

![[ozellik_eslesme.png]]
*Üstte: orijinal kedi ve eğik çekilmiş hâli, yeşil çizgiler eşleşen keypoint'ler. Altta: eğik resim homografi ile düzeltilmiş. 243 eşleşmenin 214'ü doğru (inlier) çıktı.*

## 5 adım

### 1. Keypoint (anahtar nokta) bul
Resimde **kolayca tekrar bulunabilen** noktalar: köşeler, göz bebeği, kulak ucu, yazı köşeleri.
- Düz bir duvar ya da gökyüzü iyi keypoint değildir. Her yeri birbirine benzer, "hangi nokta" olduğu belli olmaz.
- Köşe iyidir, çünkü iki yönde birden değişim vardır → [[Kenar Tespiti]]'ndeki gradyan fikri.
- Kamera kodundaki `goodFeaturesToTrack` da bunu yapıyordu (yeşil çemberler).

### 2. Descriptor (tanımlayıcı) hesapla
Her keypoint'in **çevresini özetleyen bir sayı dizisi**, bir nevi parmak izi.
- Aynı nokta iki resimde de benzer descriptor'a sahip olur. Resim döndürülse ya da ölçeklense bile.
- **ORB:** Ücretsiz ve hızlı. Keypoint bulmak için FAST, descriptor için BRIEF kullanır. Descriptor 256 bitlik (32 bayt) bir 0-1 dizisidir.
- Diğerleri: SIFT (daha sağlam, daha yavaş), AKAZE.

```python
orb = cv2.ORB_create(500)                      # en fazla 500 keypoint
kp1, des1 = orb.detectAndCompute(gri1, None)
kp2, des2 = orb.detectAndCompute(gri2, None)
```

### 3. Eşleştir
Resim 1'deki her descriptor için resim 2'de **en benzer** olanı bul.
- ORB descriptor'ları bit dizisi olduğu için benzerlik **Hamming mesafesi** ile ölçülür: kaç bit farklı?
  `10110010` ile `10100011` → 2 bit farklı → mesafe 2
- Mesafeye göre sırala, en iyi eşleşmeleri tut.

```python
matcher = cv2.DescriptorMatcher_create(cv2.DESCRIPTOR_MATCHER_BRUTEFORCE_HAMMING)
eslesmeler = sorted(matcher.match(des1, des2, None), key=lambda m: m.distance)
eslesmeler = eslesmeler[:int(len(eslesmeler) * 0.1)]   # en iyi %10
cizim = cv2.drawMatches(img1, kp1, img2, kp2, eslesmeler, None)
```
(`cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)` da aynı işi yapar. crossCheck: iki yönde de birbirini seçen çiftleri tutar.)

### 4. Homografi bul (RANSAC ile)
**Homografi:** Bir düzlemi başka bir açıdan görünen hâline çeviren **3×3 matris** `H`.
- Döndürme, ölçekleme, kaydırma **ve perspektif** (eğik bakış) hepsi bu tek matriste.
- En az **4 nokta çifti** gerekir.
- Eşleşmelerin bir kısmı her zaman yanlıştır. **RANSAC** bunları ayıklar:
  1. Rastgele 4 çift seç, bunlardan bir H hesapla
  2. Diğer çiftlerin kaçı bu H'ye uyuyor? Say
  3. Defalarca tekrarla, **en çok çiftin uyduğu** H'yi seç
  4. Uyanlar = inlier (doğru), uymayanlar = outlier (yanlış eşleşme)

```python
pts1 = np.float32([kp1[m.queryIdx].pt for m in eslesmeler])
pts2 = np.float32([kp2[m.trainIdx].pt for m in eslesmeler])
H, maske = cv2.findHomography(pts2, pts1, cv2.RANSAC)   # 2. resmi 1.'ye çeviren matris
```

### 5. Resmi bük (warp)
```python
h, w = img1.shape[:2]
hizali = cv2.warpPerspective(img2, H, (w, h))
```

## Kullanım alanları
- **Form / belge hizalama:** Telefonla eğik çekilmiş formu düz şablona oturtmak (Bootcamp örneği).
- **Panorama:** Komşu fotoğrafları hizalayıp birleştirmek.
- **Takip:** Ardışık video karelerinde aynı noktaları bulmak. Kamera hareketini hesaplamak, hareket eden nesneyi ayırmak.
- **Artırılmış gerçeklik:** Bir düzlemi (masa, kâğıt) bulup üzerine görüntü yerleştirmek.

## Sınırlar
- Homografi sadece **düz yüzeyler** (ya da kamera sadece dönüyorsa) için tam doğrudur. Derinliği olan 3D sahnelerde yaklaşık kalır.
- Az dokulu sahnelerde (düz gökyüzü, beyaz duvar) yeterli keypoint bulunamaz.

## Quiz özeti
- Homografi matrisi kaça kaç? → **3×3**
- Homografi için en az kaç nokta çifti? → **4**
- Yanlış eşleşmeleri ayıklayan yöntem? → **RANSAC**
- ORB descriptor'ları hangi mesafeyle karşılaştırılır? → **Hamming**
- Resmi H ile büken fonksiyon? → **`cv2.warpPerspective`**

İlgili: [[Kenar Tespiti]], [[Konvolüsyon ve Kernel]], [[OpenCV Video İşlemleri]]
