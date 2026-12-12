---
tags: [görüntü-işleme, opencv, derin-öğrenme, poz-tahmini]
kaynak: OpenCV Bootcamp (courses.opencv.org), notebook 14_OpenPose (kursun son dersi)
oluşturma: 2026-12-12
aliases: [OpenPose, Pose Estimation, Poz Çıkarımı, İskelet Tespiti]
---

# Poz Tahmini (OpenPose)

**Amaç:** Resimdeki insanın **eklem noktalarını** (baş, boyun, omuz, dirsek, bilek, kalça, diz, ayak bileği) bulup birleştirerek **iskeletini** çıkarmak.

- Tespit: "burada insan var" (kutu)
- Poz tahmini: "insanın kolu, bacağı **nerede ve nasıl** duruyor" (noktalar + çizgiler)

**Model:** OpenPose, Caffe formatında, **MPI** veri setiyle eğitilmiş → **15 nokta**. Makale: *Realtime Multi-Person 2D Pose Estimation using Part Affinity Fields* (2017).

## OpenCV DNN modülü hakkında (dersin özeti)
- Modeli **başka yerde eğit**, OpenCV uygulamasında **çıkarım** yap
- Caffe, TensorFlow, Torch, Darknet modellerini okur ([[DNN ile Nesne Tespiti#Model|çerçeveler]])
- Caffe modeli = 2 dosya: **`.prototxt`** (mimari) + **`.caffemodel`** (ağırlıklar)

## 1. Modeli yükle
```python
protoFile   = "pose_deploy_linevec_faster_4_stages.prototxt"
weightsFile = "model/pose_iter_160000.caffemodel"
nPoints = 15
net = cv2.dnn.readNetFromCaffe(protoFile, weightsFile)
```

### 15 nokta (MPI) ve iskelet bağlantıları
| No | Nokta | | No | Nokta |
|---|---|---|---|---|
| 0 | Baş | | 8 | Sağ kalça |
| 1 | Boyun | | 9 | Sağ diz |
| 2 | Sağ omuz | | 10 | Sağ ayak bileği |
| 3 | Sağ dirsek | | 11 | Sol kalça |
| 4 | Sağ bilek | | 12 | Sol diz |
| 5 | Sol omuz | | 13 | Sol ayak bileği |
| 6 | Sol dirsek | | 14 | Göğüs |
| 7 | Sol bilek | | | |

```python
POSE_PAIRS = [[0,1], [1,2], [2,3], [3,4], [1,5], [5,6], [6,7],
              [1,14], [14,8], [8,9], [9,10], [14,11], [11,12], [12,13]]
```
Her çift = iskelette **çizilecek bir kemik**. Örn. `[2, 3]` = sağ omuz → sağ dirsek (üst kol).

## 2. Blob ve çıkarım
```python
im = cv2.cvtColor(cv2.imread("resim.png"), cv2.COLOR_BGR2RGB)
inpBlob = cv2.dnn.blobFromImage(im, 1.0 / 255, (368, 368), (0, 0, 0), swapRB=True, crop=False)
net.setInput(inpBlob)
output = net.forward()
```
- `1.0 / 255` → pikseller **0–1** aralığına ([[Veri Tipi ve Normalleştirme]])
- Giriş **368×368** → [[Blob]]

> [!note] Çift çevirme
> Resim önce `cvtColor` ile **RGB**'ye çevriliyor (matplotlib'de göstermek için), sonra `swapRB=True` onu **tekrar BGR**'ye çeviriyor. Yani modele aslında **BGR** gidiyor — Caffe modelleri genelde BGR ile eğitilir.

## 3. Çıktı: olasılık haritaları (heatmap)
Çıktı **tespit listesi değil**, her nokta için bir **harita**:
- `output[0, i, :, :]` → **i'nci noktanın** olasılık haritası (çıktı çözünürlüğü giriş boyutundan küçük, örn. 368 / 8 = 46×46)
- Haritada o noktanın **olması muhtemel yer parlak**, gerisi koyu
- Notebook 15 haritayı `cmap="jet"` ile çiziyor: her birinde **tek bir parlak leke** var

> Çıktıda 15'ten fazla kanal var: arka plan haritası ve **Part Affinity Fields** (hangi noktanın hangisiyle birleşeceğini gösteren haritalar, çok kişili pozlar için). Bu ders sadece ilk 15'ini kullanıyor.

## Model noktaları nasıl bulmayı öğreniyor?
Noktaları belirleyen **eğitilmiş model**; kod sadece haritadaki tepeyi okuyor.

**Eğitim ([[Supervised Learning]]):**
1. Binlerce insan fotoğrafında her eklem **elle işaretlenmiş** (etiket)
2. Her eklem için bir **hedef harita** hazırlanmış: işaretli noktada yumuşak parlak leke, gerisi 0
   ```
   0.0  0.0  0.0  0.0  0.0
   0.0  0.1  0.3  0.1  0.0
   0.0  0.3  1.0  0.3  0.0   ← dirsek
   0.0  0.1  0.3  0.1  0.0
   0.0  0.0  0.0  0.0  0.0
   ```
3. Model kendi haritasını üretir → hedefle karşılaştırır → hata → [[Model Nasıl Öğrenir|gradient descent]] ile düzeltir
   (Ev fiyatıyla aynı mantık; tahmin edilen şey tek sayı değil, bir **harita**)

**Model dirseği neye bakarak tanıyor? ([[CNN Katmanları]])**
- İlk katmanlar: kenar, renk geçişi, doku
- Orta katmanlar: kol, el, yüz gibi parçalar
- Son katmanlar: "üst kol ile ön kolun birleştiği yer = dirsek"
- **Bağlam:** bilek belirsizse, dirsek ve elin yerinden çıkarılır. Dosya adındaki **`4_stages`**: model haritaları 4 aşamada üretir, her aşama öncekinin tahminine bakıp düzeltir.

**Kodun payı:** `minMaxLoc` haritanın en parlak pikselini bulur → **konum** = eklemin yeri, **değer** = modelin ne kadar emin olduğu (0.1 altı → "görünmüyor", örn. arkada kalan el).

## 4. Noktaları çıkar
```python
scaleX = inWidth  / output.shape[3]     # harita → orijinal resim ölçeği
scaleY = inHeight / output.shape[2]
points = []
threshold = 0.1

for i in range(nPoints):
    probMap = output[0, i, :, :]
    minVal, prob, minLoc, point = cv2.minMaxLoc(probMap)   # haritadaki EN PARLAK nokta
    x, y = scaleX * point[0], scaleY * point[1]
    points.append((int(x), int(y)) if prob > threshold else None)
```
- **`cv2.minMaxLoc`**: dizideki en küçük / en büyük değeri ve **konumlarını** verir → en büyük değerin yeri = noktanın yeri
- Harita küçük (46×46) olduğu için konum **ölçeklenerek** orijinal resme taşınıyor ([[DNN ile Yüz Tespiti#6. Çıktıyı oku|normalize koordinatları piksele çevirme]] mantığı)
- Olasılık eşiğin altındaysa nokta `None` → görünmüyor / bulunamadı sayılır

## 5. Çiz
```python
for i, p in enumerate(points):                        # noktalar + numaraları
    cv2.circle(imPoints, p, 8, (255, 255, 0), thickness=-1)
    cv2.putText(imPoints, str(i), p, cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

for partA, partB in POSE_PAIRS:                       # iskelet
    if points[partA] and points[partB]:               # iki uç da bulunduysa
        cv2.line(imSkeleton, points[partA], points[partB], (255, 255, 0), 2)
```
> [!warning] Küçük hata
> Nokta çizme döngüsünde `None` kontrolü yok → bir nokta bulunamazsa `cv2.circle` hata verir. Düzeltme: `if p is None: continue`

## Sınır: tek kişi
`minMaxLoc` her haritada **sadece bir** en parlak nokta buluyor → bu kod **tek kişi** için çalışır. Birden fazla kişide sağ bilekler karışır. Çok kişili poz için makaledeki **Part Affinity Fields** kullanılıyor (hangi bilek hangi dirseğe ait).

> [!tip] YOLO bağlantısı
> YOLOv11'in hazır poz modelleri var (`yolo11n-pose.pt`): **çok kişili** ve çok daha hızlı. Kursta **10. bölüm (Poz Çıkarımı)** ve **11. bölüm (Anahtar Nokta Tespiti ile Sanal Buton)** bunu anlatıyor. Ultralytics'te sonuçlar `r.keypoints` içinde ([[Tahmin Ayarları#`Results`|Results]]).

## Quiz özeti
- Caffe modelini poz tahmininde kullanmanın zorluğu? → **Işık ve arka plan değişimlerine duyarlı olması** (en olası cevap)
  - Videoda çalışamaz → yanlış: video = kare kare resim, her kareye uygulanır
  - Gerçek zamanlı çalışamaz → yanlış: makalenin adı zaten *Realtime ...*
  - Çok kişide doğru değil → **model** çok kişili (*Multi-Person*); tek kişiyle sınırlı olan bizim **kodumuz** (`minMaxLoc`), model değil

İlgili: [[DNN ile Yüz Tespiti]] · [[DNN ile Nesne Tespiti]] · [[Blob]] · [[00 YOLOv11 - Ana Sayfa]]
