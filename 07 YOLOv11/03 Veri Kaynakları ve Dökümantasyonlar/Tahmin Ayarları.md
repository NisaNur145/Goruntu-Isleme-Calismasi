---
tags: [yolo, ultralytics, tahmin, dökümantasyon]
kaynak: https://docs.ultralytics.com/tr/modes/predict
oluşturma: 2026-12-11
aliases: [Predict Settings, Predict, Çıkarım Ayarları, model.predict]
---

# Tahmin Ayarları (Predict Mode)

**Tahmin (predict / inference):** Eğitilmiş modeli **yeni** resim / videolarda kullanmak. Gerçek hayattaki kullanım bu ([[Eğitim ve Çıkarım]]).

```python
from ultralytics import YOLO
model = YOLO("best.pt")
results = model.predict("drone.jpg", conf=0.4, save=True)

for r in results:
    for kutu in r.boxes:
        x1, y1, x2, y2 = kutu.xyxy[0].tolist()
        print(r.names[int(kutu.cls)], float(kutu.conf), x1, y1, x2, y2)
```
```bash
yolo detect predict model=best.pt source=drone.jpg conf=0.4
```

> Açıklamalar kendi cümlelerimle.

## Girdi kaynakları (`source`)
| Kaynak | Örnek | Not |
|---|---|---|
| Resim dosyası | `"drone.jpg"` | |
| Klasör / glob | `"resimler/"`, `"resimler/*.jpg"` | `stream=True` önerilir |
| Video | `"video.mp4"` | `stream=True` önerilir |
| **Kamera** | `0` | `stream=True` |
| URL / YouTube | `"https://..."` | |
| Canlı yayın | RTSP, RTMP, TCP, IP kamera adresi | `stream=True` |
| Ekran | `"screen"` | Ekran görüntüsü üzerinde tahmin |
| NumPy / OpenCV dizisi | `cv2.imread(...)` | **BGR, HWC, uint8** ([[HWC ve CHW]]) |
| PIL resmi | `Image.open(...)` | |
| Torch tensörü | | **RGB, BCHW, float32, 0–1** ([[Veri Tipi ve Normalleştirme]]) |

> [!tip] `stream=True` ne işe yarar?
> Normalde bütün sonuçlar bir **listede** toplanır → uzun videoda RAM dolar. `stream=True` ile sonuçlar **tek tek** üretilir (generator), her kare işlenip bırakılır.
> ```python
> for r in model.predict("video.mp4", stream=True):
>     ...  # her kare için
> ```

## Ayarlar
### ⭐ En çok kullanılacaklar
| Ayar | Varsayılan | Ne işe yarar? |
|---|---|---|
| `source` | — | Girdi (yukarıdaki tablo) |
| `conf` | **0.25** | Bu güvenin altındaki tespitleri at |
| `iou` | **0.5** | NMS eşiği; küçültürsen örtüşen kutular daha çok bastırılır ([[Non-Maximum Suppression]]) |
| `imgsz` | 640 | Resmin getirileceği boyut (kare ya da `(h, w)`) |
| `device` | otomatik | `"cpu"`, `"cuda:0"`, `"mps"`... |
| `classes` | — | Sadece bu sınıf ID'lerini döndür (örn. COCO'da sadece kuş ve uçak) |
| `max_det` | 1000 | Resim başına en fazla tespit |
| `stream` | False | Sonuçları liste yerine tek tek üret |

### Video / canlı yayın
| Ayar | Varsayılan | Ne işe yarar? |
|---|---|---|
| `vid_stride` | 1 | Her N. kareyi işle (2 = bir kare atla → 2 kat hız) |
| `stream_buffer` | False | Canlı yayında gelen kareleri **kuyruğa al** (False = yetişemezsen eski kareleri at → gecikme olmaz) |
| `batch` | 1 | Klasör / video / `.txt` kaynaklarında aynı anda işlenen kare |

### Doğruluk / ileri düzey
| Ayar | Varsayılan | Ne işe yarar? |
|---|---|---|
| `augment` | False | Test-time augmentation: daha yavaş, daha sağlam |
| `agnostic_nms` | False | Farklı sınıftan örtüşen kutuları da bastır |
| `tile` / `tile_overlap` | False / 0.2 | Resmi parçalara bölüp tahmin et, sonuçları orijinal koordinatlara taşı → **büyük resimde küçük nesne** |
| `rect` | True | En az dolguyla dikdörtgen işleme |
| `quantize` | — | Hassasiyet (FP16 / FP32) |
| `dnn` | False | ONNX modelini OpenCV DNN ile çalıştır ([[DNN ile Yüz Tespiti]]) |
| `data` | — | Model sınıf isimlerini bilmiyorsa YAML'dan al |
| `visualize` | False | Modelin **nereye baktığını** gösteren ısı haritaları kaydet |
| `embed` | — | Tahmin yerine seçilen katmanlardan **özellik vektörü** döndür |
| `retina_masks` | True | Segmentasyon maskelerini orijinal çözünürlükte ver |
| `nms` | — | NMS kullan / NMS'siz head |
| `project` / `name` | — | Kayıt klasörü |
| `verbose` | True | Ayrıntılı çıktı |
| `compile` / `channels_last` | False / — | Hız ayarları |

### Görselleştirme ve kaydetme
| Ayar | Varsayılan | Ne işe yarar? |
|---|---|---|
| `show` | False | Sonucu pencerede göster |
| `save` | False (Python) / **True (CLI)** | Kutulu resmi / videoyu kaydet |
| `save_frames` | False | Videonun karelerini ayrı resim olarak kaydet |
| `save_txt` | False | Tespitleri `.txt` dosyasına yaz |
| `save_conf` | False | `.txt`'ye güven puanını da ekle |
| `save_crop` | False | **Tespit edilen nesneleri kırpıp** ayrı resim olarak kaydet (veri toplamak için çok işe yarar) |
| `show_labels` / `show_conf` / `show_boxes` | True | Sınıf adı / güven / kutu çizilsin mi |
| `line_width` | otomatik | Kutu çizgi kalınlığı |

## Sonuç nesneleri
`model.predict()` → `Results` listesi (her resim / kare için bir tane).

### `Results`
| Özellik | İçinde ne var? |
|---|---|
| `boxes` | Tespit kutuları (aşağıda) |
| `masks` / `keypoints` / `obb` / `probs` | Segmentasyon / poz / döndürülmüş kutu / sınıflandırma sonuçları |
| `orig_img` / `orig_shape` | Orijinal resim (NumPy) ve boyutu |
| `names` | Sınıf ID → isim sözlüğü (`{0: 'drone', 1: 'kuş'}`) |
| `speed` | Ön işleme, çıkarım, son işleme süreleri (ms) |
| `path` / `save_dir` | Kaynak dosya / kayıt klasörü |
| `plot()` | Kutuları çizilmiş resmi döndürür (BGR NumPy) |

### `Boxes` (`r.boxes`)
| Özellik | Format |
|---|---|
| `xyxy` | Sol üst (x1, y1) + sağ alt (x2, y2), **piksel** |
| `xywh` | **Merkez** (x, y) + genişlik, yükseklik, piksel |
| `xyxyn` / `xywhn` | Aynıları, **0–1 arası normalize** |
| `conf` | Güven puanları |
| `cls` | Sınıf ID'leri |
| `id` | **Takip ID'si** (sadece `model.track()` ile) → [[Nesne Takibi]] |

Değerler **torch tensörü**: `.cpu().numpy()` ya da `.tolist()` ile düz sayıya çevir.

> [!note] `xyxy` mi `xywh` mı?
> Aynı kutunun iki yazımı. Çizim için `xyxy` (`cv2.rectangle` iki köşe ister), **hedefin merkezini** takip etmek için `xywh` (ilk iki sayı = merkez). YOLO etiket dosyaları da `xywhn` formatında.

> [!tip] Hava savunma için
> - Canlı kamera → `stream=True`, gecikme olmasın diye `stream_buffer=False`.
> - Hız yetmezse → `vid_stride=2` ya da daha küçük `imgsz` / model.
> - Hedefin merkezi → `r.boxes.xywh[:, :2]` (nişan alma / takip için).
> - Yeni veri toplamak → `save_crop=True` ile tespit edilenleri kırpıp kaydet.

İlgili: [[Doğrulama Ayarları]] · [[Eğitim Ayarları]] · [[Dışa Aktarma Ayarları]] · [[00 YOLOv11 - Ana Sayfa]]
