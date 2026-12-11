---
tags: [yolo, ultralytics, doğrulama, dökümantasyon]
kaynak: https://docs.ultralytics.com/tr/modes/val
oluşturma: 2026-12-11
aliases: [Val Settings, Validation, Doğrulama, model.val, mAP]
---

# Doğrulama Ayarları (Val Mode)

**Doğrulama (validation):** Eğitilmiş modeli, **eğitimde görmediği** etiketli resimlerde test edip **ne kadar iyi** olduğunu sayılarla ölçmek.

```python
from ultralytics import YOLO
model = YOLO("runs/detect/train/weights/best.pt")
metrics = model.val(data="drone.yaml")      # ayar vermezsen eğitimdekileri hatırlar
print(metrics.box.map50, metrics.box.map)
```
```bash
yolo detect val model=best.pt data=drone.yaml
```

> Eğitimde `val=True` olduğu için her epoch sonunda zaten otomatik doğrulama yapılıyor ([[Eğitim Ayarları]]). `model.val()` bunu **eğitimden sonra ayrıca** çalıştırmak için.

## Önce metrikler: sayılar ne anlama geliyor?
Bir tahmin kutusu, gerçek kutuyla **IoU ≥ eşik** ise "doğru" sayılır ([[Non-Maximum Suppression#IoU (Intersection over Union)|IoU]]).

| Terim | Anlamı | Drone örneği |
|---|---|---|
| **TP** (true positive) | Doğru tespit | Drone var, model buldu |
| **FP** (false positive) | Yanlış alarm | Kuşa "drone" dedi |
| **FN** (false negative) | Kaçırılan | Drone vardı, model görmedi |

| Metrik | Formül | Soru |
|---|---|---|
| **Precision (P)** | TP / (TP + FP) | "Drone" dediklerimin ne kadarı **gerçekten** drone? |
| **Recall (R)** | TP / (TP + FN) | Gerçek drone'ların ne kadarını **yakaladım**? |
| **F1** | P ve R'nin harmonik ortalaması | İkisinin dengesi |
| **AP** | Precision–recall eğrisinin altındaki alan | Tüm güven eşiklerinde ortalama başarı, **tek sınıf** için |
| **mAP** | Tüm sınıfların AP ortalaması | Modelin **genel** notu |
| **mAP50** | IoU eşiği 0.5 iken mAP | Kutu "aşağı yukarı" doğruysa yeter |
| **mAP50-95** | IoU 0.5, 0.55, … 0.95 eşiklerinin ortalaması | Kutu **çok hassas** da olmalı → daha zor, daha düşük çıkar |

> [!tip] Hava savunmada hangisi önemli?
> Drone kaçırmak (FN) çok pahalı → **recall** kritik. Ama her kuşa alarm veren sistem de işe yaramaz → precision'ı da izle. Raporlarda genelde **mAP50** ve **mAP50-95** verilir.

### Python'da metriklere erişim
| Kod | Ne verir? |
|---|---|
| `metrics.box.map` | mAP50-95 |
| `metrics.box.map50` | mAP50 |
| `metrics.box.map75` | mAP75 |
| `metrics.box.maps` | Her sınıfın ayrı mAP50-95'i |
| `metrics.box.ap_class_index` | Değerlendirilen sınıfların indeksleri |
| `metrics.box.image_metrics` | Resim başına precision, recall, F1, TP, FP, FN (IoU 0.5'te) |

Özet tabloyu dışa aktarma: `metrics.summary()`, `to_df()`, `to_csv()`, `to_json()`.

## Ayarlar
> Açıklamalar kendi cümlelerimle.

### ⭐ En çok kullanılacaklar
| Ayar | Varsayılan | Ne işe yarar? |
|---|---|---|
| `data` | — | Veri seti YAML'ı (içinde doğrulama verisinin yolu olmalı) |
| `split` | `'val'` | Hangi bölümle test: `val`, `test` ya da `train` |
| `imgsz` | 640 | Resimlerin getirileceği boyut |
| `batch` | 16 | Tek seferde işlenen resim; büyüdükçe daha çok GPU belleği |
| `conf` | **0.001** | En düşük güven eşiği |
| `iou` | 0.7 | NMS'in IoU eşiği ([[Non-Maximum Suppression]]) |
| `device` | otomatik | `0`, `"cpu"`... |
| `plots` | True | Confusion matrix, PR eğrileri, tahmin örnekleri kaydet |

> [!warning] Neden `conf` burada 0.001, predict'te 0.25?
> Doğrulamada **bütün** güven eşiklerindeki başarı ölçülüyor (precision–recall eğrisi, AP). Bunun için düşük güvenli tahminler de lazım → eşik neredeyse sıfır. **Gerçek kullanımda** (predict) ise yanlış alarmı azaltmak için 0.25 gibi bir eşik kullanılıyor. Yani val'daki `conf`'u kendi kullanım eşiğin sanma.

### Veri ve kapsam
| Ayar | Varsayılan | Ne işe yarar? |
|---|---|---|
| `classes` | — | Sadece seçilen sınıf ID'lerini değerlendir |
| `single_cls` | False | Bütün sınıfları tek sınıf say |
| `fraction` | 1.0 | Verinin bir kısmıyla test (oran ya da resim sayısı) |
| `rect` | **True** | Benzer en-boy oranlı resimleri dikdörtgen batch'le → hızlı; ama predict'tekinden **biraz farklı** sonuç verebilir |
| `tile` / `tile_overlap` | False / 0.2 | Büyük resmi parçalayarak test et, puanı yine tam resmin etiketlerine göre hesapla |
| `max_det` | 300 | Resim başına en fazla tespit |
| `agnostic_nms` | False | NMS'i **sınıflar arası** da uygula (farklı sınıftan örtüşen kutuları da bastır) |
| `nms` | — | NMS kullan (varsayılan); NMS'siz head destekleniyorsa `False` |
| `augment` | False | **Test-time augmentation**: resmin çevrilmiş / ölçeklenmiş hâllerinde de tahmin edip birleştir → yavaş ama bazen daha doğru |

### Kaydetme ve görselleştirme
| Ayar | Varsayılan | Ne işe yarar? |
|---|---|---|
| `project` / `name` | — | Sonuç klasörü |
| `save_json` | False | Sonuçları JSON'a kaydet; tespitte **küçük / orta / büyük** nesne mAP'lerini de raporlar |
| `save_txt` | False | Her resim için tespitleri ayrı bir `.txt` dosyasına yaz |
| `save_conf` | False | `.txt` dosyalarına güven puanını da ekle (`save_txt` gerekli) |
| `visualize` | False | Gerçek kutular, TP, FP ve FN'leri resim üzerinde göster |
| `show_labels` / `show_conf` | True / True | Görselleştirmede sınıf adı / güven puanı yazılsın mı (`visualize` gerekli) |
| `verbose` | True | Sınıf bazında metrikleri ve ilerlemeyi yazdır |

### Hız / donanım (ileri düzey)
| Ayar | Varsayılan | Ne işe yarar? |
|---|---|---|
| `workers` | 8 | Veri yükleme iş parçacığı (`0` = ana thread) |
| `quantize` | — | Doğrulama hassasiyeti (FP16 / FP32) |
| `dnn` | False | ONNX modeli **OpenCV DNN** ile çalıştır ([[DNN ile Yüz Tespiti]]) |
| `compile` | False | `torch.compile` (PyTorch 2.x) |
| `channels_last` | — | NHWC bellek düzeni ([[HWC ve CHW]]) |

> [!tip] Hava savunma için
> - `save_json=True` → **küçük nesne mAP'i** ayrı görünür. Uzak drone'lar küçük olduğu için asıl bakılacak sayı bu olabilir.
> - `visualize=True` → modelin **neyi kaçırdığını (FN)** ve **neye yanlış alarm verdiğini (FP)** resim üzerinde gör → hangi tür veriyi eklemen gerektiğini anlarsın.
> - Son raporda `split='test'` ile, eğitim sırasında hiç kullanılmamış test setinde ölç.

İlgili: [[Eğitim Ayarları]] · [[Non-Maximum Suppression]] · [[Overfitting ve Underfitting]] · [[00 YOLOv11 - Ana Sayfa]]
