---
tags: [yolo, ultralytics, eğitim, dökümantasyon]
kaynak: https://docs.ultralytics.com/tr/modes/train/#train-settings
oluşturma: 2026-12-11
aliases: [Train Settings, Eğitim Parametreleri, model.train ayarları]
---

# Eğitim Ayarları (Train Settings)

`model.train()` ya da `yolo train` komutuna verilebilecek ayarlar. Hepsinin **varsayılan değeri** var, sadece değiştirmek istediklerini yazıyorsun.

```python
from ultralytics import YOLO
model = YOLO("yolo11n.pt")
model.train(data="drone.yaml", epochs=100, imgsz=640, batch=16, patience=20)
```
```bash
yolo detect train data=drone.yaml model=yolo11n.pt epochs=100 imgsz=640
```

> Açıklamalar kendi cümlelerimle. Güncel liste için dokümana bak.

## ⭐ En çok kullanılacaklar
| Ayar | Varsayılan | Ne işe yarar? |
|---|---|---|
| `model` | — | Başlangıç modeli: `yolo11n.pt` (hazır ağırlıklar, [[Transfer Öğrenme ve İnce Ayar\|transfer öğrenme]]) ya da `yolo11n.yaml` (sıfırdan mimari) |
| `data` | — | Veri setini tarif eden **YAML** dosyası: resimlerin yolu, sınıf isimleri |
| `epochs` | 100 | Veri setinin baştan sona **kaç kez** gösterileceği |
| `patience` | 100 | Doğrulama skoru bu kadar epoch iyileşmezse **erken durdur** ([[Overfitting ve Underfitting\|early stopping]]) |
| `batch` | 16 | Tek seferde işlenen resim sayısı. `-1` = GPU belleğine göre otomatik, `0.7` gibi ondalık = belleğin o oranını kullan |
| `imgsz` | 640 | Eğitimde resimlerin getirileceği boyut |
| `device` | otomatik | Nerede eğitilsin: `0` (1. GPU), `"cpu"`, `[0, 1]` (iki GPU) |
| `freeze` | yok | İlk N katmanı **dondur** ([[Transfer Öğrenme ve İnce Ayar#Katman dondurma (freeze)\|freeze]]) |
| `resume` | False | Yarıda kalan eğitime **son checkpoint'ten devam et** (Colab koparsa hayat kurtarır) |
| `project` / `name` | — | Sonuçların kaydedileceği klasör (`runs/detect/train` yerine) |

## 📊 Öğrenme oranı (learning rate) ve optimizer
Learning rate: [[Model Nasıl Öğrenir\|gradient descent]]'te her adımda parametrelerin **ne kadar** değiştirileceği.

| Ayar | Varsayılan | Ne işe yarar? |
|---|---|---|
| `optimizer` | `'auto'` | Parametreleri güncelleyen algoritma: `SGD`, `Adam`, `AdamW`... `auto` = Ultralytics kendisi seçer |
| `lr0` | 0.01 | **Başlangıç** öğrenme oranı |
| `lrf` | 0.01 | **Son** öğrenme oranı, `lr0`'ın oranı olarak (son lr = 0.01 × 0.01) |
| `cos_lr` | False | Öğrenme oranını düz değil **kosinüs eğrisiyle** azalt |
| `momentum` | 0.937 | Önceki adımların yönünü ne kadar koruyacağı (yokuş aşağı yuvarlanan top gibi) |
| `weight_decay` | 0.0005 | Ağırlıkların çok büyümesini cezalandırır → **regularization**, overfitting'e karşı |
| `warmup_epochs` | 3.0 | İlk epoch'larda öğrenme oranını küçükten başlatıp yavaşça artır (ani sarsıntıyı önler) |
| `warmup_momentum` | 0.8 | Warmup sırasındaki başlangıç momentumu |
| `warmup_bias_lr` | 0.1 | Warmup sırasında bias parametrelerinin öğrenme oranı |
| `nbs` | 64 | "Nominal" batch: küçük batch'lerde gradyanlar biriktirilip sanki 64'lük batch'miş gibi güncellenir |

## ⚖️ Kayıp (loss) ağırlıkları
Toplam hata birkaç parçanın ağırlıklı toplamı. Hangisine **ne kadar önem** verileceği:

| Ayar | Varsayılan | Hangi hata? |
|---|---|---|
| `box` | 7.5 | Kutunun **konumu / boyutu** ne kadar yanlış |
| `cls` | 0.5 | **Sınıf** tahmini ne kadar yanlış |
| `dfl` | 1.5 | Kutu kenarlarının hassas tahmini (Distribution Focal Loss) |
| `cls_pw` | 0.0 | Sınıflar **dengesizse** (biri çok, biri az örnekli) az olana ağırlık ver |
| `pose` / `kobj` / `rle` | 12.0 / 1.0 / 1.0 | Sadece **poz tahmini** (anahtar nokta) modelleri için |
| `angle` | 1.0 | Sadece **döndürülmüş kutu** (OBB) modelleri için |
| `dlog` / `dgrad` / `dlam` | — | Sadece **derinlik tahmini** modelleri için ([[Görüntü Türleri#Depth Map (Derinlik Haritası)\|depth map]]) |

## 🗂️ Veri ve hız
| Ayar | Varsayılan | Ne işe yarar? |
|---|---|---|
| `cache` | False | Resimleri **RAM'e** (`True` / `'ram'`) ya da **diske** (`'disk'`) önbellekle → daha hızlı epoch |
| `workers` | 8 | Veriyi yükleyen paralel iş parçacığı sayısı |
| `fraction` | 1.0 | Veri setinin **bir kısmıyla** eğit (`0.1` = %10, hızlı deneme için) |
| `single_cls` | False | Bütün sınıfları **tek sınıf** say ("drone / değil" gibi) |
| `classes` | — | Sadece seçilen sınıf ID'leriyle eğit |
| `rect` | False | Resimleri kareye zorlamadan, en az dolguyla (padding) dikdörtgen batch'ler |
| `multi_scale` | 0.0 | Her batch'te resim boyutunu rastgele değiştir → farklı ölçeklere dayanıklılık |
| `amp` | True | **Karma hassasiyet** (16 + 32 bit float): daha hızlı, daha az bellek |
| `tile` / `tile_overlap` | False / 0.2 | Büyük resimleri **parçalara (tile)** bölüp eğit, parçalar %20 örtüşür → çok büyük resimde küçük nesne için |
| `seed` | 0 | Rastgelelik tohumu → aynı ayarla **aynı sonuç** |
| `deterministic` | True | Tekrarlanabilirlik için deterministik algoritmaları zorla |

## 💾 Kaydetme ve doğrulama
| Ayar | Varsayılan | Ne işe yarar? |
|---|---|---|
| `save` | True | Checkpoint'leri ve son ağırlıkları kaydet (`best.pt`, `last.pt`) |
| `save_period` | -1 | Her N epoch'ta bir ayrıca kaydet (`-1` = kapalı) |
| `exist_ok` | False | Aynı isimli klasör varsa üzerine yaz (yoksa `train2`, `train3` açar) |
| `save_dir` | — | Kayıt klasörünü tam olarak belirt (`project`/`name`'i geçersiz kılar) |
| `val` | True | Her epoch sonunda **doğrulama** yap |
| `split` | `'val'` | Doğrulamada veri setinin hangi bölümü kullanılsın |
| `plots` | True | Eğitim grafiklerini kaydet (loss eğrileri, confusion matrix...) → [[Overfitting ve Underfitting\|train/val loss]] buradan izlenir |
| `max_det` | 300 | Doğrulamada bir resimdeki en fazla tespit sayısı |
| `verbose` | True | Terminale ayrıntılı çıktı yaz |

## 🧩 Diğer (ileri düzey)
| Ayar | Varsayılan | Ne işe yarar? |
|---|---|---|
| `time` | — | En fazla kaç **saat** eğitilsin; verilirse `epochs`'u geçersiz kılar |
| `pretrained` | True | Önceden eğitilmiş ağırlıklarla başla |
| `cls_remap` | True | Fine-tuning'de eşleşen sınıfların sınıflandırıcı satırlarını kopyala |
| `close_mosaic` | 10 | Son N epoch'ta **mosaic'i kapat** → model son epoch'larda gerçek görünümlü resimlerle bitirsin |
| `dropout` | 0.0 | Sadece sınıflandırma modelleri: eğitimde rastgele nöron kapatma (regularization) |
| `overlap_mask` / `mask_ratio` | True / 4 | Sadece **segmentasyon** modelleri: maskelerin birleştirilmesi ve küçültme oranı |
| `quantize` | — | INT8 ile **kuantizasyon farkındalıklı eğitim** (küçük cihazlarda çalıştırmak için) |
| `distill_model` / `dis` | — / 6.0 | **Distillation**: büyük "öğretmen" modelden küçük modele bilgi aktarma ve bu kaybın ağırlığı |
| `profile` | False | ONNX / TensorRT hızını ölç |
| `compile` | False | `torch.compile` ile hızlandırma |
| `channels_last` | — | Bellekte kanal-sonda düzen ([[HWC ve CHW]]) |
| `nms` | — | Doğrulamada hangi head'in kullanılacağı ([[Non-Maximum Suppression]]) |

## 🎨 Veri artırma (augmentation) ayarları
Hepsi **eğitim sırasında otomatik** uygulanıyor ([[Veri Artırımı]]). Çoğu bir **olasılık** ya da **aralık**.

| Ayar | Varsayılan | Ne yapar? |
|---|---|---|
| `hsv_h` | 0.015 | Renk tonunu (hue) rastgele kaydır ([[Renk Uzayları]]) |
| `hsv_s` | 0.7 | Doygunluğu rastgele değiştir |
| `hsv_v` | 0.4 | **Parlaklığı** rastgele değiştir |
| `degrees` | 0 | Rastgele **döndürme** aralığı (derece) |
| `translate` | 0.1 | Rastgele **kaydırma** (resmin %10'u kadar) |
| `scale` | 0.5 | Rastgele **büyütme / küçültme** |
| `shear` | 0 | Kaydırarak eğme (paralelkenar gibi) |
| `perspective` | 0 | Perspektif bükme ([[Özellik Eşleme ve Homografi\|homografi]] gibi) |
| `flipud` | 0 | **Dikey** aynalama olasılığı (baş aşağı) |
| `fliplr` | 0.5 | **Yatay** aynalama olasılığı (%50) |
| `bgr` | 0 | Kanalları BGR ↔ RGB çevirme olasılığı |
| `mosaic` | 1.0 | 4 resmi tek resimde birleştirme olasılığı |
| `mixup` | 0 | İki resmi ve etiketlerini **saydam üst üste** karıştır |
| `cutmix` | 0 | Bir resimden bir bölge kesip diğerine yapıştır |
| `copy_paste` | 0 | Nesneleri kopyalayıp başka resimlere yapıştır (`copy_paste_mode`: yöntem) |
| `erasing` | 0.4 | Rastgele bir bölgeyi silme olasılığı (sadece sınıflandırma) |
| `auto_augment` | `randaugment` | Sınıflandırma için otomatik artırma politikası |
| `augmentations` | — | Albumentations ile **kendi** dönüşümlerini ekle |

> [!tip] Hava savunma için düşünülecekler
> - Drone gökyüzünde her açıda görünebilir → `degrees` (örn. 10–15) ve `flipud` açmak mantıklı olabilir (arabada baş aşağı saçma, drone'da değil).
> - Uzak / küçük hedefler → `imgsz` büyütmek (örn. 1280), `tile` denemek, `scale` ile ölçek çeşitliliği.
> - Gökyüzü parlaklığı çok değişken → `hsv_v` önemli.
> - Az veri → `patience` küçük (20–30), gerekirse `freeze`.
> - Colab koparsa → `resume=True`.

İlgili: [[Veri Artırımı]] · [[Transfer Öğrenme ve İnce Ayar]] · [[Overfitting ve Underfitting]] · [[Non-Maximum Suppression]] · [[00 YOLOv11 - Ana Sayfa]]
