---
tags: [yolo, temel-kavramlar, eğitim]
oluşturma: 2026-12-05
aliases: [Transfer Learning, Fine-Tuning, İnce Ayar, Katman Dondurma, Freeze Layers]
---

# Transfer Öğrenme ve İnce Ayar

## Neden transfer öğrenme?
Derin öğrenme modellerini eğitmek **çok veri, zaman ve donanım** ister.
**Çözüm:** Zaten eğitilmiş bir modeli yeniden kullanmak.

> "Model, önceki görevde öğrendiği özellikleri yeni göreve aktarır." → **Transfer Learning (Aktarım Öğrenmesi)**

## Genel akış
**Kaynak görev** (büyük veri setinde eğitilmiş model, örn. ImageNet, COCO) → **Transfer** → **Hedef görev** (küçük veri seti, özel problem)

1. Önceden eğitilmiş bir model seçilir (ImageNet, COCO)
2. Yeni veri seti hazırlanır
3. Modelin üst katmanları (head) yeni göreve göre değiştirilir
4. Eğitim başlatılır (bazı katmanlar dondurulabilir)
5. Model yeni görevde optimize edilir

## İki türü
| | Feature Extraction (özellik çıkarımı) | Fine-Tuning (ince ayar) |
|---|---|---|
| Ne eğitilir? | **Sadece son katman** (head), gövde sabit | Head + **bazı / tüm katmanlar** serbest (unfreeze) |
| Hız | Hızlı | Daha yavaş |
| Doğruluk | İyi | **Daha yüksek** |
| Ne zaman? | Veri az, görev benzer | Veri yeterli ya da görüntüler farklı |

Fine-tuning YOLO'da daha iyi **mAP** ve **IoU** ([[Non-Maximum Suppression#IoU (Intersection over Union)|IoU]]) demek.
Örnek: COCO modeli (dondurulmuş) → bazı katmanlar serbest → trafik işaretleri verisiyle eğitim.

## Katman dondurma (freeze)
```bash
yolo detect train data=data.yaml model=yolo11n.pt freeze=10
```
- İlk 10 katman **dondurulur**: ağırlıkları eğitimde **değişmez**.
- Sadece son katmanlar (head) eğitilir.
- Küçük veri setlerinde **overfitting riskini azaltır**.

> Slaytta `yolov8n.pt` yazıyor, YOLOv11 için `yolo11n.pt`.

### Neden donduruyoruz? "Model nasıl öğreniyorsa öğrensin" neden olmuyor?
Dondurmak öğrenmeyi engellemek değil, **zaten öğrenilmiş iyi bilgiyi korumak**.

COCO'da eğitilmiş modelin katmanları ([[CNN Katmanları]]):
| Katmanlar | Ne öğrenmiş? | Yeni görevde işe yarar mı? |
|---|---|---|
| İlk | Kenar, köşe, renk geçişi, doku | ✅ Her görüntüde aynı |
| Orta | Göz, tekerlek, kanat gibi parçalar | Çoğunlukla ✅ |
| Son (head) | "Bu araba, kutusu şurada" | ❌ Göreve özel, değişmeli |

**Dondurmazsan (veri azken):**
1. **Bozulma (catastrophic forgetting):** Head başta rastgele olduğu için büyük hatalar üretir. Bu hatalar geriye yayılıp ([[Gradyan ve Piksel Duyarlılığı|backpropagation]]) ilk katmanların milyonlarca görüntüyle öğrendiği kenar / doku bilgisini bozar.
2. **Ezberleme ([[Model Nasıl Öğrenir#Overfitting|overfitting]]):** 500 görüntü, milyonlarca parametreyi yeniden ayarlamaya yetmez. Model genellemek yerine o 500 fotoğrafı ezberler.

**Ek fayda:** Dondurulan katmanlar için gradyan hesaplanmaz → **daha hızlı** eğitim, **daha az GPU belleği**.

> [!example] Benzetme
> Yıllardır resim yapan birine drone çizmeyi öğretirken fırça tutmayı baştan öğretmezsin, sadece "drone böyle görünür" dersin. Fırça tutuşunu değiştirmeye kalkarsan 3 günlük derste yılların becerisini bozabilirsin.

### Ne zaman dondurmamalı?
- **Veri çoksa:** Tüm katmanları eğitmek daha yüksek doğruluk verir.
- **Görüntüler çok farklıysa:** Örneğin termal / kızılötesi kamera. COCO'nun renkli fotoğraflarından öğrenilen ilk katmanlar o kadar uymayabilir → daha az katman dondur.

> [!note] Ultralytics varsayılanı
> Varsayılan olarak `freeze` yok: `model=yolo11n.pt` ile eğitince **tüm katmanlar** eğitilir ama başlangıç noktası COCO ağırlıkları olur. Bu da zaten transfer öğrenme (fine-tuning). `freeze=10` = "verim az, ilk 10 katmanı koru".

> [!tip] Hava savunma bağlantısı
> Sıfırdan değil, COCO'da eğitilmiş YOLO'yu drone verisiyle ince ayar yaparak eğiteceğiz. Veri az olursa `freeze` denenebilir. Termal kamera kullanılırsa daha az katman dondurmak gerekebilir.

İlgili: [[Eğitim ve Çıkarım]] · [[Veri Artırımı]] · [[00 YOLOv11 - Ana Sayfa]]
