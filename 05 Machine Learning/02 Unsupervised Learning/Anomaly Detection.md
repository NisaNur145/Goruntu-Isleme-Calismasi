---
tags: [machine-learning, unsupervised-learning]
oluşturma: 2026-12-05
---

# Anomaly Detection (Anomali Tespiti)

> Find unusual data points.

[[Unsupervised Learning]]'in bir türü. Verinin "normal" halini öğrenir, ona **uymayan** noktaları işaretler.

## Örnekler
- **Kredi kartı dolandırıcılığı:** Kişinin normal harcama alışkanlığına uymayan işlem
- **Fabrika:** Hatalı üretilmiş parça
- **Sunucu:** Olağandışı trafik (saldırı olabilir)

## Neden unsupervised?
Anormal durumlar **nadir** ve **çeşitli**. Her dolandırıcılık türünü önceden etiketlemek imkânsız. Model "normali" öğrenince, daha önce hiç görmediği tuhaflıkları da yakalayabilir.

## Görüntü işleme bağlantısı
Üretim hattında kameradan gelen görüntülerde kusurlu ürün tespiti. Güvenlik kamerasında olağandışı hareket tespiti.

İlgili: [[Clustering]]
