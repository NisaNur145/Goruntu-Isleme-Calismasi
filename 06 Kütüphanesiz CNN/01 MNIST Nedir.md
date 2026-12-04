---
tags: [cnn, mnist, veri-seti]
oluşturma: 2026-12-04
---

# MNIST Nedir?

**El yazısı rakamlardan oluşan bir veri seti.** Bir program değil: binlerce rakam resmi + her resmin hangi rakam olduğunu söyleyen **etiketler**.

## İçinde ne var?
- **70.000 resim:** 60.000 eğitim + 10.000 test
- Her resim **28 × 28 piksel, gri tonlamalı**, her piksel 0–255 → bir resim = **784 sayılık** bir matris
- Her resmin bir **etiketi** var (0–9)
- **Arka plan siyah (0), rakam beyaz.** Kâğıdın tersi, çünkü rakamın olduğu yerler büyük değer, boş yerler 0 olunca hesap kolaylaşıyor.

İnternette "MNIST" diye aratınca çıkan 10×10'luk tablolar sadece **önizleme**: her rakamdan 10 örnek. Asıl veri ayrı dosyalarda → [[02 MNIST Dosyalarını Okumak]]

## Nereden çıktı?
- Adı: **Modified NIST**. NIST, ABD'nin standartlar enstitüsü.
- NIST'in nüfus sayımı çalışanlarından ve lise öğrencilerinden topladığı el yazısı rakamları **Yann LeCun** ve arkadaşları 1998'de düzenledi: küçültüldü, ortalandı, bugünkü hâline geldi.
- Test setinin ilk 5000 örneği orijinal NIST eğitim setinden, son 5000'i NIST test setinden. İlk 5000 daha temiz ve kolay.
- LeCun'un **LeNet-5**'i bu veriyle eğitildi → [[Dijital Görüntünün Kısa Tarihi]]

## Nerede kullanılmış?
- **Arka plan:** 90'larda LeCun'un ekibi banka çeklerindeki ve posta zarflarındaki rakamları okuyan sistemler geliştiriyordu.
- **MNIST'in kendisi:** Gerçek bir uygulamada değil, **araştırmada karşılaştırma ölçütü** (benchmark) olarak. Herkes yöntemini aynı 10.000 test resminde deniyor, hata oranları karşılaştırılıyor.

## Neden herkes MNIST ile başlıyor?
Görüntü sınıflandırmanın **"Hello World"ü**:
- **Küçük:** bütün veri ≈ 11 MB, laptopta dakikalarda eğitilir
- **Temiz:** ortalanmış ve boyutlandırılmış, ön işleme gerekmiyor
- **Ama kolay değil:** 7'lerin bazılarında ortada çizgi var bazılarında yok, 4'lerin üstü açık ya da kapalı, 1'ler düz ya da eğik. Ağın bütün bu farklılıklara rağmen rakamı tanıması gerekiyor.

İlgili: [[00 Kütüphanesiz CNN - Ana Sayfa]] · [[Classification]] (MNIST 10 sınıflı bir classification problemi)
