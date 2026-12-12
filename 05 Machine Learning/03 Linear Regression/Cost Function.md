---
tags: [machine-learning, linear-regression, cost-function]
oluşturma: 2026-12-12
aliases: [Maliyet Fonksiyonu, Squared Error, J(w,b), Kontur Grafiği]
---

# Cost Function (Maliyet Fonksiyonu)

**Soru:** [[Linear Regression]]'da hangi w ve b "iyi"? → Çizginin verilere ne kadar uymadığını **tek bir sayıyla** ölçmek lazım. O sayı = **cost (maliyet)**, $J$.

## Squared error cost function
$$J(w,b) = \frac{1}{2m}\sum_{i=1}^{m}\left(\hat{y}^{(i)} - y^{(i)}\right)^2 = \frac{1}{2m}\sum_{i=1}^{m}\left(f_{w,b}(x^{(i)}) - y^{(i)}\right)^2$$

| Parça | Anlamı |
|---|---|
| $\hat{y}^{(i)} - y^{(i)}$ | **Hata (error)**: i'nci örnekte tahmin − gerçek ([[Terminoloji ve Notasyon]]) |
| $(\ldots)^2$ | Karesini al → negatif hatalar pozitiflerle birbirini götürmesin, büyük hatalar daha çok cezalansın |
| $\sum_{i=1}^{m}$ | Bütün eğitim örneklerinin hatalarını topla |
| $\frac{1}{m}$ | Ortalama al → veri sayısı büyüdükçe J şişmesin |
| $\frac{1}{2}$ | Sadece kolaylık: türev alınca karedeki 2 ile sadeleşiyor (gradient descent'te) |

**Amaç:** $\underset{w,b}{\text{minimize}}\; J(w,b)$ → bütün $(x^{(i)}, y^{(i)})$ için $\hat{y}^{(i)}$, $y^{(i)}$'ye **olabildiğince yakın** olsun.

## İki grafik, iki farklı şey
| | Sol: $f_w(x)$ | Sağ: $J(w)$ |
|---|---|---|
| Neyin fonksiyonu? | **x**'in (w sabit) | **w**'nin |
| Ne gösteriyor? | Bir çizgi + veriler | Her çizginin **ne kadar kötü** olduğu |
| Bir nokta = | Bir ev | Bir **çizginin tamamı** |

**Sol grafikteki her çizgi → sağ grafikte tek bir nokta.**

## Örnek (sadeleştirilmiş: b = 0)
Veri: (1, 1), (2, 2), (3, 3), m = 3. Model: $f_w(x) = wx$

| w | Hesap | J(w) |
|---|---|---|
| 1 | Çizgi noktaların tam üstünden geçer, hata yok | **0** ← minimum |
| 0.5 | $\frac{1}{6}[(0.5-1)^2 + (1-2)^2 + (1.5-3)^2] = \frac{3.5}{6}$ | ≈ 0.58 |
| 0 | $\frac{1}{6}[1^2 + 2^2 + 3^2] = \frac{14}{6}$ | ≈ 2.33 |
| −0.5 | | 5.25 |

Bütün w'ler için J hesaplanıp işaretlenince → **U şeklinde eğri**. En alt nokta (w = 1) = en iyi çizgi.

## 2D eğriden 3D kaseye
![[cost_2d_3d_kontur.png]]
*Aynı veri (1,1), (2,2), (3,3) için çizdirdim.*

**1) b = 0 sabitken:** J **tek değişkene** (w) bağlı → 2 eksen yeter: yatay w, dikey J → **U eğrisi**.

**2) w ve b ikisi birden değişince:** J **iki değişkene** bağlı → 3 eksen lazım:
- Yerde iki eksen: **w** ve **b**
- Yukarı doğru: **J** (yükseklik)

Yerdeki her nokta (w, b) = bir çizgi; o noktanın **yüksekliği** = o çizginin maliyeti. Bütün noktalar birleşince yüzey çıkıyor → **kase (bowl)**. Kasenin **dibi** = minimum = en iyi (w, b).

> 1. grafikteki U eğrisi, aslında kasenin **b = 0'dan dilimlenmiş** hâli (2. grafikteki siyah çizgi). Kaseyi bıçakla kesersen kesitte U görürsün.

**3) Kontur grafiği:** 3D çizmek / okumak zor → kaseye **tam yukarıdan** bakılıyor.
- **Her halka (elips) = aynı J yüksekliğindeki noktalar.** Kaseyi yatay olarak belli bir yükseklikte kesip kesiti yere çizmek gibi.
- Halkalar **küçüldükçe** kasenin dibine iniyorsun → **en küçük halkanın ortası = minimum**.
- Dersteki **Fuji Dağı** benzetmesi: haritalardaki eş yükselti eğrileri. Dağın her halkası aynı rakım. Kase ters dağ gibi: halkaların ortası tepe değil, **çukur**.

## Dersteki 3 renkli çarpı
Kontur grafiğinde mavi, turuncu, yeşil çarpılar **aynı halka üzerinde** → üçünün J'si **aynı**. Ama sol grafikte üçü **farklı çizgiler**. Yani farklı (w, b) çiftleri aynı derecede kötü olabilir. Üçü de minimumdan uzak → hepsi verilere kötü uyuyor.

## Sonraki adım
Bütün (w, b)'leri tek tek deneyip J hesaplamak imkânsız (sonsuz tane). Kasenin dibine **adım adım inmenin** yolu → **gradient descent** ([[Model Nasıl Öğrenir]]).

> [!tip] Görüntü işleme bağlantısı
> YOLO eğitiminde de bir J var (box + cls + dfl kayıplarının toplamı, [[Eğitim Ayarları#⚖️ Kayıp (loss) ağırlıkları|loss ağırlıkları]]). Tek fark: 2 parametre değil **milyonlarca** → kase çizilemez ama fikir aynı: en düşük kaybı veren parametreleri bul.

İlgili: [[Linear Regression]] · [[Terminoloji ve Notasyon]] · [[Model Nasıl Öğrenir]]
