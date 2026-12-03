# Değerlendirme seti (Faz 0)

Köşe riski eşiklerinin (`max_contour_complexity`, yuvarlaklık eşiği, puanlar) şu an
**az örnekle seçilmiş tahminler** olduğunu biliyoruz. Bu klasör, onları ölçmek ve
ayarlamak için gereken en küçük altyapıdır: etiket biçimi, model destekli ön-etiketleme,
metrik raporu ve eşik taraması.

Tüm komutlar repo kökünden, sanal ortamla çalışır:

```bash
source .venv/bin/activate
```

## Akış

### 1. Görselleri koyun

JPEG/PNG dosyalarını `evaluation/images/` içine koyun (alt klasör olabilir). Bu klasör
**git'e girmez**; çocuk odası fotoğrafları özel veri olabilir.

Hedef: **en az 50 görsel**. Hedef nesneleri (sehpa, masa, çalışma masası, komodin, şifonyer)
farklı açı, ışık ve köşe tipleriyle (sivri, yuvarlak, köşe koruyuculu) kapsasın. Köşe
koruyuculu ve yuvarlak köşeli örnekleri unutmayın; aksi halde yanlış alarm ölçülemez.

### 2. Modelle ön-etiketleyin

```bash
python -m evaluation.run prelabel
```

Her görseli pipeline'dan geçirip `evaluation/labels.json` içine **yarım** bir girdi yazar
(`"labeled": false`) ve kutu id'leri çizili önizlemeleri `evaluation/previews/` altına koyar.
Zaten listedeki görseller atlanır; elle yaptığınız etiketlerin üzerine yazılmaz.

### 3. Etiketleri düzeltin

`labels.json` içinde her görsel için:

```json
"room001.jpg": {
  "labeled": true,
  "furniture": [
    {
      "id": "f1",
      "category": "coffee_table",
      "box": [120, 340, 560, 610],
      "corner_type": "sharp",
      "flag": true,
      "notes": ""
    }
  ],
  "hazards": [
    { "id": "h1", "category": "knife", "box": [10, 20, 80, 90] }
  ]
}
```

| Alan | Değerler | Anlamı |
| --- | --- | --- |
| `category` | `table`, `coffee_table`, `desk`, `cabinet`, `nightstand`, `dresser`, `shelf` | Mobilya türü. Listede olmayan mobilyayı **silin** (ör. kanepe). |
| `corner_type` | `sharp`, `rounded`, `protected`, `unknown` | Çocuğun erişebileceği köşelerin genel durumu. `protected` = köşe koruyucu var. |
| `flag` | `true` / `false` | **2–6 yaş için bu mobilyanın köşeleri uyarıya değer mi?** Sizin güvenlik kararınız. |
| `box` | `[x_min, y_min, x_max, y_max]` | Piksel koordinatı. Önizlemedeki kutu yanlışsa düzeltin, kaçırılan mobilyayı **ekleyin**. |
| `hazards` | `knife`, `scissors`, `electrical_outlet`, `electrical_cable`, `medicine_bottle`, `detergent_bottle`, `lighter`, `matchbox` | İsteğe bağlı; tehlikeli nesne tespitini de ölçmek istiyorsanız. Yanlış tespitleri silin, kaçırılanları ekleyin. |

Önemli noktalar:

- **Ön-etiket yalnızca başlangıçtır.** Modelin yanlışını ona uyarak "doğru" yapmayın; aksi halde
  ölçüm kendini onaylar. Kutuyu ve kategoriyi görüntüye göre karar verin.
- `flag` kararı için tutarlı bir ölçüt belirleyin (ör. "çocuk baş hizasında sert, çıkıntılı
  köşe") ve tüm görsellerde aynısını uygulayın.
- Bir görseli bitirince `"labeled": true` yapın. **Yalnızca `labeled: true` olanlar ölçülür.**
- Bütün mobilyalar etiketlenmeli: etiketlenmeyen ama doğru bulunan mobilya "yanlış alarm"
  sayılır.

### 4. Doğrulayın

```bash
python -m evaluation.run validate
```

Eksik alan, geçersiz kategori, tekrar eden id, bozuk kutu ve eksik görsel dosyasını listeler.

### 5. Ölçün

```bash
python -m evaluation.run evaluate            # önbellekten, yoksa modeli çalıştırır
python -m evaluation.run evaluate --refresh  # kodu değiştirdiyseniz yeniden üret
```

Rapor (ve `evaluation/report.json`):

- **Mobilya tespiti:** precision/recall (IoU ≥ 0.5), kategori doğruluğu, kategori kırılımı.
- **Köşe riski (flag):** TP/FP/FN/TN, precision/recall/F1, **kaçırılan** ve **yanlış alarm**
  listesi (görsel + id + neden). Örn. `risk üretilmedi (cabinet)` = tespit edildi ama o
  kategorinin kuralı yok.
- **Köşe tipi:** geometri sharp / not_sharp tahmini; **kapsam** (geometrinin güvenilir
  olduğu oran) ve doğruluk. Düşük kapsam, geometrinin çoğu zaman devreye girmediği anlamına gelir.
- **Tehlikeli nesneler:** etiketlediyseniz precision/recall.

### 6. Eşikleri tarayın

```bash
python -m evaluation.run sweep
```

Önbellekteki maskelerden, **modeli yeniden çalıştırmadan**, `max_contour_complexity`,
yuvarlaklık eşiği ve keskin-açı eşiği kombinasyonlarını dener. Küçük sette en iyi kombinasyon
aşırı uyum olabilir: bulduğunuz değeri etiketlenmemiş yeni görsellerde doğrulamadan
`risk_rules.json` / `corner_analysis_service.py` içine taşımayın.

## Notlar

- Önbellek `evaluation/cache/` altında; hangi kod sürümüyle (git sha) üretildiği saklanır ve
  farklıysa uyarı verilir.
- Global seçenekler alt komuttan **önce** gelir:
  `python -m evaluation.run --images yol/ --labels etiket.json evaluate`.
- Metrik ve etiket mantığı modelsiz testlerle korunur: `tests/test_evaluation.py`.
