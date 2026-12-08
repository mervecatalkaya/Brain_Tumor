#  Örüntü Tanıma — Beyin Tümörü MRI Sınıflandırma

**Brain Tumor MRI Classification** problemi kapsamında **MLP**, **CNN** ve **Capsule Network** mimarilerinin 4 sınıflı beyin MR görüntüleri üzerinde karşılaştırıldığı Google Colab tabanlı derin öğrenme çalışmasıdır[cite: 3].

## Sınıflar ve Veri Seti

Çalışmada Kaggle'daki *Brain Tumor MRI Dataset* (`masoudnickparvar/brain-tumor-mri-dataset`) kullanılarak `Training` ve `Testing` dizinleri üzerinden şu 4 sınıf incelenir[cite: 3]:

- `glioma`
- `meningioma`
- `notumor`
- `pituitary`

### Veri Ön İşleme ve Augmentation
- Görüntüler **128×128** piksel boyutuna ölçeklenir ve piksel değerleri `1./255` ile `[0, 1]` aralığına normalize edilir[cite: 3].
- Eğitim setinin **%20'si doğrulama (validation)** verisi olarak ayrılır; eğitim tarafında `rotation_range=15`, `width_shift_range=0.1`, `height_shift_range=0.1`, `horizontal_flip=True` ve `zoom_range=0.1` dönüşümleri uygulanırken test setinde yalnızca normalizasyon yapılır[cite: 3].
- MLP deneyleri için görüntüler `128×128×3` boyutundan **49.152** elemanlı düzleştirilmiş (flatten) vektörlere dönüştürülür[cite: 3].

---

## İncelenen Modeller ve Deneyler

| Bölüm | Model | Mimari ve Eğitim Özeti | Maks. Epoch |
| :--- | :--- | :--- | :---: |
| **Bölüm A (MLP)** | **MLP-1** | 2 gizli katman (`512` → `256`), `ReLU`, `Dropout(0.3)`, `Adam(lr=0.001)` | 50[cite: 3] |
| **Bölüm A (MLP)** | **MLP-2** | 3 gizli katman (`512` → `256` → `128`), `Tanh`, `Dropout`, `SGD(lr=0.01, momentum=0.9)` | 50[cite: 3] |
| **Bölüm A (MLP)** | **MLP-3** | 4 gizli katman (`1024` → `512` → `256` → `128`), `ReLU` + `BatchNormalization`, `Dropout`, `RMSprop(lr=0.001)` | 50[cite: 3] |
| **Bölüm B (CNN)** | **CNN-1** | 3 evrişim bloğu (`32` → `64` → `128`, `3×3` kernel), `MaxPooling2D(2, 2)`, `Dense(256)`, `Adam(lr=0.001)` | 50[cite: 3] |
| **Bölüm B (CNN)** | **CNN-2** | 4 evrişim bloğu (`5×5` ve `3×3` kerneller), `AveragePooling2D(2, 2)`, `Dense(512)`, `Adam(lr=0.0005)` | 50[cite: 3] |
| **Bölüm B (CNN)** | **CNN-3 (Multi-Scale)** | Ortak `3×3` giriş bloğu sonrası paralel `3×3` ve `5×5` kolların `Concatenate` birleşimi, `GlobalAveragePooling2D`, `Adam(lr=0.001)` | 50[cite: 3] |
| **Bölüm C (Bonus)** | **Capsule Network** | `Conv2D` → `PrimaryCaps` (8D × 32 grup) → `CapsuleLayer` (`DigitCaps`, 4 kapsül × 16D, `n_routing=3`, `squash`), `Adam(lr=0.001)` | 40[cite: 3] |

Tüm modellerde `EarlyStopping(patience=10, restore_best_weights=True)` ve `ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-6)` callback'leri kullanılır[cite: 3].

---

## Değerlendirme Metrikleri ve Çıktılar

Her model test seti üzerinde **Accuracy**, **macro Precision**, **macro Recall**, **macro F1** ve sınıf bazlı `classification_report` ile değerlendirilir; çalıştırıldığında aşağıdaki görseller ve model dosyaları üretilir[cite: 3]:

- `sinif_dagilimi.png` ve `ornek_goruntuler.png` — Eğitim/test sınıf dağılımları ve örnek MR görüntüleri[cite: 3]
- `*_egitim.png` ve `*_confusion.png` — Her model için kayıp/doğruluk eğrileri ve karmaşıklık matrisleri[cite: 3]
- `model_karsilastirma.png` ve `egitim_karsilastirma.png` — Tüm modellerin metrik ve doğrulama geçmişi karşılaştırmaları[cite: 3]
- `mlp1_model.h5`, `mlp2_model.h5`, `mlp3_model.h5`, `cnn1_model.h5`, `cnn2_model.h5`, `cnn3_model.h5`, `capsnet_model.h5` — Kaydedilen model ağırlıkları[cite: 3]

---

## Çalıştırma (Google Colab)

1. Notebook'u **GPU** donanım hızlandırıcısı açık olarak Google Colab'da aç[cite: 3].
2. *1. Veri Seti Yükleme* hücresinde veri setini yüklemek için `archive.zip` dosyasını doğrudan yükle veya kod içindeki Kaggle API / Google Drive bloklarını aktif hale getir[cite: 3].
3. Hücreleri sırasıyla çalıştırarak eğitim, metrik raporlama ve görselleştirme adımlarını tamamla[cite: 3].
