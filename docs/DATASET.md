# Dataset dan data contract

## Dataset yang disertakan

| Komponen | Jumlah |
|---|---:|
| Raw identity images | 732 |
| Labeled images | 632 |
| Unlabeled competition images | 100 |
| Label-derived groups pada labeled set | 152 |
| Repeated groups / captures di dalamnya | 26 / 506 |
| Address-present labeled records | 112 |
| Blank Address labeled records | 520 |

Source berada di `original_project/dataset/`. Seluruh original files dipertahankan, termasuk spreadsheet. `identity-ocr audit` memeriksa file set dan SHA-256 terhadap original inventory sebelum melaporkan cohort counts.

## Ground-truth CSV

Schema sumber:

```text
filename,name,birth_date,address
```

Sebanyak 131 data rows terbungkus sebagai satu CSV field yang masih memuat record empat kolom di dalamnya. `identity_ocr.dataset.load_ground_truth()` melakukan satu tambahan CSV parse pada rows tersebut, lalu memeriksa row width dan unique filenames. Source CSV tidak ditulis ulang.

Setelah parsing, seluruh 632 rows memiliki Name dan DOB; 112 rows memiliki nonblank Address. Raw XLSX date cells dapat memakai Excel serial dates/number formats. Untuk reproduksi archived benchmark, normalized labels dalam frozen table menjadi scoring reference; untuk raw-image diagnostic, labels berasal dari repaired CSV parser.

## Schemas aktif

| Artifact | Kolom penting |
|---|---|
| Scored research predictions | `filename`, `has_ground_truth`, `*_gt`, `*_pred`, per-field/record metrics, retained metadata |
| OCR line | `text`, `confidence`, `bbox` sebagai empat `(x,y)` points |
| Image-only output | `filename`, `input_sha256`, `name`, `birth_date`, `address`, `route`, `ocr_items`, `quality`, `needs_review`, `configuration` |
| Model metadata | `sha256`, training role/count, feature schema, hyperparameters, sklearn version, validation scope |

Image-only inference tidak membaca `*_gt`, `identity_group`, atau frozen prediction tables. Benchmark runner menggabungkan ground truth setelah `predict(image)` selesai.

## Families dan routes

Coarse labeled families terdiri dari 100 MyKad, 182 MRZ documents, dan 350 Generic ID. `Generic ID` merupakan routing bucket yang mencakup beberapa country/layout specialists. Sebanyak 147 labeled records tidak memperoleh stable specialist route pada archived analysis.

Detailed specialists mencakup EU driving licences, Ukraine passport, HK mainland permit, Turkey ID, Czech ID, Chile ID, Spain ID, dan Portugal citizen card. Routing metadata dalam archived evidence merupakan pipeline-assisted diagnostics; bukan independent route-accuracy annotation.

## Grouping dan leakage

Historical identity groups diturunkan dari normalized labels. Groups tersebut tidak membuktikan jumlah orang unik. Banyak captures memiliki label yang sama sehingga random image split berisiko mempertemukan satu group pada train dan validation.

Supervised name-ranker validation memakai group-disjoint split. Peer consensus memakai known groups dan document-level calibration/validation; peer evidence dapat melewati batas split itu. [Evaluation](EVALUATION.md) menjelaskan batas klaim masing-masing protocol.

## Penyimpanan

Original images/labels dan notebook examples bersifat public sesuai keputusan publikasi pemilik proyek. Generated run files berada di `artifacts/runs/`; aggregate reports di `artifacts/reports/`. `original_project/` adalah immutable evidence; jangan memodifikasinya untuk menjalankan eksperimen baru.
