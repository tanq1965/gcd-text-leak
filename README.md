# Nguồn lợi ích của text trong TextGCD: mô tả thuộc tính hay tên lớp?

Đồ án tổng hợp môn Trí tuệ nhân tạo (HCMUT), chủ đề Generalized Category Discovery (GCD). Phân tích, **không huấn luyện mạng**: nhánh text của TextGCD giúp được bao nhiêu, và lợi ích đó đến từ **mô tả thuộc tính** hay từ việc **lexicon chứa sẵn tên lớp**.

Cách làm: dùng CLIP ViT-B/16 đóng băng cho ảnh và text, phân cụm bằng semi-supervised k-means của GCD, chấm ACC All/Old/New theo `v2` của SimGCD. Text lấy từ RTG của TextGCD trên ba lexicon: **B** (gốc), **C** (bỏ tên lớp New), **D** (bỏ tag, bỏ tiền tố tên ở thuộc tính). Ba bộ dữ liệu: CUB-200-2011 (`cub`), Stanford Cars (`scars`), FGVC-Aircraft (`aircraft`).

Bốn câu hỏi nghiên cứu:

- **RQ1 – Có sẵn và truy xuất đúng:** lexicon chứa bao nhiêu tên lớp của tập đánh giá, và RTG truy xuất đúng tên lớp của ảnh bao nhiêu lần (tách Old/New)?
- **RQ2 – Vai trò của tên lớp:** bỏ tên lớp New khỏi lexicon thì lợi ích của text còn lại bao nhiêu?
- **RQ3 – Vai trò của mô tả:** phần mô tả thuộc tính, đã bỏ hết tên, có bổ sung gì cho ảnh không?
- **RQ4 – Nghịch lý Aircraft:** vì sao text đứng riêng kém hơn và ít phụ thuộc tên lớp New trên Aircraft, dù lexicon có đủ 100% tên lớp, và những yếu tố nào đi kèm hiện tượng này?

Thành viên nhóm: Ngô Quang Tân (2313052), Đinh Gia Cát (2410366), Trần Thị Hương Giang (2410845), Trần Anh Kiệt (2411801).

## 1. Cấu trúc thư mục

| Thư mục | Nội dung |
|---|---|
| `src/` | Code của nhóm: `export_splits.py`, `extract_img_feats.py`, `rtg.py`, `encode_text.py`, `eval.py`, `tp_env.py` |
| `scripts/` | Script chạy hàng loạt, kiểm tra, tổng hợp, hình (xem mục 4) |
| `tests/` | pytest |
| `notebooks/` | Notebook chạy trên Kaggle: `kaggle_n1_splits`, `kaggle_n2_rtg`, `kaggle_n4_extract`, `kaggle_n5_eval`, `kaggle_n7_eval` |
| `third_party/` | Code tái sử dụng từ SimGCD, GCD, TextGCD, nguồn và commit ở [third_party/SOURCES.md](third_party/SOURCES.md) |
| `splits/` | `{ds}.csv` (split của train không nhãn + có nhãn) và `{ds}_classmap.csv` |
| `names/` | `{ds}.csv`: tên lớp (cho N3) |
| `lexicon/` | `{ds}/{C,D}/`: lexicon C và D (`tags.csv`, `attributes.csv`, `removed.csv`, `modified.csv`) |
| `coverage/` | Báo cáo độ phủ tên lớp trong lexicon (N3) |
| `rtg/` | Đầu ra RTG `{ds}_{B,C,D}.pkl`, **không commit** (gitignore) |
| `feats/` | Đặc trưng `.npy`, **không commit** (gitignore) |
| `results/` | Kết quả `{ds}_{variant}_s{seed}.json` và bảng tổng hợp |
| `retrieval/` | Kết quả N8 (truy xuất tên lớp) |
| `errors/` | Kết quả N9 (bốn loại lỗi) |
| `figures/` | Hình chương Thực nghiệm |
| `docs/` | [docs/data_formats.md](docs/data_formats.md) (định dạng file, quyết định kỹ thuật), [docs/n3_lexicon.md](docs/n3_lexicon.md) (lexicon C/D) |

## 2. Môi trường

- Phiên bản gói dưới đây là môi trường dùng để chạy các bước cục bộ (bước 2, 3, 8, 9, 11, 12 và pytest): Python **3.13.0**, `Windows-11-10.0.26200-SP0`.

  | Gói | Phiên bản | Gói | Phiên bản |
  |---|---|---|---|
  | torch | 2.11.0+cu130 | scikit-learn | 1.6.1 |
  | torchvision | 0.26.0+cu130 | regex | 2024.11.6 |
  | numpy | 2.1.3 | tqdm | 4.67.1 |
  | pandas | 2.3.0 | pytest | 9.0.2 |
  | Pillow | 11.0.0 | matplotlib | 3.9.2 |
  | scipy | 1.15.3 | `open_clip_torch`, `ftfy` | không có trong môi trường cục bộ; cần cho bước 4, 5, 6 |

- RTG (bước 4) và lưới đánh giá (bước 7) được tạo trên Kaggle. Phiên bản trên Kaggle: Python 3.13.16, torch 2.11.0+cu130 (CUDA 13.0), open_clip_torch 4.2.2, numpy 2.1.3, scipy 1.16.3, scikit-learn 1.6.1, pandas 2.3.3.
- Cài đặt: `pip install -r requirements.txt` (không ghim phiên bản).
- Cần GPU/Kaggle: bước 1 (cần ảnh gốc), 4 (RTG, CLIP ViT-H-14 laion2B tải từ HuggingFace, dùng `--fp16`), 5, 6, 7. Các bước còn lại chạy được trên CPU.
- Chạy mọi lệnh từ gốc repo. Trên Windows nên thêm `python -X utf8`.

## 3. Dữ liệu và split

Ba bộ dữ liệu lấy từ Kaggle (đường dẫn trong notebook có dạng `/kaggle/input/datasets/<người_đăng>/<tên_bộ>/...`):

- CUB-200-2011: `wenewone/cub2002011`
- FGVC-Aircraft: `seryouxblaster764/fgvc-aircraft`
- Stanford Cars: `rickyyyyyyy/torchvision-stanford-cars` (cần dựng thư mục `cars/stanford_cars` bằng symlink từng phần, xem ô "Root dữ liệu" của `notebooks/kaggle_n1_splits.ipynb`)

Split (SSB, `prop_train_labels=0.5`, seed 0) và `classmap` đã có sẵn trong `splits/`, nên **không cần chạy lại bước 1** nếu chỉ muốn lặp lại phân tích. Số dòng: CUB 5.994, Cars 8.144, Aircraft 6.667. Định dạng cột và quy ước `image_id` ở [docs/data_formats.md](docs/data_formats.md). Tên lớp ở `names/`.

Đầu vào ngoài repo:

| Cần | Lấy ở đâu |
|---|---|
| Ảnh gốc ba bộ dữ liệu | Kaggle (trên) |
| `cars_meta.mat` (tạo lại tên lớp Cars) | Trong `devkit/` của bộ Stanford Cars ở Kaggle |
| Đặc trưng ảnh `feats_n4.zip` (`{ds}_img.npy` + `{ds}_img_ids.npy`) | [Google Drive của nhóm](https://drive.google.com/drive/folders/18r3H1A5sbagaSDj7cIBge9PCeKhuWjwA?usp=sharing); giải nén vào `feats/` (hoặc chạy lại bước 5) |
| `rtg/{ds}_{B,C,D}.pkl` (do bước 4 sinh ra) | Link: [Google Drive của nhóm](https://drive.google.com/drive/folders/18r3H1A5sbagaSDj7cIBge9PCeKhuWjwA?usp=sharing); md5 ở mục 8 |

## 4. Chạy lại theo thứ tự

Xem nhanh kết quả ở [results/summary_n7.md](results/summary_n7.md) và các hình ở [figures/](figures/).

Ba mức tái lập:

- **Mức 1 (chỉ repo, CPU):** bước 2, 3, 8, 9, 11, 12. Bước 9: V1–V4 chạy với dữ liệu trong repo; V5 chỉ kiểm các file id có trong `feats/`. Bước 11: lõi N9 chỉ cần `results/*.json`.
- **Mức 2 (cần tải `rtg/*.pkl` từ Drive; bước 6 và 7 cần GPU):** bước 6 (cần `rtg/*.pkl`), bước 7 (cần `feats/*_img.npy` từ `feats_n4.zip` và `feats/*_txt_*.npy` do bước 6 sinh ra), bước 10 (cần `rtg/*.pkl`, chạy được trên CPU). Phần liên kết N9 với N8 (`errors/n9_n8_link.csv`) cần `retrieval/{ds}_{B,C}_per_image.csv` do bước 10 sinh ra.
- **Mức 3 (từ ảnh gốc, cần Kaggle GPU):** bước 1, 4, 5.

| # | Task | Bước | Lệnh | Đầu vào | Đầu ra | Yêu cầu | Bằng chứng trong repo / nơi lấy |
|---|---|---|---|---|---|---|---|
| 1 | N1 | Xuất split | `python -m src.export_splits --dataset {ds} --data-root <root>` | ảnh gốc | `splits/{ds}.csv`, `splits/{ds}_classmap.csv` | GPU/Kaggle (`notebooks/kaggle_n1_splits.ipynb`) | `splits/*.csv` trong repo |
| 2 | N3 | Tên lớp | `python scripts/prepare_n3_names.py [--cars-meta <cars_meta.mat>]` | `splits/`, `cars_meta.mat` | `names/{ds}.csv` | CPU | `names/*.csv` trong repo |
| 3 | N3 | Lexicon C/D + coverage | xem dưới bảng | `names/`, lexicon gốc ở `third_party/textgcd/Lexicon/` | `lexicon/{ds}/{C,D}/`, `coverage/{ds}*.csv|json` | CPU | `lexicon/`, `coverage/` trong repo |
| 4 | N2 (B), N6 (C, D) | RTG B/C/D | `python -m src.rtg --dataset {ds} --version {B,C,D} --data-root <root> --cache-dir <dir> --fp16` | ảnh gốc, `splits/`, lexicon | `rtg/{ds}_{ver}.pkl` + `.json` | GPU/Kaggle (`notebooks/kaggle_n2_rtg.ipynb`) | `retrieval/n8_summary.md`: dòng "khớp hash lexicon". Link/md5 `.pkl`: mục 8 |
| 5 | N4 | Đặc trưng ảnh | `python -m src.extract_img_feats --dataset {ds} --split_csv splits/{ds}.csv --data-root <root> --output_dir feats --batch_size 64` | ảnh gốc, `splits/` | `feats/{ds}_img.npy`, `feats/{ds}_img_ids.npy` | GPU/Kaggle (`notebooks/kaggle_n4_extract.ipynb`) | `feats_n4.zip` trên Google Drive của nhóm (mục 3) |
| 6 | N5 (B), N7 (C, D); code `src/encode_text.py` | Đặc trưng text | `python -m src.encode_text --dataset {ds} --split_csv splits/{ds}.csv --rtg_pkl rtg/{ds}_{ver}.pkl --output_npy feats/{ds}_txt_{ver}.npy --batch_size 128` | `rtg/*.pkl` | `feats/{ds}_txt_{ver}.npy` (+ `_ids.npy`) | GPU/Kaggle (ô "Mã hoá text" của `notebooks/kaggle_n5_eval.ipynb` cho B, `notebooks/kaggle_n7_eval.ipynb` cho C, D) | Không đăng; sinh lại từ rtg/*.pkl (mục 8) |
| 7 | N5, N7 | Lưới đánh giá | `python -m src.eval --dataset {ds} --variant <tên> --feats <ảnh.npy> [--feats2 <text.npy> --alpha <α>] --seed <0..4> --device cuda` | `splits/`, `feats/` | `results/{ds}_{variant}_s{seed}.json` | GPU/Kaggle (`notebooks/kaggle_n5_eval.ipynb`: A, B, A+B, độ nhạy α của B; `notebooks/kaggle_n7_eval.ipynb`: C, D, A+C, A+D, độ nhạy α của C, D) | 195 file `results/*.json` trong repo |
| 8 | N5, N7 | Tổng hợp | `python -m scripts.summarize_results --out_csv results/summary_n7.csv --out_md results/summary_n7.md --detailed_csv results/detailed_seeds_n7.csv` | `results/*.json` | `results/summary_n7.{csv,md}`, `results/detailed_seeds_n7.csv` | CPU | `results/summary_n7.*`, `results/detailed_seeds_n7.csv` trong repo |
| 9 | N5 | Kiểm lưới | `python -m scripts.verify_results --summary_csv results/summary_n7.csv --feats_dir feats` | `results/`, `splits/`, `feats/` | in ra console, exit code | CPU | Kết quả kỳ vọng ở mục 6 |
| 10 | N8 | Truy xuất tên lớp | `python scripts/n8_retrieval.py [--versions B C D]` | `rtg/{ds}_{B,C}.pkl`, `names/`, `splits/`, `coverage/` | `retrieval/n8_summary.{csv,md}`, `retrieval/n8_prefix_hits.csv`, `retrieval/{ds}_{ver}_per_image.csv` | CPU | `retrieval/n8_summary.{csv,md}`, `retrieval/n8_prefix_hits.csv` trong repo; `*_per_image.csv` không trong repo |
| 11 | N9 | Bốn loại lỗi | `python scripts/n9_errors.py [--variants A B C A+B A+C A+D]` | `results/*.json`; tuỳ chọn `retrieval/{ds}_{B,C}_per_image.csv` | `errors/n9_errors{,_seeds}.csv`, `errors/n9_errors.md`, `errors/n9_n8_link.csv`, `figures/n9_errors.png` | CPU | `errors/*`, `figures/n9_errors.png` trong repo |
| 12 | N10 | Hình chương Thực nghiệm | `python -X utf8 -m scripts.make_figures` (rồi `--check`) | `results/summary_n7.csv`, `results/detailed_seeds_n7.csv` | `figures/f1_main_{new,all,old}`, `figures/f2_alpha_{new,all}` (`.png` 300 dpi và `.pdf`) | CPU | `figures/f1_*`, `figures/f2_*` trong repo |

Bước 3 (chạy ba dataset với `--d-strip-all`; chi tiết quy tắc ở [docs/n3_lexicon.md](docs/n3_lexicon.md)):

```powershell
python .\scripts\n3_lexicon_alias.py --ds cub --names names\cub.csv --tags third_party\textgcd\Lexicon\Lexicon_tags.csv --attrs third_party\textgcd\Lexicon\Lexicon_attributes.csv --d-strip-all --out .
python .\scripts\n3_lexicon_alias.py --ds aircraft --names names\aircraft.csv --tags third_party\textgcd\Lexicon\Lexicon_tags.csv --attrs third_party\textgcd\Lexicon\Lexicon_attributes.csv --d-strip-all --out .
python .\scripts\n3_lexicon_alias.py --ds scars --names names\scars.csv --tags third_party\textgcd\Lexicon\Lexicon_tags.csv --attrs third_party\textgcd\Lexicon\Lexicon_attributes.csv --d-strip-all --out .
python .\scripts\review_unmatched.py        # tuỳ chọn: rà soát tay các lớp chưa khớp
python .\scripts\prepush_n3_check.py        # tuỳ chọn: kiểm cấu trúc trước khi đẩy N3 (chỉ đọc)
```

Trên bash/Linux: đổi `\` thành `/` và bỏ `.\` ở đầu đường dẫn.

Tên biến thể cho bước 7 (đúng như trong `results/`):

- `A`, `B`, `C`, `D`: chỉ ảnh hoặc chỉ text bản tương ứng.
- `A+B`, `A+C`, `A+D`: ghép với α = 0.5 (`F = [√(1−α)·F_I, √α·F_T]`).
- `A+B_a0.25`, `A+B_a0.75` (tương tự cho C, D): độ nhạy α.
- Lưới đầy đủ: 13 biến thể × 3 dataset × 5 seed (0–4) = 195 file.

## 5. File → bước sinh ra → nằm ở đâu

| File | Bước | Vị trí | Trong repo |
|---|---|---|---|
| `{ds}.csv`, `{ds}_classmap.csv` | 1 | `splits/` | có |
| `{ds}.csv` (tên lớp) | 2 | `names/` | có |
| `lexicon/{ds}/{C,D}/{tags,attributes,removed,modified}.csv` | 3 | `lexicon/` | có |
| `{ds}.csv`, `{ds}_summary.csv`, `{ds}_audit.json` | 3 | `coverage/` | có |
| `{ds}_unmatched_candidates.csv` | 3 (`review_unmatched.py`) | `coverage/` | có |
| `cub_unmatched_review.txt` | ghi chú review thủ công ([docs/n3_lexicon.md](docs/n3_lexicon.md)) | `coverage/` | có |
| `{ds}_{B,C,D}.pkl`, `{ds}_{B,C,D}.json` | 4 | `rtg/` | **không** (gitignore) |
| `{ds}_img.npy`, `{ds}_img_ids.npy` | 5 | `feats/` | **không** (gitignore); link Drive ở mục 3 |
| `{ds}_txt_{B,C,D}.npy`, `{ds}_txt_{B,C,D}_ids.npy` | 6 | `feats/` | **không** (gitignore) |
| `{ds}_{variant}_s{seed}.json` (195 file) | 7 | `results/` | có |
| `summary_n7.{csv,md}`, `detailed_seeds_n7.csv` | 8 | `results/` | có (bảng đủ 13 biến thể) |
| `summary_n5.{csv,md}`, `detailed_seeds_n5.csv` | 8, lúc chỉ có lưới N5 | `results/` | có (bản cũ, chỉ A, B, A+B, độ nhạy α của B) |
| `n8_summary.{csv,md}`, `n8_prefix_hits.csv` | 10 | `retrieval/` | có |
| `{ds}_{ver}_per_image.csv` | 10 | `retrieval/` | **không có trong repo**; do bước 10 sinh ra |
| `n9_errors.csv`, `n9_errors_seeds.csv`, `n9_errors.md`, `n9_n8_link.csv` | 11 | `errors/` | có |
| `n9_errors.png` | 11 | `figures/` | có |
| `f1_main_{new,all,old}.{png,pdf}`, `f2_alpha_{new,all}.{png,pdf}` | 12 | `figures/` | có |

## 6. Kiểm tra kết quả

Chạy từ gốc repo. Kết quả kỳ vọng:

| Lệnh | Kết quả kỳ vọng |
|---|---|
| `python -m pytest -q` | **151 passed** |
| `python -m scripts.verify_results --summary_csv results/summary_n7.csv --feats_dir feats` | exit 0, **TỔNG: ĐẠT**. V1 (195 file), V2 (195), V3 (195), V4 (39 nhóm) ĐẠT. V5 kiểm file id của đặc trưng (`{ds}_img_ids.npy` và `{ds}_txt_B_ids.npy`): dtype chuỗi `<U` và bằng cột `image_id` của `splits/{ds}.csv` theo đúng thứ tự; chỉ kiểm các file có trong `feats/`, file thiếu chỉ là cảnh báo, không làm FAIL. Khi `feats/` chỉ có đặc trưng ảnh: V5 ĐẠT trên 3 file `{ds}_img_ids.npy`, 3 file `{ds}_txt_B_ids.npy` không được kiểm. Cảnh báo V3: lưới dùng 2 commit (xem Lưu ý 4) |
| `python -m scripts.verify_results` (mặc định, đọc `results/summary_n5.csv`) | exit 1, V4 **KHÔNG ĐẠT** (24 nhóm có trong `results/` nhưng không có trong `summary_n5.csv`); V1, V2, V3, V5 như trên. Đây là hệ quả của việc mặc định vẫn trỏ tới bảng N5, không phải lỗi dữ liệu |
| `python -X utf8 -m scripts.make_figures --check` | **ĐẠT**: giá trị vẽ so với `summary_n7.csv` chênh lệch tối đa 0.0 tuyệt đối; tính lại từ `detailed_seeds_n7.csv` chênh ≤ 1e-9 |

Dùng lệnh có `--summary_csv results/summary_n7.csv` để có kết quả ĐẠT.

## 7. Lưu ý và giới hạn khi chạy lại

1. **Khoá chung là `image_id`** (tên file ảnh, cũng là khoá của RTG); ma trận được sắp lại theo thứ tự `splits/{ds}.csv`, lệch tập `image_id` thì báo lỗi. Chi tiết: [docs/data_formats.md](docs/data_formats.md).
2. **Cache embedding lexicon của RTG đặt riêng cho từng lexicon**, khoá theo sha256 của file lexicon và tên model; không dùng chung cache giữa B, C, D. Mặc định `--cache-dir` là `rtg/cache`; notebook N2 đặt cache ở một thư mục riêng trong `/kaggle/working/` và chỉ nén `.pkl` + `.json`.
3. **Tên file kết quả** `results/{ds}_{variant}_s{seed}.json`; `verify_results` suy `alpha` từ tên biến thể (`A+X` → 0.5, `A+X_a<α>` → α) và đòi đủ seed 0–4.
4. **Commit trong `config`**: 195 file dùng 2 commit, `f757cdc` (75 file: A, B, A+B, độ nhạy α của B) và `6a512ec` (120 file: C, D, A+C, A+D và độ nhạy α), cùng nằm trong lịch sử `main`. `src/eval.py` không đổi giữa hai commit; thay đổi còn lại là thêm file (kể cả `src/rtg.py`) và mở rộng thứ tự bảng ở `scripts/summarize_results.py`.
5. **ACC `v2`** tính theo mẫu, chỉ trên các hàng `is_labeled=0`, một phép Hungarian duy nhất cho All/Old/New; tổng hợp theo seed bằng trung bình ×100 và độ lệch chuẩn mẫu `ddof=1`. Có thể xảy ra nhiều nghiệm Hungarian tối ưu làm lệch Old/New giữa hai cách cài đặt; `verify_results` có cảnh báo riêng cho trường hợp này, và với lưới hiện tại cảnh báo đó không xuất hiện. Chi tiết: [docs/data_formats.md](docs/data_formats.md).
6. **Chạy lại bước 8 trên Windows** cho file khác bản đã commit ở xuống dòng (CRLF thay vì LF) và dấu `\` thay vì `/` trong cột `path` của `detailed_seeds_n7.csv`; nội dung giống hệt.
7. **Notebook** có hằng số `BRANCH` trỏ tới nhánh feature (`n1-splits-eval`, `feat/n2-rtg`, `feat/n4-extract-features`, `feat/n5-eval-grid`, `feat/n7-eval-cd`); đổi sang nhánh phù hợp (ví dụ `main`) trước khi chạy. Notebook N2 còn lấy lexicon C/D từ `feat/n3-lexicon` (`LEXICON_BRANCH`). Notebook clone repo công khai `tanq1965/gcd-text-leak` trên GitHub.
8. N9 liên kết với N8 (`errors/n9_n8_link.csv`) chỉ chạy được khi đã có `retrieval/{ds}_{B,C}_per_image.csv` (sinh ở bước 10, cần `rtg/*.pkl`).
9. `third_party/simgcd` và `third_party/textgcd` không được đưa vào `sys.path` cùng lúc (trùng tên module `data`, `config`); `src/tp_env.py` xử lý việc này.
10. Đặc trưng text mã hóa lại ở bước 6 (GPU, fp16) có thể lệch nhẹ về số học so với bản nhóm dùng; ACC tính lại có thể chênh rất nhỏ so với `results/`.

## 8. File lớn (không commit)

- `feats_n4.zip` (đặc trưng ảnh, N4): [Google Drive của nhóm](https://drive.google.com/drive/folders/18r3H1A5sbagaSDj7cIBge9PCeKhuWjwA?usp=sharing).
- `rtg/{ds}_{B,C,D}.pkl`: [Google Drive của nhóm](https://drive.google.com/drive/folders/18r3H1A5sbagaSDj7cIBge9PCeKhuWjwA?usp=sharing), file `rtg_out_final.zip` (9 file `.pkl` + 9 file `.json`); giải nén vào `rtg/`. md5 từng file `.pkl` (kiểm bằng `cd rtg && md5sum *.pkl`):

  | File | md5 | File | md5 |
  |---|---|---|---|
  | `aircraft_B.pkl` | `ff320377b21f3394f5db3c9410376460` | `cub_D.pkl` | `8e83493a567fcdf383d59076ede3e534` |
  | `aircraft_C.pkl` | `45b78fd8f6e5bb509d8617932594b2b2` | `scars_B.pkl` | `f0bb0d7ff6f7db778895f9da954961ad` |
  | `aircraft_D.pkl` | `588fdc31e93e06fedd60db12ab741153` | `scars_C.pkl` | `d53895afdf416a552a650cf5314ebe05` |
  | `cub_B.pkl` | `8eb531a7162aff2e1364d3fe7de955c4` | `scars_D.pkl` | `5fd34494ef4b6c4e9554217eaa03bf4d` |
  | `cub_C.pkl` | `145da259782d2b72bd449b42d73b1a2a` | | |
- `feats/{ds}_txt_{B,C,D}.npy`: không đăng; sinh lại từ `rtg/*.pkl` bằng bước 6 (cần GPU/Kaggle).
