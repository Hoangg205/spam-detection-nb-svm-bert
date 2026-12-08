# So sánh Naive Bayes, SVM và BERT trong phát hiện tin nhắn rác (Ham/Spam)

Mã nguồn và kết quả thực nghiệm đi kèm báo cáo tiểu luận học phần Nhập môn Học máy:
*So sánh hiệu năng giữa mô hình học máy truyền thống (Naive Bayes, SVM) và mô hình tiền huấn luyện (BERT) trong bài toán phân loại tin nhắn rác.*

## Bài toán và quy trình
Phân loại nhị phân tin nhắn SMS tiếng Anh: `ham` (hợp lệ) và `spam` (rác).

1. Đọc `data/SMSSpamCollection` (5.574 tin), loại 403 bản ghi trùng nội dung, còn 5.171 tin.
2. Chia phân tầng theo nhãn, `random_state=42`: huấn luyện 3.619, kiểm định 776, kiểm tra 776 (98 tin Spam).
3. Naive Bayes và SVM: làm sạch văn bản, TF-IDF (unigram + bigram, `min_df=2`, `sublinear_tf=True`; từ vựng học chỉ trên tập huấn luyện), siêu tham số chọn theo F1 của nhãn Spam trên tập kiểm định (NB: α=0,3; SVM tuyến tính: C=3).
4. BERT: tinh chỉnh `distilbert-base-uncased` trên văn bản gốc (4 epoch, lr 2e-5, lô 32, độ dài tối đa 128), chọn epoch theo F1 kiểm định, ba hạt giống 42, 43, 44.
5. Đánh giá một lần trên tập kiểm tra bằng Accuracy, Precision, Recall, F1 (nhãn dương: Spam).

## Cấu trúc thư mục
```
data/        SMSSpamCollection và readme gốc của bộ dữ liệu
src/         nb_svm_eval.py (chỉ số, thời gian, bộ nhớ của NB và SVM)
             measure_memory.py, e2e_time_and_overlap.py (đo thêm; xem ghi chú bên dưới)
notebooks/   BERT_Colab.ipynb (tinh chỉnh BERT trên Google Colab, cần GPU)
demo/        demo.html (chạy trong trình duyệt), demo.py (dòng lệnh), export.py (xuất mô hình), core.js, parity.js, model.json
results/     số liệu đo được (JSON) và nhật ký in ra từ Colab
figures/     hình dùng trong báo cáo
evidence/    ảnh chụp màn hình nhật ký chạy BERT trên Colab
```

## Cách chạy
Naive Bayes và SVM (chạy được trên CPU):
```bash
pip install -r requirements.txt
python src/nb_svm_eval.py            # dòng đầu phải in: 3619 776 776 98
```
BERT: mở `notebooks/BERT_Colab.ipynb` trên Google Colab, chọn GPU, tải `data/SMSSpamCollection` lên thư mục `content`, chạy lần lượt các ô. Hạt giống 43 và 44 được chạy bằng đoạn mã bổ sung (xem Phụ lục C và D của báo cáo).

Demo:
```bash
python demo/demo.py "Please CALL 08712402779 immediately as there is an urgent message waiting for you"
# hoặc mở demo/demo.html bằng trình duyệt (mô hình nhúng sẵn, không cần mạng)
cd demo && python export.py && node parity.js    # tái tạo model.json và kiểm tra JS khớp scikit-learn
```

## Kết quả trên tập kiểm tra (776 tin, 98 tin Spam)
| Mô hình | Accuracy | Precision (Spam) | Recall (Spam) | F1 (Spam) |
|---|---|---|---|---|
| Naive Bayes (TF-IDF) | 98,45% | 1,000 | 0,878 | 0,935 |
| SVM tuyến tính (TF-IDF) | 98,84% | 1,000 | 0,908 | 0,952 |
| DistilBERT (trung bình 3 hạt giống) | 99,27% ± 0,07 | 0,989 | 0,952 ± 0,006 | 0,971 ± 0,003 |

Chênh lệch giữa các mô hình chỉ ở mức vài tin nhắn trên một tập kiểm tra nhỏ và một cách chia dữ liệu, nên không đủ để kết luận mô hình nào vượt trội ổn định. Phân tích đầy đủ nằm trong báo cáo.

## Ghi chú về cách tái lập và giới hạn
- **Chỉ số của NB và SVM** tái lập được chính xác (đã kiểm tra trên môi trường sạch: ma trận nhầm lẫn `[[678,0],[12,86]]` và `[[678,0],[9,89]]`).
- **Thời gian và bộ nhớ** phụ thuộc máy chạy; các giá trị trong `results/` là số đo ở các môi trường được ghi trong báo cáo (Google Colab; lần chạy đầu của NB/SVM ở một môi trường khác), không bảo đảm tái lập.
- **BERT** cần GPU và có tính ngẫu nhiên; số liệu trong `results/bert_results.json` được ghi lại từ màn hình Colab (xem `evidence/`). Tệp mô hình đã tinh chỉnh không được đưa vào repo.
- Phiên bản đã dùng: Colab chạy Python 3.13.16, scikit-learn 1.6.1, numpy 2.4.6, pandas 2.2.3; BERT dùng torch 2.11.0+cu130, transformers 5.20.2.
- Bản demo chỉ dùng SVM và Naive Bayes, chỉ phân loại tin tiếng Anh và chưa được kiểm thử với người dùng.
- Hai tệp dữ liệu khác được khảo sát trong báo cáo (`spam.csv`, `spam_ham_dataset.csv`) **không** đưa vào repo vì nguồn gốc chưa được xác minh; thực nghiệm chính chỉ dùng `SMSSpamCollection`.

## Dữ liệu và ghi công
`data/SMSSpamCollection` là bộ SMS Spam Collection v.1 do Tiago A. Almeida và José María Gómez Hidalgo thu thập; bản quyền thuộc các tác giả, cung cấp miễn phí kèm điều khoản trong `data/readme_SMSSpamCollection.txt`. Theo yêu cầu của tệp đó, khi sử dụng xin trích dẫn:
Almeida, T.A., Gómez Hidalgo, J.M., Yamakami, A. *Contributions to the study of SMS Spam Filtering: New Collection and Results.* Proceedings of the 2011 ACM Symposium on Document Engineering (ACM DocEng'11), Mountain View, CA, USA, 2011.

## Giấy phép
Chưa chọn giấy phép cho mã nguồn. Hãy thêm tệp `LICENSE` phù hợp trước khi công khai repo (ví dụ MIT). Dữ liệu giữ theo điều khoản gốc nêu trên.
#� �s�p�a�m�-�d�e�t�e�c�t�i�o�n�-�n�b�-�s�v�m�-�b�e�r�t�
�
�
