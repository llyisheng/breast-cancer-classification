@echo off
setlocal
python scripts\create_dataset.py
python src\train.py --student-name "待填写姓名"
python src\predict.py --input dataset\breast_cancer_wisconsin.csv --rows 5
endlocal
