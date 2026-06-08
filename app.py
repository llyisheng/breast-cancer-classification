from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "outputs" / "models" / "best_model.joblib"
DATA_PATH = PROJECT_ROOT / "dataset" / "breast_cancer_wisconsin.csv"


class BreastCancerApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("乳腺癌良恶性分类预测程序")
        self.geometry("1080x680")
        self.resizable(True, True)

        if not MODEL_PATH.exists():
            messagebox.showerror("缺少模型", "请先运行 python src/train.py 训练并保存模型。")
            self.destroy()
            return

        bundle = joblib.load(MODEL_PATH)
        self.model = bundle["model"]
        self.feature_names = bundle["feature_names"]
        self.inputs: dict[str, tk.StringVar] = {}
        self.sample_data = self.load_sample_data()
        self.build_ui()
        self.fill_from_sample(0)

    def load_sample_data(self) -> pd.DataFrame:
        if DATA_PATH.exists():
            return pd.read_csv(DATA_PATH)
        return pd.DataFrame(columns=self.feature_names)

    def build_ui(self) -> None:
        header = ttk.Frame(self, padding=12)
        header.pack(fill="x")
        ttk.Label(header, text="乳腺癌良恶性分类预测", font=("Microsoft YaHei", 18, "bold")).pack(side="left")
        ttk.Button(header, text="加载CSV样本", command=self.open_csv).pack(side="right", padx=4)
        ttk.Button(header, text="预测", command=self.predict).pack(side="right", padx=4)

        body = ttk.Frame(self, padding=(12, 0, 12, 12))
        body.pack(fill="both", expand=True)

        left = ttk.Frame(body)
        left.pack(side="left", fill="both", expand=True)
        right = ttk.Frame(body, width=300)
        right.pack(side="right", fill="y", padx=(12, 0))

        canvas = tk.Canvas(left, highlightthickness=0)
        scrollbar = ttk.Scrollbar(left, orient="vertical", command=canvas.yview)
        form = ttk.Frame(canvas)
        form.bind("<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=form, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        for index, feature in enumerate(self.feature_names):
            row = index // 3
            col = (index % 3) * 2
            ttk.Label(form, text=feature).grid(row=row, column=col, sticky="w", padx=6, pady=5)
            var = tk.StringVar()
            self.inputs[feature] = var
            ttk.Entry(form, textvariable=var, width=16).grid(row=row, column=col + 1, padx=6, pady=5)

        ttk.Label(right, text="样本行号").pack(anchor="w", pady=(0, 4))
        self.row_index = tk.IntVar(value=0)
        max_row = max(0, len(self.sample_data) - 1)
        self.row_spinbox = ttk.Spinbox(
            right, from_=0, to=max_row, textvariable=self.row_index, width=10, command=self.fill_selected_row
        )
        self.row_spinbox.pack(anchor="w")
        ttk.Button(right, text="填入该行", command=self.fill_selected_row).pack(anchor="w", pady=8)

        ttk.Separator(right).pack(fill="x", pady=12)
        self.result_var = tk.StringVar(value="等待预测")
        ttk.Label(right, textvariable=self.result_var, font=("Microsoft YaHei", 14, "bold"), wraplength=260).pack(
            anchor="w", pady=8
        )
        ttk.Label(right, text="说明：模型输出“恶性概率”，概率越高越倾向恶性。").pack(anchor="w", pady=8)

    def open_csv(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("CSV 文件", "*.csv"), ("所有文件", "*.*")])
        if not path:
            return
        self.sample_data = pd.read_csv(path)
        self.row_spinbox.configure(to=max(0, len(self.sample_data) - 1))
        self.fill_from_sample(0)

    def fill_selected_row(self) -> None:
        self.fill_from_sample(int(self.row_index.get()))

    def fill_from_sample(self, index: int) -> None:
        if self.sample_data.empty:
            return
        row = self.sample_data.iloc[index]
        for feature in self.feature_names:
            if feature in row:
                self.inputs[feature].set(str(row[feature]))

    def predict(self) -> None:
        try:
            values = {feature: float(var.get()) for feature, var in self.inputs.items()}
        except ValueError:
            messagebox.showerror("输入错误", "所有特征都必须填写为数字。")
            return

        X = pd.DataFrame([values], columns=self.feature_names)
        probability = float(self.model.predict_proba(X)[0, 1])
        prediction = "恶性" if probability >= 0.5 else "良性"
        self.result_var.set(f"预测结果：{prediction}\n恶性概率：{probability:.2%}")


if __name__ == "__main__":
    app = BreastCancerApp()
    app.mainloop()
