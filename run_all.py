"""Запуск ноутбука и сохранение вычисленных результатов."""
from pathlib import Path
import os
import nbformat
from nbclient import NotebookClient

p = Path(__file__).resolve().parent
os.chdir(p)
f = p / 'HW1_Regression.ipynb'
n = nbformat.read(f, as_version=4)
try:
    NotebookClient(n, timeout=1800, kernel_name='python3', resources={'metadata': {'path': str(p)}}).execute()
finally:
    nbformat.write(n, f)
print('Готово: ноутбук с outputs, модель, метрики, README и EDA.')
