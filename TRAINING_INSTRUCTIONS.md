# SafarSetu — Training & Execution Instructions (Windows 11 PowerShell)

## Python & Workspace Paths
- Project root: `C:\Users\pujan\OneDrive\Documents\Desktop\New folder\safarsetu`
- Python executable: `C:\Python314\python.exe`
- Required environment variable in Windows PowerShell:
  ```powershell
  Set-Location "C:\Users\pujan\OneDrive\Documents\Desktop\New folder\safarsetu"
  $env:PYTHONHOME = "C:\Users\pujan\AppData\Local\Programs\Python\Python314"
  ```

## 1. Prepare Travel Fine-Tuning Dataset Splits
```powershell
& "C:\Python314\python.exe" ml/data/prepare_finetune_dataset.py --lang hi
```
Outputs verified deduplicated splits to `datasets/finetune/hi/{train,validation,test}.csv` and `stats.json`.

## 2. Dry-Run Compatibility Verification (No Weight Writes)
```powershell
& "C:\Python314\python.exe" ml/training/finetune.py --lang hi --arch bahdanau --dataset finetune --dry-run
```

## 3. Run Option A Fine-Tuning + Comparison Plots + Evaluation
```powershell
& "C:\Python314\python.exe" ml/training/finetune.py `
  --lang hi `
  --arch bahdanau `
  --dataset finetune `
  --lr 0.0007 `
  --batch-size 16 `
  --epochs 50 `
  --patience 10
```
Optional flags:
- `--preserve-vocab`: freeze base vocabularies instead of extending them with new travel tokens.
- `--output-dir <path>`: write to a custom checkpoint path (default is `ml/checkpoints/<lang>/<arch>_finetuned`).

## 4. Run SafarSetu Backend & Frontend
### Start Flask Backend (Terminal 1)
```powershell
Set-Location "C:\Users\pujan\OneDrive\Documents\Desktop\New folder\safarsetu"
$env:PYTHONHOME = "C:\Users\pujan\AppData\Local\Programs\Python\Python314"
$env:FLASK_ENV = "development"
$env:FLASK_USE_RELOADER = "false"
& "C:\Python314\python.exe" backend/app.py
```

### Start React + Vite Frontend (Terminal 2)
```powershell
Set-Location "C:\Users\pujan\OneDrive\Documents\Desktop\New folder\safarsetu\frontend"
npm run dev
```
Open `http://localhost:5173/` in your browser.

## 5. Run Verification Suites
```powershell
# Backend + ML unit & integration tests
Set-Location "C:\Users\pujan\OneDrive\Documents\Desktop\New folder\safarsetu"
$env:PYTHONHOME = "C:\Users\pujan\AppData\Local\Programs\Python\Python314"
& "C:\Python314\python.exe" -m pytest tests/ -v

# Frontend production TypeScript & Vite build
Set-Location "C:\Users\pujan\OneDrive\Documents\Desktop\New folder\safarsetu\frontend"
npm run build

# End-to-end Playwright browser suite (requires live backend + frontend)
Set-Location "C:\Users\pujan\OneDrive\Documents\Desktop\New folder\safarsetu"
$env:PYTHONHOME = "C:\Users\pujan\AppData\Local\Programs\Python\Python314"
& "C:\Python314\python.exe" tests/e2e_playwright.py
```
