<#
  run_bp_training.ps1 — setup + addestramento pipeline BP (bp_ppg) sull'OMEN.

  Fa tutto quello che fa colab_train_bp.ipynb, ma da terminale locale:
    1. sceglie il Python giusto (3.10/3.11: TF <2.16 NON ha wheel per 3.12)
    2. crea un venv dedicato in bp_ppg\.venv e installa requirements.txt
    3. stampa versione TF e se la GPU e' visibile (su Windows nativo con TF <2.16
       la RTX 5060 NON viene usata: si addestra su CPU)
    4. preprocessing -> train PELF (+ MSE nel run vero) -> evaluate -> export TFLite

  Esempi:
    # smoke test (verifica che la catena giri: 8 pazienti, 2 epoche)
    .\run_bp_training.ps1

    # run vero MIMIC-III (150 pazienti, 50 epoche) + export in app/assets
    .\run_bp_training.ps1 -Mode full -CopyToAssets

    # run vero fedele al paper (De Palma: no degrade, batch 256, fino a 500 epoche)
    .\run_bp_training.ps1 -Mode full -PaperMode -AbpLowpass

    # offline dai file UCI Part_*.mat (niente Internet)
    .\run_bp_training.ps1 -Mode full -Source uci -DataDir "C:\...\ppg_data"

    # riusa il venv gia' creato (salta install)
    .\run_bp_training.ps1 -Mode full -SkipSetup
#>
param(
  [ValidateSet('smoke','full')][string]$Mode = 'smoke',
  [ValidateSet('mimic3','uci')][string]$Source = 'mimic3',
  [string]$DataDir = '',                                  # cartella Part_*.mat (solo -Source uci)
  [ValidateSet('A1','A2','A3','A4')][string]$Dataset = 'A1',
  [int]$Epochs = 0,                                       # 0 = default per Mode/PaperMode
  [int]$NSubjects = 0,                                    # 0 = default per Mode
  [int]$MaxMin = 0,                                       # 0 = default per Mode
  [switch]$PaperMode,
  [switch]$AbpLowpass,
  [switch]$SkipSetup,                                     # salta creazione venv + pip install
  [switch]$CopyToAssets                                   # copia il tflite in app\src\main\assets
)

$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

function Assert-Ok($desc) {
  if ($LASTEXITCODE -ne 0) { throw "Passo fallito: $desc (exit code $LASTEXITCODE)" }
}

# --- 1. Trova un Python compatibile con TF <2.16 (3.10 o 3.11; NON 3.12) ---
function Find-PyVersion {
  if (-not (Get-Command py -ErrorAction SilentlyContinue)) { return $null }
  foreach ($v in @('3.11','3.10')) {
    & py "-$v" -c "print(1)" 1>$null 2>$null
    if ($LASTEXITCODE -eq 0) { return "-$v" }
  }
  return $null
}

$venv  = Join-Path $PSScriptRoot '.venv'
$pyexe = Join-Path $venv 'Scripts\python.exe'

if (-not $SkipSetup) {
  if (-not (Test-Path $pyexe)) {
    $pv = Find-PyVersion
    if (-not $pv) {
      throw "Nessun Python 3.10/3.11 trovato via 'py'. TF (>=2.13,<2.16) non ha wheel per 3.12: installa Python 3.10 o 3.11 (python.org), poi rilancia."
    }
    Write-Host "Creo il venv con Python $pv ..." -ForegroundColor Cyan
    & py $pv -m venv $venv
    Assert-Ok "creazione venv"
  }
  Write-Host "Installo le dipendenze (tensorflow, numpy, scipy, h5py, wfdb) ..." -ForegroundColor Cyan
  & $pyexe -m pip install --upgrade pip
  Assert-Ok "upgrade pip"
  & $pyexe -m pip install -r (Join-Path $PSScriptRoot 'requirements.txt')
  Assert-Ok "pip install requirements"
}
if (-not (Test-Path $pyexe)) { throw "venv assente: rilancia SENZA -SkipSetup per crearlo." }

# --- 2. Diagnostica ambiente: versione TF e GPU visibile ---
Write-Host "`n===== Ambiente TensorFlow =====" -ForegroundColor Cyan
& $pyexe -c "import tensorflow as tf; g=tf.config.list_physical_devices('GPU'); print('TensorFlow', tf.__version__); print('GPU visibili:', g if g else 'NESSUNA -> addestramento su CPU (normale su Windows nativo con TF <2.16; per usare la RTX 5060 serve WSL2 + TF recente)')"
Assert-Ok "import tensorflow"

# --- 3. Default in base alla modalita' ---
if ($Mode -eq 'smoke') {
  if ($Epochs    -eq 0) { $Epochs    = 2 }
  if ($NSubjects -eq 0) { $NSubjects = 8 }
  if ($MaxMin    -eq 0) { $MaxMin    = 5 }
} else {
  if ($Epochs    -eq 0) { $Epochs    = if ($PaperMode) { 500 } else { 50 } }
  if ($NSubjects -eq 0) { $NSubjects = 150 }
  if ($MaxMin    -eq 0) { $MaxMin    = 20 }
}

Write-Host "`nConfig: Mode=$Mode Source=$Source Dataset=$Dataset Epochs=$Epochs NSubjects=$NSubjects MaxMin=$MaxMin PaperMode=$PaperMode AbpLowpass=$AbpLowpass" -ForegroundColor Yellow

# --- 4. Pre-processing ---
$pre = @('preprocessing.py')
if ($Source -eq 'mimic3') {
  $pre += @('--source','mimic3','--n-subjects',"$NSubjects",'--max-min',"$MaxMin")
} else {
  if (-not $DataDir) { throw "Con -Source uci serve -DataDir (cartella coi Part_*.mat)." }
  if (-not (Test-Path $DataDir)) { throw "Cartella dati UCI non trovata: $DataDir" }
  $pre += @('--source','uci','--data-dir',$DataDir)
}
$pre += @('--out-dir','data','--dataset',$Dataset)
if ($PaperMode)  { $pre += '--paper-mode' }
if ($AbpLowpass) { $pre += '--abp-lowpass' }

Write-Host "`n===== Pre-processing =====" -ForegroundColor Cyan
& $pyexe @pre
Assert-Ok "preprocessing"

# --- 5. Training ---
$trainCommon = @('--data-dir','data','--dataset',$Dataset,'--epochs',"$Epochs")
if ($PaperMode) { $trainCommon += '--paper-mode' }

Write-Host "`n===== Training PELF =====" -ForegroundColor Cyan
& $pyexe train.py --loss pelf @trainCommon
Assert-Ok "train PELF"

if ($Mode -eq 'full') {
  Write-Host "`n===== Training MSE (baseline confronto) =====" -ForegroundColor Cyan
  & $pyexe train.py --loss mse @trainCommon
  Assert-Ok "train MSE"

  Write-Host "`n===== Valutazione PELF vs MSE =====" -ForegroundColor Cyan
  & $pyexe evaluate.py --data-dir data --models "checkpoints/unet_pelf_relu_$Dataset.keras" "checkpoints/unet_mse_relu_$Dataset.keras"
  Assert-Ok "evaluate"
}

# --- 6. Export TFLite ---
Write-Host "`n===== Export TFLite =====" -ForegroundColor Cyan
$exp = @('export_tflite.py','--model',"checkpoints/unet_pelf_relu_$Dataset.keras")
if ($CopyToAssets) { $exp += '--copy-to-assets' } else { $exp += @('--out','bp_model.tflite') }
& $pyexe @exp
Assert-Ok "export tflite"

Write-Host "`nFATTO. Modello: $PSScriptRoot\bp_model.tflite" -ForegroundColor Green
if ($CopyToAssets) { Write-Host "Copiato anche in app\src\main\assets\bp_model.tflite" -ForegroundColor Green }
if ($Mode -eq 'smoke') { Write-Host "Era uno smoke test: se e' andato liscio, rilancia con  -Mode full  (aggiungi -CopyToAssets)." -ForegroundColor Green }
