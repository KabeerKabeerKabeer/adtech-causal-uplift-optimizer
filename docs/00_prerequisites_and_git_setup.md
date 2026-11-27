[🏠 README](../README.md) · [🧭 START_HERE](../START_HERE.md) · **M0 Prerequisites** · [Next: M1 Ingestion & Audit →](./01_criteo_ingestion_and_stratified_slice.md)

# Milestone 0 — Prerequisites, PowerShell 5.1 Rules, `uv` Sync & Git Setup

> **Milestone:** M0 — Environment, PowerShell 5.1, Toolchain & GitHub Bootstrap  
> **Depends On:** Windows 11 Pro · Windows PowerShell `5.1` · `Python 3.12.10` · `uv 0.12.13`  
> **Produces:** Installed `git`, `gh`, and VC++ Redistributable (`x64`), `.venv/`, verified UTF-8 no-BOM scaffolds, and initial `main` commit on `github.com/kabeerkabeerkabeer`  
> **Peak RAM Budget:** `< 0.3 GB` (package resolution & CLI setup only)

---

## 1. Target Workstation Inventory

| Tool / Component | Baseline Status | Role in This Project |
| :--- | :--- | :--- |
| **Windows 11 Pro & PowerShell `5.1`** | Preinstalled (`pwsh` absent) | Host OS and primary shell |
| **`Python 3.12.10` & `uv 0.12.13`** | Preinstalled | Virtual environment & deterministic dependency runner |
| **`winget` & `curl.exe`** | Preinstalled | Windows package installer & native HTTPS client |
| **`Git.Git`** | **Missing — Install in Section 3** | Version control & GitHub push workflow |
| **`GitHub.cli` (`gh`)** | **Missing — Install in Section 3** | GitHub OAuth & repository creation |
| **`Microsoft.VCRedist.2015+.x64`** | **Missing — Install in Section 3** | Provides `vcomp140.dll` & `msvcp140.dll` required by `lightgbm`'s `lib_lightgbm.dll` |

---

## 2. Mandatory Windows PowerShell 5.1 Rules (Read Before Running Commands)

Windows PowerShell `5.1` has four strict behaviors that break Linux/macOS tutorials if ignored:

1. **No `&&` Command Chaining:** PowerShell `5.1` rejects `&&` with `The token '&&' is not a valid statement separator`. Run each command on its own line, separate with `;`, or check `if ($LASTEXITCODE -eq 0) { ... }`.
2. **Use `curl.exe`, Never Bare `curl`:** In PowerShell `5.1`, `curl` is a built-in alias for `Invoke-WebRequest` and rejects GNU flags like `-L` or `-o`. Always use `curl.exe`, `Invoke-WebRequest -UseBasicParsing -OutFile ...`, or our Python downloader (`src/adtech_uplift/data/download.py`).
3. **Default `Restricted` ExecutionPolicy vs. `uv run`:** Because `Get-ExecutionPolicy` defaults to `Restricted`, running `.venv\Scripts\Activate.ps1` fails with `PSSecurityException`. **Recommended workflow:** skip manual activation completely and prefix every command with `uv run` (for example, `uv run python -m ...` or `uv run pytest`). If you still want manual activation, run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once.
4. **No UTF-8 BOM on Config Files:** PowerShell `5.1` `Set-Content -Encoding utf8` writes a 3-byte BOM (`EF BB BF`) that breaks `.gitignore` line 1 and TOML parsers. Whenever writing config or Python files from PowerShell, always use `[System.IO.File]::WriteAllText($path, $content, [System.Text.UTF8Encoding]::new($false))`.

---

## 3. Install `Git.Git`, `GitHub.cli`, and `Microsoft.VCRedist.2015+.x64`

Run the following commands one line at a time in Windows PowerShell `5.1`:

```powershell
winget install --id Git.Git -e --source winget
winget install --id GitHub.cli -e --source winget
winget install --id Microsoft.VCRedist.2015+.x64 -e --source winget

# Refresh PATH in the current PowerShell 5.1 session without rebooting
$env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")

git --version
gh --version
```

> **Why `Microsoft.VCRedist.2015+.x64` is mandatory:** On clean Windows 11 machines lacking `vcomp140.dll` and `msvcp140.dll` in `C:\Windows\System32`, importing `lightgbm` standalone throws `FileNotFoundError: Could not find module '...lib_lightgbm.dll'`. Installing the VC++ Redistributable fixes it system-wide, and every modeling module in this blueprint additionally executes `import sklearn` before `import lightgbm` so `sklearn\.libs` preloads those DLLs automatically as a defense-in-depth safeguard.

---

## 4. Configure Git Identity & Authenticate to GitHub (`kabeerkabeerkabeer`)

Set your Git author metadata and default branch, then authenticate with GitHub CLI:

```powershell
git config --global user.name "Kabeer Ali"
git config --global user.email "kabeerali04@outlook.com"
git config --global init.defaultBranch main
git config --list --global

# Interactive browser OAuth: choose GitHub.com -> HTTPS -> Yes -> Login with a web browser
gh auth login
gh auth status
```

**Fallback if you skip `gh`:** Create an empty repository named `adtech-causal-uplift-optimizer` in the GitHub Web UI under `github.com/kabeerkabeerkabeer`, then authenticate on first `git push` via the bundled Git Credential Manager (browser OAuth or a Fine-Grained Personal Access Token with `Contents: Read and write`).

---

## 5. Verify Scaffolds (UTF-8 No-BOM), Workspace Folders & `uv sync`

Move into the project folder, verify that `pyproject.toml`, `.gitignore`, and `.env.example` have **no UTF-8 BOM**, create `.env` and workspace folders, pin Python `3.12.10`, and sync all dependencies:

```powershell
Set-Location C:\Users\clain\Desktop\AdTech-Causal-Uplift-Optimizer

# Verify UTF-8 without BOM on all 3 starter scaffold files (must print True for all three)
uv run --no-project python -c "from pathlib import Path; print({p: Path(p).read_bytes()[:3] != b'\xef\xbb\xbf' for p in ('pyproject.toml', '.gitignore', '.env.example')})"

Copy-Item .env.example .env

New-Item -ItemType Directory -Force -Path src\adtech_uplift\data, src\adtech_uplift\models, src\adtech_uplift\optimization, scripts, tests, data\raw, data\processed, models, reports\figures | Out-Null

uv python pin 3.12.10
uv sync
```

If you ever rewrite `.gitignore` or `pyproject.toml` from PowerShell, strip any BOM using `.NET`:

```powershell
# Example pattern for writing UTF-8 without BOM in PowerShell 5.1
$text = Get-Content -Raw -Path .gitignore
[System.IO.File]::WriteAllText("$PWD\.gitignore", $text, [System.Text.UTF8Encoding]::new($false))
```

Now run the dependency and LightGBM DLL smoke test (importing `sklearn` before `lightgbm`):

```powershell
uv run python -c "import sklearn; import lightgbm, pandas, pyarrow, numpy, scipy, mlflow, matplotlib, seaborn, dotenv; print('All core packages imported OK')"
```

---

## 6. Milestone 0 Checklist & Definition of Done

### Checklist
- [ ] `Git.Git`, `GitHub.cli`, and `Microsoft.VCRedist.2015+.x64` installed and `PATH` refreshed.
- [ ] `git config --global` set to `Kabeer Ali` / `kabeerali04@outlook.com` / `main` and `gh auth status` verified.
- [ ] `pyproject.toml`, `.gitignore`, and `.env.example` confirmed UTF-8 without BOM; `.env` copied from `.env.example`.
- [ ] `uv python pin 3.12.10` and `uv sync` completed cleanly (`requires-python = ">=3.12,<3.13"`, `[tool.uv] package = false`).
- [ ] Core package + `sklearn` -> `lightgbm` DLL smoke test exited `0`.

### Milestone 0 Definition of Done (Verification Checks)

Run these commands and verify every output succeeds with exit code `0`:

```powershell
git --version
gh auth status
uv run python --version
uv run ruff --version
uv run pytest --version
uv run python -c "import sklearn; import lightgbm, mlflow, pyarrow, seaborn; print('M0_ENV_OK')"
```

Expected highlights:
- `uv run python --version` prints `Python 3.12.10`
- Final import check prints `M0_ENV_OK`

---

## 7. Milestone 0 Git & GitHub Checkpoint (Side-by-Side)

Verify `.venv/` and `.env` are ignored by `.gitignore`, then create the initial `main` commit and push to `github.com/kabeerkabeerkabeer`:

```powershell
Set-Location C:\Users\clain\Desktop\AdTech-Causal-Uplift-Optimizer
git init
git status
# Confirm .venv/ and .env do NOT appear under Untracked files

git add README.md START_HERE.md pyproject.toml uv.lock .gitignore .env.example docs/
git status
git commit -m "chore(m0): initialize adtech-causal-uplift-optimizer scaffold, uv env, and blueprint docs"

gh repo create adtech-causal-uplift-optimizer --public --source=. --remote=origin --push
# Manual GitHub UI fallback (if repo was created in browser instead of gh):
# git remote add origin https://github.com/kabeerkabeerkabeer/adtech-causal-uplift-optimizer.git
# git push -u origin main

git log -n 1 --oneline
git status
```

---

[🏠 README](../README.md) · [🧭 START_HERE](../START_HERE.md) · **M0 Prerequisites** · [Next: M1 Ingestion & Audit →](./01_criteo_ingestion_and_stratified_slice.md)
