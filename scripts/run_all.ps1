# Chạy lại toàn bộ thí nghiệm theo README (dựng dữ liệu → ma trận → V2 → model triển khai → báo cáo).
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
# Log từng bước: reports\logs\<bước>.log ; tiến độ tổng: reports\logs\run_all.log
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = ".\.venv\Scripts\python.exe"
$logs = "reports\logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$steps = @(
    @("build_T20_s3", "-u scripts\build_dataset.py --window 20 --stride 3"),
    @("build_T30_s3", "-u scripts\build_dataset.py --window 30 --stride 3"),
    @("build_T20_s5", "-u scripts\build_dataset.py --window 20 --stride 5"),
    @("experiments", "-u scripts\run_experiments.py"),
    @("hard_negative", "-u scripts\run_hard_negative.py"),
    @("train_mix", "-u scripts\train.py --data mix --calibrate-on urfall"),
    @("operating_points", "-u scripts\operating_points.py"),
    @("benchmark", "-u scripts\benchmark.py"),
    @("figures", "-u scripts\make_figures.py"),
    @("demo_can_bang", "-u scripts\render_demo.py --out reports/demo/demo_urfall_test_can_bang.mp4"),
    @("demo_uu_tien", "-u scripts\render_demo.py --preset uu_tien_phat_hien --out reports/demo/demo_urfall_test_uu_tien_phat_hien.mp4"),
    @("notebooks", "-u scripts\make_notebooks.py")
)
"$(Get-Date -Format s) START" | Out-File -Encoding utf8 "$logs\run_all.log"
foreach ($s in $steps) {
    $name, $args_ = $s
    "$(Get-Date -Format s) -> $name" | Out-File -Append -Encoding utf8 "$logs\run_all.log"
    $p = Start-Process -FilePath $py -ArgumentList $args_ -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput "$logs\$name.log" -RedirectStandardError "$logs\$name.err"
    if ($p.ExitCode -ne 0) {
        "$(Get-Date -Format s) ERROR at step $name (exit $($p.ExitCode)) - see $logs\$name.err" | Out-File -Append -Encoding utf8 "$logs\run_all.log"
        exit 1
    }
}
"$(Get-Date -Format s) DONE" | Out-File -Append -Encoding utf8 "$logs\run_all.log"
