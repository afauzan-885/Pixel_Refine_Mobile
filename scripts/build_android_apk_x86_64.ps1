$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$SdkRoot = "D:\development_build\android-sdk"
$NdkRoot = "$SdkRoot\ndk\28.2.13676358"
$BuildTools = "$SdkRoot\build-tools\35.0.0"
$AndroidJar = "$SdkRoot\platforms\android-35\android.jar"
$JavaBin = "D:\development_build\jdk17\jdk-17.0.20+8\bin"
$Adb = "$SdkRoot\platform-tools\adb.exe"

$env:JAVA_HOME = "D:\development_build\jdk17\jdk-17.0.20+8"
$env:PATH = "$env:USERPROFILE\.cargo\bin;$JavaBin;$NdkRoot\toolchains\llvm\prebuilt\windows-x86_64\bin;$BuildTools;$env:PATH"
$env:ANDROID_HOME = $SdkRoot
$env:ANDROID_SDK_ROOT = $SdkRoot
$env:ANDROID_NDK_ROOT = $NdkRoot
$env:ANDROID_PLATFORM = "android-35"
$env:ANDROID_JAR = $AndroidJar
$env:CARGO_TARGET_X86_64_LINUX_ANDROID_LINKER = "$NdkRoot\toolchains\llvm\prebuilt\windows-x86_64\bin\x86_64-linux-android29-clang.cmd"
$env:CC_x86_64_linux_android = "$NdkRoot\toolchains\llvm\prebuilt\windows-x86_64\bin\x86_64-linux-android29-clang.cmd"
$env:AR_x86_64_linux_android = "$NdkRoot\toolchains\llvm\prebuilt\windows-x86_64\bin\llvm-ar.exe"

Set-Location $ProjectRoot
Write-Host ">>> Building libpixel_refine_mobile.so (x86_64-linux-android, dev/fast)..." -ForegroundColor Cyan
cargo build --offline --lib --target x86_64-linux-android
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$Stage = "$ProjectRoot\target\android_apk_stage_x86_64"
$LibDir = "$Stage\lib\x86_64"
$AssetDir = "$Stage\assets\aot_tcm"
if (Test-Path $Stage) { Remove-Item -Recurse -Force $Stage }
New-Item -ItemType Directory -Force -Path $LibDir | Out-Null

$TcmStageScript = Join-Path $PSScriptRoot "stage_tcm_assets.ps1"
& $TcmStageScript -ProjectRoot $ProjectRoot -AssetDir $AssetDir
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Copy-Item "$ProjectRoot\target\x86_64-linux-android\debug\libpixel_refine_mobile.so" "$LibDir\" -Force
$TaichiSo = "$ProjectRoot\libs\vulkan_x86_64_android\libtaichi_api.so"
if (Test-Path $TaichiSo) {
    Copy-Item $TaichiSo "$LibDir\" -Force
}

$OutApkDir = "$ProjectRoot\target\android_apk"
New-Item -ItemType Directory -Force -Path $OutApkDir | Out-Null
$UnalignedApk = "$OutApkDir\pixel_refine_mobile_x86_64_unaligned.apk"
$AlignedApk = "$OutApkDir\pixel_refine_mobile_x86_64_aligned.apk"
$SignedApk = "$OutApkDir\PixelRefineMobile-emulator-x86_64.apk"
$Keystore = "$OutApkDir\debug.keystore"

Write-Host ">>> Compiling MainActivity.java -> classes.dex..." -ForegroundColor Cyan
$ClassesDir = "$Stage\classes"
$DexDir = "$Stage\dex"
New-Item -ItemType Directory -Force -Path $ClassesDir | Out-Null
New-Item -ItemType Directory -Force -Path $DexDir | Out-Null
& "$JavaBin\javac.exe" --release 8 -cp $AndroidJar -d $ClassesDir "$ProjectRoot\android\src\com\pixelrefine\mobile\MainActivity.java"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$ClassFiles = Get-ChildItem -Path $ClassesDir -Recurse -Filter "*.class" | ForEach-Object { $_.FullName }
& "$BuildTools\d8.bat" --lib $AndroidJar --output $DexDir $ClassFiles
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ">>> Packaging x86_64 APK with aapt2 (16 KB page-aligned)..." -ForegroundColor Cyan
$CompiledResZip = "$Stage\res_compiled.zip"
& "$BuildTools\aapt2.exe" compile --dir "$ProjectRoot\android\res" -o $CompiledResZip
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& "$BuildTools\aapt2.exe" link -o $UnalignedApk -I $AndroidJar --manifest "$ProjectRoot\android\AndroidManifest.xml" $CompiledResZip --auto-add-overlay
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Push-Location $DexDir
& "$JavaBin\jar.exe" uf $UnalignedApk classes.dex
Pop-Location

Push-Location $Stage
& "$JavaBin\jar.exe" uf $UnalignedApk assets
& "$JavaBin\jar.exe" uf0 $UnalignedApk lib/x86_64/libpixel_refine_mobile.so
if (Test-Path "$LibDir\libtaichi_api.so") {
    & "$JavaBin\jar.exe" uf0 $UnalignedApk lib/x86_64/libtaichi_api.so
}
Pop-Location

& "$BuildTools\zipalign.exe" -f -P 16 4 $UnalignedApk $AlignedApk
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (-not (Test-Path $Keystore)) {
    & "$JavaBin\keytool.exe" -genkeypair -v -keystore $Keystore -storepass android -alias androiddebugkey -keypass android -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=PixelRefine,O=Android,C=ID" | Out-Null
}
& "$BuildTools\apksigner.bat" sign --ks $Keystore --ks-pass pass:android --key-pass pass:android --out $SignedApk $AlignedApk
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ">>> Installing & launching on emulator-5554..." -ForegroundColor Cyan
& $Adb -s emulator-5554 install -r $SignedApk
if ($LASTEXITCODE -eq 0) {
    & $Adb -s emulator-5554 logcat -c
    & $Adb -s emulator-5554 shell am start -W -n com.pixelrefine.mobile/.MainActivity
}
