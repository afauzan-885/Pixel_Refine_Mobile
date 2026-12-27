package com.pixelrefine.mobile;

import android.app.NativeActivity;
import android.content.ClipData;
import android.content.Intent;
import android.content.pm.PackageInfo;
import android.content.res.AssetManager;
import android.database.Cursor;
import android.net.Uri;
import android.os.Bundle;
import android.provider.OpenableColumns;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.io.PrintWriter;
import java.util.ArrayList;
import java.util.List;

/**
 * Thin NativeActivity wrapper that adds the native Android system Gallery /
 * File Manager multi-image picker (ACTION_OPEN_DOCUMENT).
 * Picked images are copied into app-private cache and listed in
 * `<cacheDir>/picked_images.txt` for safe consumption by the Rust UI thread.
 */
public class MainActivity extends NativeActivity {
    private static final int REQ_PICK_IMAGES = 4201;
    private static final int REQ_PICK_FOLDER = 4202;
    private static volatile MainActivity sInstance;
    private static volatile boolean sBackRequested = false;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        sInstance = this;
        clearStaleImportFiles();
        ensureStoragePermission();
        registerPredictiveBackHandler();
        extractAotTcmAssets();
    }

    /** Request media read permission at runtime so zero-copy direct file access works on real phones. */
    private void ensureStoragePermission() {
        try {
            String perm = (android.os.Build.VERSION.SDK_INT >= 33)
                ? "android.permission.READ_MEDIA_IMAGES"
                : "android.permission.READ_EXTERNAL_STORAGE";
            if (checkSelfPermission(perm) != android.content.pm.PackageManager.PERMISSION_GRANTED) {
                requestPermissions(new String[]{perm}, 4203);
            }
        } catch (Exception ignored) {
        }
    }

    /** Clears stale import progress/queue tokens left behind if a previous session was killed. */
    private void clearStaleImportFiles() {
        try {
            File cacheDir = getCacheDir();
            File progress = new File(cacheDir, "import_progress.txt");
            if (progress.exists()) {
                //noinspection ResultOfMethodCallIgnored
                progress.delete();
            }
            File tmpProgress = new File(cacheDir, ".import_progress.tmp");
            if (tmpProgress.exists()) {
                //noinspection ResultOfMethodCallIgnored
                tmpProgress.delete();
            }
            File queueDir = new File(cacheDir, "picked_queue");
            if (queueDir.isDirectory()) {
                File[] files = queueDir.listFiles();
                if (files != null) {
                    for (File f : files) {
                        //noinspection ResultOfMethodCallIgnored
                        f.delete();
                    }
                }
            }
        } catch (Exception ignored) {
        }
    }

    private void registerPredictiveBackHandler() {
        if (android.os.Build.VERSION.SDK_INT >= 33) {
            try {
                getOnBackInvokedDispatcher().registerOnBackInvokedCallback(
                    android.window.OnBackInvokedDispatcher.PRIORITY_DEFAULT,
                    new android.window.OnBackInvokedCallback() {
                        @Override
                        public void onBackInvoked() {
                            sBackRequested = true;
                        }
                    }
                );
            } catch (Exception ignored) {
            }
        }
    }

    @Override
    @SuppressWarnings("deprecation")
    public void onBackPressed() {
        // Defer back navigation to Rust state machine instead of closing the activity.
        sBackRequested = true;
    }

    /** Returns true once when Android Back / Swipe-Back was triggered. */
    public boolean consumeBackRequestInstance() {
        if (sBackRequested) {
            sBackRequested = false;
            return true;
        }
        return false;
    }

    /** Sends the app task to background (used only when pressing Back on Project Hub). */
    public void moveToBackgroundInstance() {
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                moveTaskToBack(true);
            }
        });
    }

    /** Opens Android SAF folder chooser (ACTION_OPEN_DOCUMENT_TREE) for Export Save Folder. */
    public void openFolderPickerInstance() {
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE);
                intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_WRITE_URI_PERMISSION);
                try {
                    startActivityForResult(intent, REQ_PICK_FOLDER);
                } catch (Exception ignored) {
                }
            }
        });
    }

    /** Returns the extracted app-private `aot_tcm` root directory for Rust. */
    public String getAotTcmDirInstance() {
        return new File(getFilesDir(), "aot_tcm").getAbsolutePath();
    }

    /**
     * Extracts selectively bundled `assets/aot_tcm/<target>/*.tcm` archives into
     * `<filesDir>/aot_tcm/<target>/` once per APK update stamp.
     */
    private void extractAotTcmAssets() {
        try {
            File outRoot = new File(getFilesDir(), "aot_tcm");
            PackageInfo pkg = getPackageManager().getPackageInfo(getPackageName(), 0);
            String stamp = pkg.lastUpdateTime + ":" + pkg.versionCode;
            File stampFile = new File(outRoot, ".bundle_stamp");

            if (stampFile.isFile()) {
                byte[] existing = new byte[128];
                try (java.io.FileInputStream fis = new java.io.FileInputStream(stampFile)) {
                    int n = fis.read(existing);
                    if (n > 0 && stamp.equals(new String(existing, 0, n, "UTF-8").trim())) {
                        return;
                    }
                }
            }

            AssetManager am = getAssets();
            String[] targets = am.list("aot_tcm");
            if (targets == null || targets.length == 0) {
                return;
            }
            if (!outRoot.exists()) {
                //noinspection ResultOfMethodCallIgnored
                outRoot.mkdirs();
            }

            for (String target : targets) {
                String assetTargetPath = "aot_tcm/" + target;
                String[] files = am.list(assetTargetPath);
                if (files == null || files.length == 0) {
                    continue;
                }
                File outTargetDir = new File(outRoot, target);
                if (!outTargetDir.exists()) {
                    //noinspection ResultOfMethodCallIgnored
                    outTargetDir.mkdirs();
                }
                for (String name : files) {
                    if (!name.endsWith(".tcm") && !name.endsWith(".nplnp")) {
                        continue;
                    }
                    File dest = new File(outTargetDir, name);
                    try (InputStream in = am.open(assetTargetPath + "/" + name);
                         OutputStream out = new FileOutputStream(dest)) {
                        byte[] buf = new byte[16384];
                        int n;
                        while ((n = in.read(buf)) >= 0) {
                            out.write(buf, 0, n);
                        }
                        out.flush();
                    }
                }
            }

            try (FileOutputStream fos = new FileOutputStream(stampFile)) {
                fos.write(stamp.getBytes("UTF-8"));
                fos.flush();
            }
        } catch (Exception ignored) {
        }
    }

    @Override
    protected void onDestroy() {
        if (sInstance == this) {
            sInstance = null;
        }
        super.onDestroy();
    }

    /** Instance wrapper invoked directly on the NativeActivity jobject (no FindClass). */
    public void openImagePickerInstance() {
        openImagePicker();
    }

    /** Called from Rust via JNI to launch the system Gallery / File Manager picker. */
    public static void openImagePicker() {
        final MainActivity activity = sInstance;
        if (activity == null) {
            return;
        }
        activity.runOnUiThread(new Runnable() {
            @Override
            public void run() {
                Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                intent.addCategory(Intent.CATEGORY_OPENABLE);
                intent.setType("image/*");
                intent.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
                intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
                try {
                    activity.startActivityForResult(
                        Intent.createChooser(intent, "Select Images"),
                        REQ_PICK_IMAGES
                    );
                } catch (Exception ignored) {
                }
            }
        });
    }

    /** Returns the absolute cache directory path for Rust to read picked_images.txt. */
    public static String getPickerCacheDir() {
        final MainActivity activity = sInstance;
        if (activity == null) {
            return "";
        }
        return activity.getCacheDir().getAbsolutePath();
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQ_PICK_FOLDER && resultCode == RESULT_OK && data != null) {
            Uri treeUri = data.getData();
            if (treeUri != null) {
                String resolved = resolveTreeUriToPath(treeUri);
                if (resolved != null && !resolved.isEmpty()) {
                    File folderFile = new File(getCacheDir(), "picked_folder.txt");
                    try (FileOutputStream fos = new FileOutputStream(folderFile, false)) {
                        fos.write(resolved.getBytes("UTF-8"));
                        fos.flush();
                    } catch (Exception ignored) {
                    }
                }
            }
            return;
        }
        if (requestCode != REQ_PICK_IMAGES || resultCode != RESULT_OK || data == null) {
            return;
        }

        final List<Uri> uris = new ArrayList<>();
        ClipData clip = data.getClipData();
        if (clip != null) {
            for (int i = 0; i < clip.getItemCount(); i++) {
                Uri u = clip.getItemAt(i).getUri();
                if (u != null) {
                    uris.add(u);
                }
            }
        } else if (data.getData() != null) {
            uris.add(data.getData());
        }

        if (uris.isEmpty()) {
            return;
        }

        final int total = uris.size();
        final File cacheDir = getCacheDir();
        final File outDir = new File(cacheDir, "picked_images");
        final File queueDir = new File(cacheDir, "picked_queue");
        final File progressFile = new File(cacheDir, "import_progress.txt");
        final long stamp = System.currentTimeMillis();

        new Thread(new Runnable() {
            @Override
            public void run() {
                if (!outDir.exists()) {
                    //noinspection ResultOfMethodCallIgnored
                    outDir.mkdirs();
                }
                if (!queueDir.exists()) {
                    //noinspection ResultOfMethodCallIgnored
                    queueDir.mkdirs();
                }

                final java.util.concurrent.atomic.AtomicInteger copiedOk =
                    new java.util.concurrent.atomic.AtomicInteger(0);
                final java.util.concurrent.atomic.AtomicInteger failedCount =
                    new java.util.concurrent.atomic.AtomicInteger(0);

                // Step 1: Publish image #1 FIRST so display opens fast without hanging.
                Uri firstUri = uris.get(0);
                writeProgressAtomic(progressFile, 0, 0, total);
                String firstPath = resolveOrCopyUri(firstUri, outDir, stamp, 0);
                if (firstPath != null && enqueuePathAtomic(queueDir, stamp, 0, firstPath)) {
                    copiedOk.incrementAndGet();
                } else {
                    failedCount.incrementAndGet();
                }
                writeProgressAtomic(progressFile, copiedOk.get(), failedCount.get(), total);

                if (total == 1) {
                    writeProgressDoneAtomic(progressFile, copiedOk.get(), failedCount.get(), total);
                    return;
                }

                // Step 2: Stream remaining images (#2..#N) in parallel background workers.
                // Uses zero-copy direct path when readable, falling back to cache copy.
                final java.util.concurrent.atomic.AtomicInteger nextIdx =
                    new java.util.concurrent.atomic.AtomicInteger(1);
                final int workerCount = Math.min(2, total - 1);
                Thread[] workers = new Thread[workerCount];
                for (int w = 0; w < workerCount; w++) {
                    workers[w] = new Thread(new Runnable() {
                        @Override
                        public void run() {
                            while (true) {
                                int i = nextIdx.getAndIncrement();
                                if (i >= total) {
                                    break;
                                }
                                Uri uri = uris.get(i);
                                String path = resolveOrCopyUri(uri, outDir, stamp, i);
                                if (path != null && enqueuePathAtomic(queueDir, stamp, i, path)) {
                                    copiedOk.incrementAndGet();
                                } else {
                                    failedCount.incrementAndGet();
                                }
                                writeProgressAtomic(
                                    progressFile,
                                    copiedOk.get(),
                                    failedCount.get(),
                                    total
                                );
                            }
                        }
                    });
                    workers[w].start();
                }
                for (Thread t : workers) {
                    try {
                        t.join();
                    } catch (InterruptedException ignored) {
                    }
                }
                writeProgressDoneAtomic(progressFile, copiedOk.get(), failedCount.get(), total);
            }
        }).start();
    }

    private String resolveTreeUriToPath(Uri treeUri) {
        try {
            String docId = android.provider.DocumentsContract.getTreeDocumentId(treeUri);
            if (docId != null && docId.startsWith("primary:")) {
                String rel = docId.substring("primary:".length());
                return "/storage/emulated/0/" + rel;
            }
            if (docId != null && docId.contains(":")) {
                return "/" + docId.replace(':', '/');
            }
            return treeUri.toString();
        } catch (Exception ignored) {
            return "/DCIM/PixelRefine/Export";
        }
    }

    private String buildSafeName(Uri uri, long stamp, int idx) {
        String name = queryDisplayName(uri);
        if (name == null || name.isEmpty()) {
            return "img_" + stamp + "_" + idx + ".jpg";
        }
        return stamp + "_" + idx + "_" + name.replaceAll("[^a-zA-Z0-9._-]", "_");
    }

    /** Zero-drop atomic queue: write temp token file then rename to `<stamp>_<idx>.path`. */
    private boolean enqueuePathAtomic(File queueDir, long stamp, int idx, String path) {
        String key = String.format(java.util.Locale.US, "%d_%06d", stamp, idx);
        File tmp = new File(queueDir, ".tmp_" + key + ".path");
        File ready = new File(queueDir, key + ".path");
        try (FileOutputStream fos = new FileOutputStream(tmp, false)) {
            fos.write(path.getBytes("UTF-8"));
            fos.flush();
        } catch (Exception ignored) {
            //noinspection ResultOfMethodCallIgnored
            tmp.delete();
            return false;
        }
        return tmp.renameTo(ready);
    }

    /** Prefer zero-copy direct file path (saves GBs of cache & avoids ENOSPC); fall back to copy. */
    private String resolveOrCopyUri(Uri uri, File outDir, long stamp, int idx) {
        String direct = resolveDirectFilePath(uri);
        if (direct != null) {
            return direct;
        }
        String name = buildSafeName(uri, stamp, idx);
        File dest = new File(outDir, name);
        if (copyUriToFile(uri, dest)) {
            return dest.getAbsolutePath();
        }
        return null;
    }

    private String resolveDirectFilePath(Uri uri) {
        try {
            if ("file".equalsIgnoreCase(uri.getScheme())) {
                String p = uri.getPath();
                if (p != null) {
                    File f = new File(p);
                    if (f.isFile() && f.canRead()) {
                        return f.getAbsolutePath();
                    }
                }
            }
            if (android.provider.DocumentsContract.isDocumentUri(this, uri)
                && "com.android.externalstorage.documents".equals(uri.getAuthority())) {
                String docId = android.provider.DocumentsContract.getDocumentId(uri);
                if (docId != null && docId.startsWith("primary:")) {
                    String rel = docId.substring("primary:".length());
                    File f = new File("/storage/emulated/0/" + rel);
                    if (f.isFile() && f.canRead()) {
                        return f.getAbsolutePath();
                    }
                }
            }
            Cursor cursor = getContentResolver().query(
                uri,
                new String[]{android.provider.MediaStore.MediaColumns.DATA},
                null,
                null,
                null
            );
            if (cursor != null) {
                try {
                    if (cursor.moveToFirst()) {
                        int col = cursor.getColumnIndex(android.provider.MediaStore.MediaColumns.DATA);
                        if (col >= 0) {
                            String p = cursor.getString(col);
                            if (p != null && !p.isEmpty()) {
                                File f = new File(p);
                                if (f.isFile() && f.canRead()) {
                                    return f.getAbsolutePath();
                                }
                            }
                        }
                    }
                } finally {
                    cursor.close();
                }
            }
        } catch (Exception ignored) {
        }
        return null;
    }

    private synchronized void writeProgressAtomic(File progressFile, int copiedOk, int failed, int total) {
        File tmp = new File(progressFile.getParentFile(), ".import_progress.tmp");
        try (FileOutputStream fos = new FileOutputStream(tmp, false)) {
            String line = "RUN/" + copiedOk + "/" + failed + "/" + total;
            fos.write(line.getBytes("UTF-8"));
            fos.flush();
        } catch (Exception e) {
            android.util.Log.e("PixelRefine", "writeProgressAtomic failed", e);
            return;
        }
        //noinspection ResultOfMethodCallIgnored
        tmp.renameTo(progressFile);
    }

    private synchronized void writeProgressDoneAtomic(File progressFile, int copiedOk, int failed, int total) {
        File tmp = new File(progressFile.getParentFile(), ".import_progress.tmp");
        try (FileOutputStream fos = new FileOutputStream(tmp, false)) {
            String line = "DONE/" + copiedOk + "/" + failed + "/" + total;
            fos.write(line.getBytes("UTF-8"));
            fos.flush();
        } catch (Exception e) {
            android.util.Log.e("PixelRefine", "writeProgressDoneAtomic failed", e);
            return;
        }
        //noinspection ResultOfMethodCallIgnored
        tmp.renameTo(progressFile);
    }

    private String queryDisplayName(Uri uri) {
        Cursor cursor = null;
        try {
            cursor = getContentResolver().query(uri, null, null, null, null);
            if (cursor != null && cursor.moveToFirst()) {
                int col = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                if (col >= 0) {
                    return cursor.getString(col);
                }
            }
        } catch (Exception ignored) {
        } finally {
            if (cursor != null) {
                cursor.close();
            }
        }
        return null;
    }

    private boolean copyUriToFile(Uri uri, File dest) {
        try (InputStream in = getContentResolver().openInputStream(uri);
             OutputStream out = new FileOutputStream(dest)) {
            if (in == null) {
                return false;
            }
            byte[] buf = new byte[16384];
            int n;
            while ((n = in.read(buf)) >= 0) {
                out.write(buf, 0, n);
            }
            out.flush();
            return true;
        } catch (Exception e) {
            android.util.Log.e("PixelRefine", "copyUriToFile failed for " + dest.getName() + ": " + e.getMessage());
            //noinspection ResultOfMethodCallIgnored
            if (dest.exists()) {
                dest.delete();
            }
            return false;
        }
    }
}
