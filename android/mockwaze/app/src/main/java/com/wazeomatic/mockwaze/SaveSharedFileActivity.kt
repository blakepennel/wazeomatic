package com.wazeomatic.mockwaze

import android.app.Activity
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.widget.Toast
import java.io.File

/**
 * Share-sheet target "Save to Mock Waze": saves the shared file in
 * Android/data/com.wazeomatic.mockwaze/files/shared/, where adb can pull it.
 *
 * It exists to export a MacroDroid macro (macro menu, Share macro) to the PC without a file
 * picker. Off in the manifest so that it does not show up in every share sheet; turn it on
 * only while exporting (adb's pm enable is not allowed to change a component's state):
 *   adb shell am broadcast -a com.wazeomatic.mockwaze.SET_TIMING -p com.wazeomatic.mockwaze --ez share_target true
 *   ... and --ez share_target false afterwards.
 */
class SaveSharedFileActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val msg = try {
            save(intent)
        } catch (e: Exception) {
            "Not saved: ${e.message}"
        }
        Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
        finish()
    }

    private fun save(intent: Intent): String {
        val dir = File(getExternalFilesDir(null), "shared").apply { mkdirs() }
        @Suppress("DEPRECATION")
        val uri: Uri? = intent.getParcelableExtra(Intent.EXTRA_STREAM)
        if (uri != null) {
            val out = File(dir, safeName(displayName(uri) ?: "shared_${System.currentTimeMillis()}"))
            val input = contentResolver.openInputStream(uri) ?: return "Not saved: no data"
            input.use { src -> out.outputStream().use { src.copyTo(it) } }
            return "Saved ${out.name} (${out.length()} bytes) in files/shared"
        }
        val text = intent.getStringExtra(Intent.EXTRA_TEXT) ?: return "Not saved: nothing shared"
        val out = File(dir, "shared_${System.currentTimeMillis()}.txt")
        out.writeText(text)
        return "Saved ${out.name} in files/shared"
    }

    private fun displayName(uri: Uri): String? =
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0) else null
        }

    private fun safeName(name: String) = name.replace(Regex("[^A-Za-z0-9._-]"), "_").take(100)

    companion object {
        /** On: offered in share sheets. Off: back to the manifest's state, not offered. */
        fun setEnabled(ctx: Context, on: Boolean) {
            ctx.packageManager.setComponentEnabledSetting(
                ComponentName(ctx, SaveSharedFileActivity::class.java),
                if (on) PackageManager.COMPONENT_ENABLED_STATE_ENABLED
                else PackageManager.COMPONENT_ENABLED_STATE_DEFAULT,
                PackageManager.DONT_KILL_APP,
            )
        }
    }
}
