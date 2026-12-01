package com.wazeomatic.detector

import android.os.Bundle
import android.text.InputType
import android.util.Log
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.view.inputmethod.EditorInfo
import android.widget.ArrayAdapter
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.OnBackPressedCallback
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import com.google.android.material.appbar.MaterialToolbar
import com.google.android.material.card.MaterialCardView
import com.google.android.material.chip.Chip
import com.google.android.material.chip.ChipGroup
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.android.material.materialswitch.MaterialSwitch
import com.google.android.material.slider.Slider
import com.google.android.material.textfield.MaterialAutoCompleteTextView
import com.google.android.material.textfield.TextInputEditText
import com.google.android.material.textfield.TextInputLayout

/**
 * Grouped settings (source, reporting, detection, scene, advanced) built from [SettingsSpec]. Every change is
 * written straight away through [Settings.withExtras], the path the launch extras take. A running detector is
 * restarted with the saved settings when the screen is left: by the main screen on its way back, or from [onStop]
 * when Settings goes to the background some other way (Home, another app).
 *
 * The rows keep no view state of their own. They all inflate the same view ids, so the framework would restore the
 * last row's switch, slider or text into every row after a rotation; the switches would then write that value into
 * every toggle. The values always come from the saved settings instead, and only a user's change is written.
 */
class SettingsActivity : AppCompatActivity() {
    private lateinit var container: LinearLayout
    /** key -> refresh the row's enabled state (rows whose dependsOn names that key). */
    private val dependents = HashMap<String, MutableList<View>>()
    /** True while the screen sets its own widgets (building the rows, the framework's restore): nothing is written. */
    private var quiet = false

    private val clipPicker = ClipPicker(this) { name ->
        currentFocus?.clearFocus()          // commits a text field still being edited before the rows are rebuilt
        write("video", name)
        rebuild()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        setContentView(R.layout.activity_settings)
        container = findViewById(R.id.settingsContainer)
        // no saved view state below here: every row would get the state of the last row with the same view ids
        container.isSaveFromParentEnabled = false
        ViewCompat.setOnApplyWindowInsetsListener(findViewById(R.id.settingsRoot)) { v, insets ->
            val b = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout() or WindowInsetsCompat.Type.ime())
            v.setPadding(b.left, b.top, b.right, b.bottom)
            WindowInsetsCompat.CONSUMED
        }
        val bar = findViewById<MaterialToolbar>(R.id.settingsToolbar)
        bar.setNavigationOnClickListener { close() }
        bar.menu.add("Reset").setIcon(R.drawable.ic_restore).setShowAsAction(android.view.MenuItem.SHOW_AS_ACTION_IF_ROOM)
        bar.menu.getItem(0).iconTintList = android.content.res.ColorStateList.valueOf(getColor(R.color.md_on_surface))
        bar.setOnMenuItemClickListener { confirmReset(); true }
        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() = close()
        })
        // make sure every key is saved, so each row can read its current value by key
        Settings.load(this).save(this)
        rebuild()
    }

    override fun onRestoreInstanceState(savedInstanceState: Bundle) {
        // the rows save nothing (see onCreate); should anything still be restored into them, it is not written,
        // and the rows are built again from the saved settings
        quiet = true
        try {
            super.onRestoreInstanceState(savedInstanceState)
        } finally {
            quiet = false
        }
        rebuild()
    }

    override fun onStop() {
        currentFocus?.clearFocus()          // commits a text field still being edited
        super.onStop()
        // left for the background (Home, the notification, another app) rather than back to the main screen, which
        // restarts the detector itself, with the permission prompts the new settings may need: the running
        // detector must not keep the old settings (dry run among them) until the main screen is opened again
        if (!isChangingConfigurations && !isFinishing) {
            try {
                if (DetectorService.restartIfStale(this)) Log.i(TAG, "settings changed: detector restarted")
            } catch (e: Exception) {
                // Android may refuse a foreground start from the background; the main screen restarts it on resume
                Log.w(TAG, "could not restart the detector with the new settings: ${e.message}")
            }
        }
    }

    private fun close() {
        currentFocus?.clearFocus()          // commits a text field still being edited
        finish()
    }

    private fun confirmReset() {
        MaterialAlertDialogBuilder(this)
            .setTitle("Reset all settings?")
            .setMessage("Every setting goes back to its default (dry run on). Clips in the app's folder are kept.")
            .setNegativeButton("Cancel", null)
            .setPositiveButton("Reset") { _, _ ->
                Settings.reset(this)
                Settings().save(this)
                rebuild()
            }
            .show()
    }

    // ---- values by key ----

    private fun prefs() = getSharedPreferences("settings", MODE_PRIVATE)   // the file Settings.save writes

    private fun value(key: String): String = prefs().all[key]?.toString() ?: ""

    private fun bool(key: String) = value(key).let { it.equals("true", true) || it == "1" }

    /**
     * Writes through the launch-extras path, so ranges and parsing are exactly what `am start --es` gets. Nothing is
     * saved while the screen sets its own widgets, or when the settings would come out the same (the stored value
     * again, written another way such as "60" for 60.0, or one the launch-extras path ignores).
     */
    private fun write(key: String, v: String) {
        if (quiet) return
        val now = Settings.load(this)
        val next = now.withExtras(Bundle().apply { putString(key, v) })
        if (next == now) return
        next.save(this)
        dependents[key]?.forEach { setEnabledDeep(it, bool(key)) }
    }

    // ---- building the rows ----

    private fun rebuild() {
        // removing a focused text field fires its focus listener, and building sets every widget: no writes
        quiet = true
        try {
            buildRows()
        } finally {
            quiet = false
        }
    }

    private fun buildRows() {
        container.removeAllViews()
        dependents.clear()
        val inf = LayoutInflater.from(this)
        addGroup("Device").addView(profileRow(inf))
        for (group in SettingsSpec.visible()) {
            val header = TextView(this).apply {
                text = group.title
                setTextAppearance(R.style.Text_Wazeomatic_Label)
                setTextColor(getColor(R.color.md_primary))
                setPadding(dp(16), dp(20), dp(16), dp(8))
            }
            container.addView(header)
            val card = MaterialCardView(this, null, com.google.android.material.R.attr.materialCardViewFilledStyle).apply {
                setCardBackgroundColor(getColor(R.color.md_surface_container))
                radius = dp(20).toFloat()
            }
            val list = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(0, dp(4), 0, dp(4)) }
            card.addView(list)
            container.addView(card)
            for (spec in group.items) {
                val row = when (spec) {
                    is SettingSpec.Toggle -> toggleRow(inf, list, spec)
                    is SettingSpec.Range -> rangeRow(inf, list, spec)
                    is SettingSpec.Choice -> choiceRow(inf, list, spec)
                    is SettingSpec.Text -> textRow(inf, list, spec)
                    is SettingSpec.Multi -> multiRow(inf, list, spec)
                    is SettingSpec.Geometry -> geometryRow(inf, list, spec)
                    is SettingSpec.Clip -> clipRow(inf, list, spec)
                }
                list.addView(row)
                spec.dependsOn?.let { dep ->
                    dependents.getOrPut(dep) { ArrayList() }.add(row)
                    setEnabledDeep(row, bool(dep))
                }
            }
        }
        container.addView(TextView(this).apply {
            text = "Launch extras (adb shell am start --es key value) set the same keys; see the README."
            setTextAppearance(R.style.Text_Wazeomatic_Small)
            setTextColor(getColor(R.color.md_on_surface_variant))
            setPadding(dp(16), dp(20), dp(16), 0)
        })
    }

    /** A titled card like the ones the setting groups get; returns the list to add rows to. */
    private fun addGroup(title: String): LinearLayout {
        container.addView(TextView(this).apply {
            text = title
            setTextAppearance(R.style.Text_Wazeomatic_Label)
            setTextColor(getColor(R.color.md_primary))
            setPadding(dp(16), dp(20), dp(16), dp(8))
        })
        val card = MaterialCardView(this, null, com.google.android.material.R.attr.materialCardViewFilledStyle).apply {
            setCardBackgroundColor(getColor(R.color.md_surface_container))
            radius = dp(20).toFloat()
        }
        val list = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(0, dp(4), 0, dp(4)) }
        card.addView(list)
        container.addView(card)
        return list
    }

    /**
     * The phone profile (DeviceProfiles): picking one writes its few speed settings and rebuilds the rows so their
     * sliders show the new values. "Custom" when the saved settings match no profile.
     */
    private fun profileRow(inf: LayoutInflater): View {
        val row = inf.inflate(R.layout.item_setting_choice, container, false)
        val now = DeviceProfiles.current(Settings.load(this))
        row.findViewById<TextView>(R.id.settingTitle).text = "Phone profile"
        row.findViewById<TextView>(R.id.settingHelp).text = now?.help
            ?: "Custom: the rate cap, vehicles per frame or clip speed differ from every profile. Pick one to reset them."
        val labels = DeviceProfiles.ALL.map { it.label } + if (now == null) listOf("Custom") else emptyList()
        val drop = row.findViewById<MaterialAutoCompleteTextView>(R.id.settingDropdown)
        drop.setAdapter(ArrayAdapter(this, android.R.layout.simple_list_item_1, labels))
        drop.setText(now?.label ?: "Custom", false)
        drop.contentDescription = "Phone profile"
        drop.setOnItemClickListener { _, _, pos, _ ->
            val p = DeviceProfiles.ALL.getOrNull(pos) ?: return@setOnItemClickListener
            if (quiet) return@setOnItemClickListener
            val s = Settings.load(this)
            val next = p.applyTo(s)
            if (next != s) next.save(this)
            currentFocus?.clearFocus()
            rebuild()
        }
        return row
    }

    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()

    /** Greys out a row whose switch it depends on is off (alpha on the row only, enabled on every child). */
    private fun setEnabledDeep(v: View, on: Boolean) {
        v.alpha = if (on) 1f else 0.45f
        fun walk(x: View) {
            x.isEnabled = on
            if (x is ViewGroup) for (i in 0 until x.childCount) walk(x.getChildAt(i))
        }
        walk(v)
    }

    private fun bindText(row: View, spec: SettingSpec) {
        row.findViewById<TextView>(R.id.settingTitle).text = spec.title
        row.findViewById<TextView>(R.id.settingHelp).text = spec.help
    }

    private fun toggleRow(inf: LayoutInflater, parent: ViewGroup, spec: SettingSpec.Toggle): View {
        val row = inf.inflate(R.layout.item_setting_switch, parent, false)
        bindText(row, spec)
        val sw = row.findViewById<MaterialSwitch>(R.id.settingSwitch)
        sw.isChecked = bool(spec.key)
        sw.contentDescription = spec.title
        sw.setOnCheckedChangeListener { b, on ->
            if (quiet) return@setOnCheckedChangeListener
            when (ScreenRules.toggleStep(spec.key, on, bool(spec.key))) {
                ScreenRules.ToggleStep.NONE -> {}
                ScreenRules.ToggleStep.WRITE -> write(spec.key, on.toString())
                ScreenRules.ToggleStep.ASK_LIVE -> {
                    // going live files real Waze reports: the switch stays on until the user says so
                    b.isChecked = true
                    // saved first, so the switch turning off reads as no change rather than asking again
                    confirmLive { write(spec.key, "false"); sw.isChecked = false }
                }
            }
        }
        row.setOnClickListener { sw.toggle() }
        return row
    }

    private var confirmingLive = false

    private fun confirmLive(onYes: () -> Unit) {
        if (confirmingLive) return
        confirmingLive = true
        MaterialAlertDialogBuilder(this)
            .setTitle("Send real reports to Waze?")
            .setMessage("With dry run off, the macro submits every report in Waze for real, where other drivers see it.")
            .setNegativeButton("Keep dry run", null)
            .setPositiveButton("Go live") { _, _ -> confirmingLive = false; onYes() }
            .setOnDismissListener { confirmingLive = false }
            .show()
    }

    private fun rangeRow(inf: LayoutInflater, parent: ViewGroup, spec: SettingSpec.Range): View {
        val row = inf.inflate(R.layout.item_setting_slider, parent, false)
        bindText(row, spec)
        val label = row.findViewById<TextView>(R.id.settingValue)
        val slider = row.findViewById<Slider>(R.id.settingSlider)
        val current = value(spec.key).toFloatOrNull() ?: spec.from
        slider.valueFrom = spec.from
        slider.valueTo = spec.to
        slider.stepSize = spec.step
        slider.value = spec.snap(current)
        slider.setLabelFormatter { spec.format(it) }
        slider.contentDescription = spec.title
        // the label shows the saved value, even one outside the slider's range (set over adb)
        label.text = spec.format(current)
        slider.addOnChangeListener { _, v, fromUser ->
            if (!fromUser) return@addOnChangeListener
            label.text = spec.format(v)
            write(spec.key, spec.encode(v))
        }
        return row
    }

    private fun choiceRow(inf: LayoutInflater, parent: ViewGroup, spec: SettingSpec.Choice): View {
        val row = inf.inflate(R.layout.item_setting_choice, parent, false)
        bindText(row, spec)
        val current = value(spec.key)
        val options = spec.options.toMutableList()
        if (options.none { it.first == current }) options.add(current to spec.labelOf(current))
        val drop = row.findViewById<MaterialAutoCompleteTextView>(R.id.settingDropdown)
        drop.setAdapter(ArrayAdapter(this, android.R.layout.simple_list_item_1, options.map { it.second }))
        drop.setText(options.first { it.first == current }.second, false)
        drop.contentDescription = spec.title
        drop.setOnItemClickListener { _, _, pos, _ ->
            val v = options[pos].first
            write(spec.key, v)
            if (spec.key == "source" && v == "video" && !Clips.resolve(this, value("video")).isFile) clipPicker.show(value("video"))
        }
        return row
    }

    private fun textRow(inf: LayoutInflater, parent: ViewGroup, spec: SettingSpec.Text): View {
        val row = inf.inflate(R.layout.item_setting_text, parent, false)
        bindText(row, spec)
        val layout = row.findViewById<TextInputLayout>(R.id.settingInputLayout)
        val edit = row.findViewById<TextInputEditText>(R.id.settingEdit)
        layout.placeholderText = spec.hint
        layout.isExpandedHintEnabled = false     // show the example while the field is empty, not only when focused
        edit.setText(value(spec.key))
        edit.contentDescription = spec.title
        if (spec.numeric) edit.inputType = InputType.TYPE_CLASS_NUMBER
        fun commit() {
            val v = edit.text?.toString()?.trim() ?: ""
            val err = spec.validate(v)
            layout.error = err
            if (err == null) write(spec.key, v)
        }
        edit.setOnEditorActionListener { _, action, _ ->
            if (action == EditorInfo.IME_ACTION_DONE) { commit(); edit.clearFocus() }
            false
        }
        edit.setOnFocusChangeListener { _, has -> if (!has) commit() }
        return row
    }

    private fun multiRow(inf: LayoutInflater, parent: ViewGroup, spec: SettingSpec.Multi): View {
        val row = inf.inflate(R.layout.item_setting_chips, parent, false)
        bindText(row, spec)
        val group = row.findViewById<ChipGroup>(R.id.settingChips)
        val picked = spec.parse(value(spec.key)).toMutableSet()
        for ((v, label) in spec.options) {
            val chip = (inf.inflate(R.layout.item_chip_filter, group, false) as Chip).apply {
                text = label
                isChecked = v in picked
                setOnCheckedChangeListener { _, on ->
                    if (quiet) return@setOnCheckedChangeListener
                    if (on) picked.add(v) else picked.remove(v)
                    write(spec.key, spec.encode(picked))
                }
            }
            group.addView(chip)
        }
        return row
    }

    private fun geometryRow(inf: LayoutInflater, parent: ViewGroup, spec: SettingSpec.Geometry): View {
        val box = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        box.addView(TextView(this).apply {
            text = spec.title
            setTextAppearance(R.style.Text_Wazeomatic_Body)
            setPadding(dp(16), dp(12), dp(16), 0)
        })
        box.addView(TextView(this).apply {
            text = spec.help
            setTextAppearance(R.style.Text_Wazeomatic_Small)
            setTextColor(getColor(R.color.md_on_surface_variant))
            setPadding(dp(16), dp(2), dp(16), 0)
        })
        val g = Settings.load(this).geometry
        val values = mutableListOf(g[0].toFloat(), g[1].toFloat(), g[2].toFloat())
        for ((i, part) in spec.parts.withIndex()) {
            val row = inf.inflate(R.layout.item_setting_slider, box, false)
            row.findViewById<TextView>(R.id.settingTitle).text = part.title
            row.findViewById<TextView>(R.id.settingHelp).visibility = View.GONE
            val label = row.findViewById<TextView>(R.id.settingValue)
            val slider = row.findViewById<Slider>(R.id.settingSlider)
            slider.valueFrom = part.from
            slider.valueTo = part.to
            slider.stepSize = part.step
            slider.value = part.snap(values[i])
            slider.setLabelFormatter { part.format(it) }
            slider.contentDescription = part.title
            label.text = part.format(values[i])
            slider.addOnChangeListener { _, v, fromUser ->
                if (!fromUser) return@addOnChangeListener
                values[i] = v
                label.text = part.format(v)
                write(spec.key, spec.encode(values))
            }
            box.addView(row)
        }
        return box
    }

    private fun clipRow(inf: LayoutInflater, parent: ViewGroup, spec: SettingSpec.Clip): View {
        val row = inf.inflate(R.layout.item_setting_action, parent, false)
        bindText(row, spec)
        val name = value(spec.key)
        val v = row.findViewById<TextView>(R.id.settingValue)
        v.text = if (Clips.resolve(this, name).isFile) name else "$name (not in the folder)"
        row.setOnClickListener { clipPicker.show(value(spec.key)) }
        return row
    }

    companion object {
        private const val TAG = "Wazeomatic"
    }
}
