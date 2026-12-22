package io.g4.demo

import android.app.Activity
import android.graphics.Color
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.view.Gravity
import android.view.View
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.view.WindowInsets
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import io.g4.llm.AnswerSpeed
import io.g4.llm.G4Engine
import io.g4.llm.G4Exception
import java.io.File
import java.util.Locale
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.MainScope
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch

class ChatActivity : Activity() {
    private val scope = MainScope()
    private var engine: G4Engine? = null
    private var answering: Job? = null

    private lateinit var status: TextView
    private lateinit var messages: LinearLayout
    private lateinit var scroll: ScrollView
    private lateinit var input: EditText
    private lateinit var send: Button

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(buildScreen())
        scope.launch { openEngine() }
    }

    override fun onDestroy() {
        scope.cancel()
        engine?.let { closing -> CoroutineScope(Dispatchers.Default).launch { closing.close() } }
        super.onDestroy()
    }

    private suspend fun openEngine() {
        val folder = intent.getStringExtra("models")?.let(::File) ?: getExternalFilesDir(null)!!
        val started = System.nanoTime()
        try {
            val opened = G4Engine.open(
                model = File(folder, "gemma-4-E4B-it-Q4_0.gguf"),
                drafter = File(folder, "gemma-4-E4B-it-drafter.gguf").takeIf(File::canRead),
            )
            engine = opened
            opened.startChat(intent.getStringExtra("system"))
            status.text = "Gemma 4 E4B · ready in %.1f s".format(Locale.US, (System.nanoTime() - started) / 1e9)
            send.isEnabled = true
            intent.getStringExtra("ask")?.let(::ask)
        } catch (problem: G4Exception) {
            status.text = problem.message
        }
    }

    private fun ask(question: String) {
        val engine = engine ?: return
        addMessage(question, fromUser = true)
        val answer = addMessage("…", fromUser = false)
        val text = StringBuilder()
        send.text = "Stop"
        answering = scope.launch {
            try {
                var speed: AnswerSpeed? = null
                engine.ask(question, onFinished = { speed = it }).collect { part ->
                    text.append(part)
                    answer.text = text
                    scroll.post { scroll.fullScroll(View.FOCUS_DOWN) }
                }
                speed?.let { showSpeed(it) }
            } catch (problem: G4Exception) {
                status.text = problem.message
            } finally {
                send.text = "Send"
                answering = null
            }
        }
    }

    private fun showSpeed(speed: AnswerSpeed) {
        status.text = "%d tokens · %.1f tok/s · first token after %.2f s".format(
            Locale.US,
            speed.writtenTokens,
            speed.writtenTokensPerSecond,
            speed.readingSeconds,
        )
    }

    private fun sendOrStop() {
        answering?.let {
            it.cancel()
            return
        }
        val question = input.text.toString().trim()
        if (question.isEmpty()) return
        input.text.clear()
        ask(question)
    }

    private fun addMessage(text: String, fromUser: Boolean): TextView {
        val bubble = TextView(this).apply {
            this.text = text
            textSize = 16f
            setTextColor(Color.WHITE)
            setTextIsSelectable(true)
            setPadding(dp(14), dp(10), dp(14), dp(10))
            background = rounded(if (fromUser) "#2B5BD7" else "#22282E")
            maxWidth = dp(310)
        }
        val place = LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT).apply {
            gravity = if (fromUser) Gravity.END else Gravity.START
            topMargin = dp(10)
        }
        messages.addView(bubble, place)
        scroll.post { scroll.fullScroll(View.FOCUS_DOWN) }
        return bubble
    }

    private fun buildScreen(): View {
        status = TextView(this).apply {
            text = "Loading model…"
            textSize = 13f
            setTextColor(Color.parseColor("#9FB0BF"))
            setPadding(0, dp(8), 0, dp(8))
        }
        messages = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        scroll = ScrollView(this).apply { addView(messages) }
        input = EditText(this).apply {
            hint = "Ask anything"
            setTextColor(Color.WHITE)
            setHintTextColor(Color.parseColor("#7A8894"))
            background = rounded("#22282E")
            setPadding(dp(14), dp(12), dp(14), dp(12))
            maxLines = 4
        }
        send = Button(this).apply {
            text = "Send"
            isEnabled = false
            setOnClickListener { sendOrStop() }
        }
        val bottom = LinearLayout(this).apply {
            gravity = Gravity.CENTER_VERTICAL
            addView(input, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f).apply { marginEnd = dp(8) })
            addView(send)
        }
        return LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(status)
            addView(scroll, LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f))
            addView(bottom, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { topMargin = dp(8) })
            setOnApplyWindowInsetsListener { view, insets ->
                val bars = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.ime())
                view.setPadding(dp(16), bars.top + dp(8), dp(16), bars.bottom + dp(8))
                WindowInsets.CONSUMED
            }
        }
    }

    private fun rounded(color: String) = GradientDrawable().apply {
        setColor(Color.parseColor(color))
        cornerRadius = dp(18).toFloat()
    }

    private fun dp(value: Int) = (value * resources.displayMetrics.density).toInt()
}
